"""Shot classifiers: tree baselines on summary features, and a GRU on the sequence.

All models output probabilities over CLASSES (forehand, backhand, smash, serve, other,
none). Class imbalance: balanced class weights (inverse frequency) for every model.
ShotModel wraps any of them with its feature config so ShotsStage can load one file
(joblib) and predict, whatever the model kind.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from pipeline.shots.candidates import CLASSES
from pipeline.shots.features import FeatureConfig, mirror, summary


def class_weights(y: np.ndarray, n: int = len(CLASSES)) -> np.ndarray:
    """Balanced weights: n_samples / (n_classes_present x count); 0 for absent classes."""
    counts = np.bincount(y, minlength=n).astype(float)
    present = counts > 0
    w = np.zeros(n)
    w[present] = len(y) / (present.sum() * counts[present])
    return w


def make_tree(kind: str, params: dict[str, Any], seed: int = 0):
    """A tree model with a fixed seed. Reproducibility: a random forest gives the same
    trees for any n_jobs; XGBoost's hist trees depend on the thread count (float sums in
    a different order), so n_jobs comes from the config (fixed) and defaults to 4."""
    params = dict(params)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        params.setdefault("n_jobs", -1)
        return RandomForestClassifier(class_weight="balanced", random_state=seed, **params)
    if kind == "xgb":
        from xgboost import XGBClassifier

        params.setdefault("n_jobs", 4)
        return XGBClassifier(
            objective="multi:softprob", num_class=len(CLASSES), tree_method="hist",
            random_state=seed, **params,
        )  # fmt: skip
    raise ValueError(f"unknown tree model {kind!r}")


def fit_tree(model, X: np.ndarray, y: np.ndarray):
    if type(model).__name__.startswith("XGB"):
        model.fit(X, y, sample_weight=class_weights(y)[y])
    else:
        model.fit(X, y)
    return model


def tree_proba(model, X: np.ndarray) -> np.ndarray:
    """Probabilities over all CLASSES (columns of classes the model never saw are 0)."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(CLASSES)), np.float32)
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


# GRU


def _torch():
    import torch

    return torch


def seed_everything(seed: int, threads: int | None = None) -> None:
    """Seed Python, NumPy and torch, use deterministic torch kernels and (optionally) a
    fixed CPU thread count, so a GRU run is repeatable on the same kind of device. CPU and
    GPU results still differ (different kernels)."""
    import random

    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if threads:
        torch.set_num_threads(int(threads))


def build_gru(n_ch: int, n_static: int, hidden: int, dropout: float):
    torch = _torch()
    nn = torch.nn

    class ShotGRU(nn.Module):
        """Bidirectional 1-layer GRU over the window + the static vector -> class logits."""

        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(n_ch)
            self.gru = nn.GRU(n_ch, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * hidden + n_static, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, len(CLASSES)),
            )

        def forward(self, seq, static):
            _, h = self.gru(self.norm(seq))  # h: (2, batch, hidden)
            return self.head(torch.cat([h[0], h[1], static], dim=1))

    return ShotGRU()


def _device(name: str):
    torch = _torch()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _augment(seq, static, p: dict[str, Any], rng: np.random.Generator):
    seq, static = seq.copy(), static.copy()
    if p.get("time_shift", 0):
        for i in range(len(seq)):
            k = int(rng.integers(-p["time_shift"], p["time_shift"] + 1))
            if k:
                seq[i] = np.roll(seq[i], k, axis=0)
                if k > 0:
                    seq[i, :k] = seq[i, k]
                else:
                    seq[i, k:] = seq[i, k - 1]
    if p.get("noise", 0):
        seq += rng.normal(0, p["noise"], seq.shape).astype(np.float32) * (seq != 0)
    if p.get("mirror_p", 0):
        m = rng.random(len(seq)) < p["mirror_p"]
        if m.any():
            seq[m], static[m] = mirror(seq[m], static[m])  # label unchanged
    return seq, static


def train_gru(
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    p: dict[str, Any],
    score: Callable[[np.ndarray, np.ndarray], float] | None = None,
    log: Callable[[dict[str, Any]], None] | None = None,
):
    """Train on (seq, static, y); keep the epoch with the best val score (score(y, pred),
    e.g. macro-F1) - val then picks the epoch, so val numbers are slightly optimistic."""
    torch = _torch()
    seed_everything(p.get("seed", 0), p.get("threads"))
    rng = np.random.default_rng(p.get("seed", 0))
    dev = _device(p.get("device", "cpu"))
    seq, static, y = train
    model = build_gru(seq.shape[2], static.shape[1], p["hidden"], p["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(p["epochs"], 1))
    w = torch.tensor(class_weights(y), dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    best = (-np.inf, None, -1)
    for epoch in range(p["epochs"]):
        model.train()
        order = rng.permutation(len(y))
        total = 0.0
        for a in range(0, len(y), p["batch"]):
            idx = order[a : a + p["batch"]]
            s, st = _augment(seq[idx], static[idx], p, rng)
            logits = model(torch.from_numpy(s).to(dev), torch.from_numpy(st).to(dev))
            loss = loss_fn(logits, torch.from_numpy(y[idx]).long().to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        row = {"epoch": epoch, "train_loss": total / max(len(y), 1)}
        if val is not None and score is not None:
            pred = gru_proba(model, val[0], val[1]).argmax(1)
            row["val_score"] = score(val[2], pred)
            if row["val_score"] > best[0]:
                best = (row["val_score"], copy.deepcopy(model.state_dict()), epoch)
        if log:
            log(row)
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.best_epoch = best[2]
    return model.cpu()


def gru_proba(model, seq: np.ndarray, static: np.ndarray, batch: int = 512) -> np.ndarray:
    torch = _torch()
    model.eval()
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for a in range(0, len(seq), batch):
            s = torch.from_numpy(np.ascontiguousarray(seq[a : a + batch])).to(dev)
            st = torch.from_numpy(np.ascontiguousarray(static[a : a + batch])).to(dev)
            out.append(torch.softmax(model(s, st), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)


@dataclass
class ShotModel:
    """A trained classifier with what it needs at inference."""

    kind: str  # rf | xgb | gru
    features: dict[str, Any]  # FeatureConfig as a dict
    model: Any = None  # sklearn / xgboost model (trees)
    state: dict[str, Any] | None = None  # GRU state_dict
    arch: dict[str, Any] = field(default_factory=dict)  # GRU n_ch, n_static, hidden, dropout
    classes: tuple[str, ...] = CLASSES
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._net = None

    @property
    def fcfg(self) -> FeatureConfig:
        return FeatureConfig.from_dict(self.features)

    def predict_proba(self, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
        if len(seq) == 0:
            return np.zeros((0, len(self.classes)), np.float32)
        if self.kind == "gru":
            if self._net is None:
                torch = _torch()
                self._net = build_gru(**self.arch)
                self._net.load_state_dict({k: torch.as_tensor(v) for k, v in self.state.items()})
            return gru_proba(self._net, seq.astype(np.float32), static.astype(np.float32))
        return tree_proba(self.model, summary(seq, static, self.fcfg))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        net, self._net = self._net, None
        joblib.dump(self, path)
        self._net = net

    @staticmethod
    def load(path: str | Path) -> "ShotModel":
        m = joblib.load(path)
        m._net = None
        return m


def gru_shot_model(net, fcfg: FeatureConfig, n_ch: int, n_static: int, p: dict[str, Any]):
    state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    arch = {"n_ch": n_ch, "n_static": n_static, "hidden": p["hidden"], "dropout": p["dropout"]}
    return ShotModel("gru", vars(fcfg), state=state, arch=arch)


def decide(
    proba: np.ndarray, t: np.ndarray, groups: np.ndarray, threshold: float, min_gap_s: float
) -> np.ndarray:
    """Class per candidate after the shot decision: a shot if P(not none) >= threshold, its
    type the most likely shot class; then within min_gap_s (two shots can't be closer)
    only the most likely shot is kept, per group (match). Fixed a priori, not tuned on val."""
    none = CLASSES.index("none")
    out = np.full(len(proba), none)
    p_shot = 1.0 - proba[:, none]
    for g in np.unique(groups):
        idx = np.flatnonzero((groups == g) & (p_shot >= threshold))
        kept: list[float] = []
        for i in idx[np.argsort(-p_shot[idx], kind="stable")]:
            if all(abs(t[i] - k) >= min_gap_s for k in kept):
                kept.append(float(t[i]))
                out[i] = int(proba[i, :none].argmax())
    return out
