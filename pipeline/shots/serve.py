"""Serve rule: a rally starts with a serve, hit from behind the baseline.

A rally starts at a scene cut or after rally_gap_s without the ball (pipeline/ball/
events.rally_breaks, configs/ball.yaml events_cfg). In each rally, among the candidates
within window_s of its first candidate (whatever the shot decision said, since the
classifier often calls a serve "none"), those whose hitter stands within baseline_m of
their back wall (court y < baseline_m or > 20 - baseline_m) and that have P(serve) >=
min_p_serve are eligible; the one with the highest P(serve) becomes the serve (and other
shots within min_shot_gap_s of it are dropped). With demote: true, every other predicted
serve becomes its most likely other shot class - a rally has one serve.

Thresholds (configs/shots.yaml serve) were chosen on out-of-fold predictions on the train
block, never on val: the simpler "first decided shot of the rally" version made serves
worse there (the first decided shot is often the pre-serve ball bounce, and the real serve
is often decided "none"). Servers stand behind the service line (3.05 m from the back
wall): the GT serves of the train block are 1.7 - 3.2 m from it, none within 1 m.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.ball.events import Candidate, rally_breaks
from pipeline.court.homography import COURT_LENGTH_M
from pipeline.shots.candidates import CLASSES
from pipeline.shots.context import MatchArrays

SERVE, NONE = CLASSES.index("serve"), CLASSES.index("none")


@dataclass
class ServeConfig:
    enabled: bool = True
    baseline_m: float = 3.5
    window_s: float = 3.0
    min_p_serve: float = 0.05
    min_shot_gap_s: float = 0.4
    demote: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ServeConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def rally_context(
    arrays: MatchArrays, cands: list[Candidate], rally_gap_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """(rally index, hitter court y in metres or NaN) per candidate."""
    breaks = rally_breaks(arrays.points(), arrays.cuts_t, rally_gap_s)
    t = np.array([c["t"] for c in cands], dtype=float)
    rally = np.searchsorted(np.asarray(breaks, dtype=float), t, side="right")
    ys = np.full(len(cands), np.nan)
    for i, c in enumerate(cands):
        if c.get("player_id"):
            ys[i] = arrays.court[arrays.index(c["t"]), c["player_id"] - 1, 1]
    return rally.astype(np.int64), ys


def behind_baseline(y: np.ndarray, baseline_m: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    with np.errstate(invalid="ignore"):
        return (y < baseline_m) | (y > COURT_LENGTH_M - baseline_m)


def apply(
    pred: np.ndarray,
    proba: np.ndarray,
    t: np.ndarray,
    groups: np.ndarray,
    rally: np.ndarray,
    hitter_y: np.ndarray,
    cfg: ServeConfig,
) -> np.ndarray:
    """Class per candidate after the serve rule (pred: after the shot decision)."""
    if not cfg.enabled or len(pred) == 0:
        return pred
    out = pred.copy()
    behind = behind_baseline(hitter_y, cfg.baseline_m)
    serve = np.zeros(len(pred), bool)
    keys = np.char.add(np.asarray(groups).astype(str), np.char.add("/", rally.astype(str)))
    for k in np.unique(keys):
        idx = np.flatnonzero(keys == k)
        idx = idx[np.argsort(t[idx], kind="stable")]
        early = idx[t[idx] <= t[idx[0]] + cfg.window_s]
        ok = early[behind[early] & (proba[early, SERVE] >= cfg.min_p_serve)]
        if len(ok):
            i = ok[np.argmax(proba[ok, SERVE])]
            out[(keys == k) & (np.abs(t - t[i]) < cfg.min_shot_gap_s)] = NONE
            serve[i] = True
    out[serve] = SERVE
    if cfg.demote:
        bad = (out == SERVE) & ~serve
        if bad.any():
            p = proba[bad].copy()
            p[:, [SERVE, NONE]] = -1.0
            out[bad] = p.argmax(1)
    return out
