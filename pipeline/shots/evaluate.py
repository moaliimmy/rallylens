"""Shot classifier metrics: per-candidate classification and end-to-end hits.

- Classification (per candidate, against its label): macro-F1 over the 6 classes, and
  precision / recall / F1 / support per class; confusion matrix PNG.
- End-to-end (what the user sees): candidates predicted "none" are dropped; the rest are
  hits, matched one-to-one to the GT shots of the split within +-tol frames
  (pipeline/shots/candidates.match_to_gt). Hit P / R / F1, and the type accuracy on the
  matched hits (dropshot counted as "other", as in the contract labels).
"""

from pathlib import Path
from typing import Any

import numpy as np

from pipeline.shots.candidates import CLASSES, GTShot, match_to_gt


def classification(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1_shots": float(
            f1_score(y, pred, labels=labels[:-1], average="macro", zero_division=0)
        ),
        "accuracy": float((y == pred).mean()) if len(y) else 0.0,
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, c in enumerate(CLASSES)
        },  # fmt: skip
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def end_to_end(data: dict[str, np.ndarray], pred: np.ndarray, split: str, tol: int) -> dict:
    """Hit P/R/F1 and type accuracy on one split (data from pipeline.shots.dataset)."""
    none = CLASSES.index("none")
    tp = n_pred = n_true = correct = 0
    by_type: dict[str, list[int]] = {c: [0, 0] for c in CLASSES[:-1]}
    gmask = data["gt_split"] == split
    for match in np.unique(data["match"]):
        g_idx = np.flatnonzero(gmask & (data["gt_match"] == match))
        shots = [
            GTShot(int(data["gt_first"][j]), int(data["gt_last"][j]),
                   int(data["gt_hit"][j]) if data["gt_hit"][j] >= 0 else None,
                   str(data["gt_type"][j]), str(data["gt_label"][j]))
            for j in g_idx
        ]  # fmt: skip
        m = (data["match"] == match) & (pred != none)
        frames = data["frame"][m].tolist()
        types = pred[m]
        matched = match_to_gt(frames, shots, tol)
        n_pred += len(frames)
        n_true += len(shots)
        for k, j in enumerate(matched):
            if j is None:
                continue
            tp += 1
            ok = CLASSES[types[k]] == shots[j].shot_type
            correct += ok
            by_type[shots[j].shot_type][0] += ok
            by_type[shots[j].shot_type][1] += 1
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    return {
        "hit_precision": p,
        "hit_recall": r,
        "hit_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "hits_pred": n_pred,
        "hits_true": n_true,
        "hits_matched": tp,
        "type_accuracy": correct / tp if tp else 0.0,
        "type_accuracy_per_class": {k: f"{a}/{b}" for k, (a, b) in by_type.items()},
    }


def confusion_png(confusion: list[list[int]], path: str | Path, title: str) -> Path:
    """Counts and row-normalised (recall) confusion matrices side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(confusion, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, mat, name, fmt in (
        (axes[0], cm, "counts", "{:.0f}"),
        (axes[1], norm, "row-normalised", "{:.2f}"),
    ):  # noqa: E501
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=9)  # fmt: skip
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name)
    fig.suptitle(title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def format_table(name: str, cls: dict[str, Any], e2e: dict[str, Any]) -> str:
    lines = [
        f"{name}: macro-F1 {cls['macro_f1']:.3f} (6 classes), {cls['macro_f1_shots']:.3f} "
        f"(5 shot classes), accuracy {cls['accuracy']:.3f}",
        f"  {'class':10s} {'P':>6s} {'R':>6s} {'F1':>6s} {'n':>5s}",
    ]
    for c, m in cls["per_class"].items():
        lines.append(
            f"  {c:10s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['support']:5d}"
        )
    lines.append(
        f"  end-to-end hits: P {e2e['hit_precision']:.3f} R {e2e['hit_recall']:.3f} "
        f"F1 {e2e['hit_f1']:.3f} ({e2e['hits_matched']}/{e2e['hits_true']} GT, "
        f"{e2e['hits_pred']} predicted); type accuracy on matched {e2e['type_accuracy']:.3f} "
        f"{e2e['type_accuracy_per_class']}"
    )
    return "\n".join(lines)
