"""Compare predicted players.json to ground-truth players.json.

- Detection: per frame, predictions are matched greedily (highest confidence first) to the
  unmatched GT box with the highest IoU >= iou_threshold. Precision, recall and AP@0.5
  (all-point interpolated area under the precision-recall curve) are computed over all
  frames, and separately for near and far. GT boxes are split by their GT side,
  predictions by their predicted side.
- Exactly 4: the % of frames where the prediction has exactly 4 players.
- ID changes (id_changes): needs identity labels, a players.json whose player_id values are
  true identities (hand-labelled; unlabelled frames null). The converted PadelTracker100 GT
  can't be used: its IDs are positional and swap when partners cross. For each identity,
  an ID change is counted whenever the predicted ID matched to it (IoU >= iou_threshold)
  differs from the last one matched.

Frames whose GT players are null (unlabelled) or whose predicted players are null (not
processed, e.g. skipped by --stride) are skipped.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from pipeline.schemas import PlayerBox, PlayersFile

BBox = tuple[float, float, float, float]


def iou(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_frame(
    preds: list[PlayerBox], gts: list[PlayerBox], iou_threshold: float
) -> list[tuple[int, int | None]]:
    """For each prediction (by index), the index of the GT box it matches, or None."""
    order = sorted(range(len(preds)), key=lambda i: preds[i].conf, reverse=True)
    taken: set[int] = set()
    matches: dict[int, int | None] = {}
    for i in order:
        best, best_iou = None, iou_threshold
        for j, gt in enumerate(gts):
            if j in taken:
                continue
            v = iou(preds[i].bbox, gt.bbox)
            if v >= best_iou:
                best, best_iou = j, v
        matches[i] = best
        if best is not None:
            taken.add(best)
    return [(i, matches[i]) for i in range(len(preds))]


def average_precision(scored: list[tuple[float, bool]], n_gt: int) -> float:
    """All-point interpolated AP from (confidence, is_true_positive) pairs."""
    if n_gt == 0:
        return float("nan")
    scored = sorted(scored, key=lambda s: s[0], reverse=True)
    tp = np.cumsum([s[1] for s in scored], dtype=float)
    fp = np.cumsum([not s[1] for s in scored], dtype=float)
    recall = np.concatenate([[0.0], tp / n_gt, [1.0]]) if scored else np.array([0.0, 1.0])
    precision = (
        np.concatenate([[1.0], tp / np.maximum(tp + fp, 1e-9), [0.0]])
        if scored
        else np.array([1.0, 0.0])
    )
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


@dataclass
class _Counts:
    tp: int = 0
    fp: int = 0
    n_gt: int = 0
    scored: list[tuple[float, bool]] = field(default_factory=list)  # (conf, is TP) per pred

    def metrics(self) -> dict[str, float]:
        n_pred = self.tp + self.fp
        return {
            "precision": self.tp / n_pred if n_pred else float("nan"),
            "recall": self.tp / self.n_gt if self.n_gt else float("nan"),
            "ap50": average_precision(self.scored, self.n_gt),
            "gt_boxes": self.n_gt,
            "pred_boxes": n_pred,
        }


def _labelled_frames(pred: PlayersFile, gt: PlayersFile):
    """(frame, preds, gts) for frames labelled in gt and processed in pred."""
    pred_at = {f.frame: f.players for f in pred.frames}
    for f in gt.frames:
        preds = pred_at.get(f.frame)
        if f.players is not None and preds is not None:
            yield f.frame, preds, f.players


def evaluate(pred: PlayersFile, gt: PlayersFile, iou_threshold: float = 0.5) -> dict:
    """Detection metrics (see the module docstring)."""
    counts = {"all": _Counts(), "near": _Counts(), "far": _Counts()}
    frames = exactly_four = 0
    for _, preds, gts in _labelled_frames(pred, gt):
        frames += 1
        exactly_four += len(preds) == 4
        for g in gts:
            counts["all"].n_gt += 1
            counts[g.side].n_gt += 1
        for i, j in match_frame(preds, gts, iou_threshold):
            p = preds[i]
            hit = j is not None
            for key in ("all", p.side):
                c = counts[key]
                c.scored.append((p.conf, hit))
                c.tp += hit
                c.fp += not hit
    return {
        "frames": frames,
        **{key: c.metrics() for key, c in counts.items()},
        "exactly_4_pct": 100 * exactly_four / frames if frames else float("nan"),
    }


def id_changes(pred: PlayersFile, identity: PlayersFile, iou_threshold: float = 0.5) -> dict:
    """ID changes per true identity, against hand-labelled identity labels."""
    last: dict[int, int] = {}
    changes: dict[int, int] = defaultdict(int)
    frames = 0
    for _, preds, gts in _labelled_frames(pred, identity):
        frames += 1
        for i, j in match_frame(preds, gts, iou_threshold):
            if j is None:
                continue
            person, pid = gts[j].player_id, preds[i].player_id
            changes[person] += person in last and last[person] != pid
            last[person] = pid
    return {"frames": frames, "id_changes": {p: changes[p] for p in sorted(last)}}
