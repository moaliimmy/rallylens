"""Compare predicted players.json to ground-truth players.json.

- Detection: per frame, predictions are matched greedily (highest confidence first) to the
  unmatched GT box with the highest IoU >= iou_threshold. Precision, recall and AP@0.5
  (all-point interpolated area under the precision-recall curve) are computed over all
  frames, and separately for near and far. GT boxes are split by their GT side,
  predictions by their predicted side.
- Exactly 4: the % of frames where the prediction has exactly 4 players.
- ID changes: GT IDs are positional (they swap when partners cross), so GT people are first
  linked frame to frame by IoU (Hungarian matching). For each linked GT person, an ID change
  is counted whenever the predicted ID matched to them differs from the last one matched.
  The result is keyed by the person's GT ID in the first frame they appear.

Frames whose GT players are null (unlabelled) are skipped.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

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


def _link_gt_people(frames: list[tuple[int, list[PlayerBox]]]) -> list[list[int]]:
    """Person index for each GT box, linking boxes across consecutive frames by IoU."""
    people: list[list[int]] = []
    prev_boxes: list[PlayerBox] = []
    prev_people: list[int] = []
    next_person = 0
    for _, gts in frames:
        current = [-1] * len(gts)
        if prev_boxes and gts:
            cost = np.array([[1 - iou(p.bbox, g.bbox) for g in gts] for p in prev_boxes])
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, c] < 1:  # some overlap
                    current[c] = prev_people[r]
        for j, person in enumerate(current):
            if person < 0:
                current[j] = next_person
                next_person += 1
        people.append(current)
        prev_boxes, prev_people = gts, current
    return people


def evaluate(pred: PlayersFile, gt: PlayersFile, iou_threshold: float = 0.5) -> dict:
    pred_at = {f.frame: f.players or [] for f in pred.frames}
    gt_frames = [(f.frame, f.players) for f in gt.frames if f.players is not None]
    counts = {"all": _Counts(), "near": _Counts(), "far": _Counts()}
    exactly_four = 0
    person_ids = _link_gt_people(gt_frames)
    last_pred_id: dict[int, int] = {}
    changes: dict[int, int] = defaultdict(int)
    first_gt_id: dict[int, int] = {}

    for (frame, gts), people in zip(gt_frames, person_ids, strict=True):
        preds = pred_at.get(frame, [])
        exactly_four += len(preds) == 4
        for g in gts:
            counts["all"].n_gt += 1
            counts[g.side].n_gt += 1
        for g, person in zip(gts, people, strict=True):
            first_gt_id.setdefault(person, g.player_id)
        for i, j in match_frame(preds, gts, iou_threshold):
            p = preds[i]
            hit = j is not None
            for key in ("all", p.side):
                c = counts[key]
                c.scored.append((p.conf, hit))
                c.tp += hit
                c.fp += not hit
            if hit:
                person = people[j]
                if person in last_pred_id and last_pred_id[person] != p.player_id:
                    changes[person] += 1
                last_pred_id[person] = p.player_id

    id_changes: dict[int, int] = defaultdict(int)
    for person, gt_id in first_gt_id.items():
        id_changes[gt_id] += changes.get(person, 0)
    return {
        "frames": len(gt_frames),
        **{key: c.metrics() for key, c in counts.items()},
        "exactly_4_pct": 100 * exactly_four / len(gt_frames) if gt_frames else float("nan"),
        "id_changes": dict(sorted(id_changes.items())),
        "gt_people_linked": len(first_gt_id),
    }
