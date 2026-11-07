"""Hit candidates for the shot classifier, and their training labels.

Candidates: the ball-event detector (pipeline/ball/events.py) in a high-recall mode - the
thresholds of configs/ball.yaml stage.events_cfg overridden by configs/shots.yaml
candidates.events (a wrist within ~2 hit radii, any speed-up or turn, no near/far
alternation, >= min_hit_gap_s apart), each moved to the frame where the ball is closest to
the hitter's wrist. The classifier then decides which are shots (and which type) and which
are not ("none").

Labels: a candidate within +-tol frames of a ground-truth shot's hit frame gets that
shot's type (Dropshot folded into "other", the dataset label kept in original_label);
matching is one-to-one, closest first. Unmatched candidates are "none". GT shots that no
candidate matches are candidate misses: the recall ceiling of the whole classifier.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ijson
import numpy as np

from pipeline import config
from pipeline.ball.events import (
    Candidate,
    EventConfig,
    candidates,
    classify,
    rally_breaks,
    select_hits,
    snap_to_wrist,
)
from pipeline.data.padeltracker import (
    HITTER_MAX_DIST,
    SHOT_TYPES,
    WRISTS,
    _frame_number,
    _runs,
    label_path,
    read_ball_labels,
    read_shot_rows,
)
from pipeline.shots.context import MatchArrays

CLASSES: tuple[str, ...] = ("forehand", "backhand", "smash", "serve", "other", "none")
SHOT_CLASSES = CLASSES[:-1]


def load_cfg() -> dict[str, Any]:
    return config.load_config("shots")


def event_config(cfg: dict[str, Any] | None = None) -> EventConfig:
    """The high-recall EventConfig: ball.yaml events_cfg + shots.yaml candidates.events."""
    from pipeline.ball.stage import load_stage_cfg

    cfg = cfg or load_cfg()
    base = load_stage_cfg()["events_cfg"]
    return EventConfig.from_dict({**base, **cfg["candidates"]["events"]})


def propose(arrays: MatchArrays, ecfg: EventConfig) -> list[Candidate]:
    """High-recall hit candidates (see the module docstring), in time order. Each has the
    features of pipeline.ball.events.candidates plus conf and prev_dt (seconds since the
    previous candidate, inf for the first)."""
    points = arrays.points()
    wrists = arrays.wrists(ecfg.hit_wrist_dist)
    times = arrays.times()
    hits = []
    for c in candidates(points, wrists, times, arrays.homography, ecfg):
        kind, conf = classify(c, ecfg)
        if kind == "hit":
            hits.append({**c, "conf": conf})
    breaks = rally_breaks(points, arrays.cuts_t, ecfg.rally_gap_s)
    chosen = [
        snap_to_wrist(h, points, wrists, times, ecfg) for h in select_hits(hits, ecfg, breaks)
    ]
    chosen.sort(key=lambda c: c["t"])
    out, prev = [], -math.inf
    for c in chosen:
        out.append({**c, "prev_dt": c["t"] - prev})
        prev = c["t"]
    return out


@dataclass
class GTShot:
    first: int
    last: int
    hit_frame: int | None  # smallest GT wrist-ball distance (the converter's rule)
    shot_type: str  # contract type, dropshot folded into "other"
    original_label: str

    @property
    def centre(self) -> int:
        return self.hit_frame if self.hit_frame is not None else (self.first + self.last) // 2


def _gt_wrists(match: str, labels_dir: Path, needed: set[int]) -> dict[int, list[tuple]]:
    """(wrist x, y, bbox height) of every labelled person, only for the needed frames
    (streamed: the pose file is large)."""
    path = label_path(labels_dir, match, "pose")
    with path.open("rb") as f:
        frame_of = {
            img["id"]: _frame_number(img["file_name"]) for img in ijson.items(f, "images.item")
        }
    last = max(needed, default=-1)
    out: dict[int, list[tuple]] = defaultdict(list)
    with path.open("rb") as f:
        for ann in ijson.items(f, "annotations.item", use_float=True):
            frame = frame_of[ann["image_id"]]
            if frame > last:
                break
            if frame not in needed:
                continue
            k, h = ann["keypoints"], ann["bbox"][3]
            for w in WRISTS:
                if k[3 * w + 2] > 0:
                    out[frame].append((k[3 * w], k[3 * w + 1], h))
    return out


def read_gt_shots(
    match: str, start: int, end: int, labels_dir: str | Path | None = None
) -> list[GTShot]:
    """Ground-truth shots in frames start..end, with the hit frame of the GT converter
    (pipeline/data/padeltracker.py: smallest wrist-ball distance within 0.5 x bbox height).
    Only the shot rows of start..end are read: pass a range that excludes the test block."""
    labels_dir = Path(labels_dir) if labels_dir else config.dataset_root() / "labels"
    rows = read_shot_rows(label_path(labels_dir, match, "shots"), start, end)
    runs = list(_runs(range(start, end + 1), rows))
    if not runs:
        return []
    ball = {
        b.frame: b.centre
        for b in read_ball_labels(match, start, end, labels_dir)
        if b.visible and b.centre is not None
    }
    needed = {f for _, a, b in runs for f in range(a, b + 1) if f in ball}
    wrists = _gt_wrists(match, labels_dir, needed)
    shots = []
    for label, first, last in runs:
        best: tuple[float, int] | None = None
        for f in range(first, last + 1):
            if f not in ball:
                continue
            bx, by = ball[f]
            for x, y, h in wrists.get(f, []):
                d = math.hypot(x - bx, y - by)
                if d <= HITTER_MAX_DIST * h and (best is None or d < best[0]):
                    best = (d, f)
        shots.append(GTShot(first, last, best[1] if best else None, SHOT_TYPES[label], label))
    return shots


def _distance(frame: int, s: GTShot) -> int:
    if s.hit_frame is not None:
        return abs(frame - s.hit_frame)
    return max(s.first - frame, frame - s.last, 0)  # no hit frame: anywhere in the shot


def match_to_gt(frames: list[int], shots: list[GTShot], tol: int) -> list[int | None]:
    """Index of the GT shot each candidate frame matches (one-to-one, closest first,
    within +-tol frames of the hit frame, or of the shot's frames if it has none)."""
    pairs = sorted(
        (d, i, j)
        for i, f in enumerate(frames)
        for j, s in enumerate(shots)
        if (d := _distance(f, s)) <= tol
    )
    out: list[int | None] = [None] * len(frames)
    used: set[int] = set()
    for _, i, j in pairs:
        if out[i] is None and j not in used:
            out[i] = j
            used.add(j)
    return out


def labels_for(
    frames: list[int], shots: list[GTShot], tol: int
) -> tuple[list[str], list[int | None]]:
    """(class per candidate, matched GT shot index or None)."""
    matched = match_to_gt(frames, shots, tol)
    return [shots[j].shot_type if j is not None else "none" for j in matched], matched


def recall_ceiling(matched: list[int | None], shots: list[GTShot]) -> dict[str, Any]:
    """How many GT shots have a candidate, per type."""
    hit = {j for j in matched if j is not None}
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for j, s in enumerate(shots):
        per[s.shot_type][1] += 1
        per[s.shot_type][0] += j in hit
    return {
        "shots": len(shots),
        "found": len(hit),
        "recall": len(hit) / len(shots) if shots else 0.0,
        "without_hit_frame": sum(s.hit_frame is None for s in shots),
        "per_type": {k: {"found": a, "shots": b} for k, (a, b) in sorted(per.items())},
    }


def candidate_frames(cands: list[Candidate]) -> np.ndarray:
    return np.array([c["frame"] for c in cands], dtype=np.int64)
