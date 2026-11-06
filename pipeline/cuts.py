"""Scene-cut detection from the picture, frame by frame.

Broadcast padel video cuts out the time between points: from one frame to the next the
players jump, the advertising boards change and the score moves on. The camera is fixed,
so a cut is a sudden jump in how different the frame is from the previous processed frame,
compared with the recent baseline of normal motion.

Per processed frame (downscaled to 160x90):
- score = mean absolute grey difference + hist_weight x HSV-histogram distance
  (Bhattacharyya), against the previous processed frame;
- baseline = median score over the last window_s seconds (time-based, so it adapts to the
  stride or a live stream's processing rate: frames further apart differ more anyway),
  restarted after each cut because the new shot's normal motion can differ;
- cut when score >= threshold x baseline and score >= min_score, at least min_gap_s after
  the previous cut. Never on the first frame or before the baseline has min_history scores.
- suspicious when the ratio passes the same kind of threshold built from soft_ratio: weaker
  evidence, which lets the tracker's own cut rule fire (see pipeline/players/track.py).

The threshold depends on dt, the time between the two compared frames. A cut scores about
the same whatever dt is, but normal motion over a longer dt raises the baseline, so the ratio
of a cut shrinks (FinalF: weakest real cut 5.9x at 30 fps, 3.4x at 10 fps, 2.4x at 5 fps).
cut_ratio is the threshold at ref_dt_s (1/30 s); at other dt the part above 1 scales as
(ref_dt_s / dt) ** dt_exponent.

Settings come from configs/cuts.yaml.
"""

from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Any

import cv2
import numpy as np

from pipeline import config
from pipeline.schemas import VideoMeta
from pipeline.stage import Stage


@dataclass
class CutResult:
    score: float
    baseline: float | None
    ratio: float
    is_cut: bool
    suspicious: bool


@dataclass
class CutDetector:
    size: tuple[int, int] = (160, 90)
    hist_bins: tuple[int, int] = (16, 8)  # hue, saturation
    hist_weight: float = 10.0
    window_s: float = 2.0
    cut_ratio: float = 4.3  # at ref_dt_s; see threshold()
    soft_ratio: float = 2.0
    min_score: float = 1.0
    min_gap_s: float = 0.5
    min_history: int = 3
    baseline_floor: float = 0.1  # avoids huge ratios on a perfectly still picture
    ref_dt_s: float = 1 / 30
    dt_exponent: float = 0.55

    def __post_init__(self) -> None:
        self.prev: tuple[np.ndarray, np.ndarray] | None = None
        self.history: deque[tuple[float, float]] = deque()  # (time, score) of non-cut frames
        self.last_cut_t: float | None = None
        self.prev_t: float | None = None

    def features(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, list(self.hist_bins), [0, 180, 0, 256])
        return grey, cv2.normalize(hist, None).flatten()

    def score(self, a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
        mad = float(np.abs(a[0] - b[0]).mean())
        hist = float(cv2.compareHist(a[1], b[1], cv2.HISTCMP_BHATTACHARYYA))
        return mad + self.hist_weight * hist

    def threshold(self, ratio: float, dt: float) -> float:
        """A ratio threshold set for frames ref_dt_s apart, adjusted to frames dt apart."""
        dt = max(dt, 1e-3)
        return 1 + (ratio - 1) * (self.ref_dt_s / dt) ** self.dt_exponent

    def update(self, t: float, frame: np.ndarray) -> CutResult:
        """t: the frame's time in seconds."""
        cur = self.features(frame)
        prev, self.prev = self.prev, cur
        prev_t, self.prev_t = self.prev_t, t
        if prev is None or prev_t is None:
            return CutResult(0.0, None, 0.0, False, False)
        dt = t - prev_t
        s = self.score(cur, prev)
        while self.history and self.history[0][0] < t - self.window_s:
            self.history.popleft()
        baseline = (
            median(v for _, v in self.history) if len(self.history) >= self.min_history else None
        )
        ratio = s / max(baseline, self.baseline_floor) if baseline is not None else 0.0
        gap_ok = self.last_cut_t is None or t - self.last_cut_t >= self.min_gap_s
        is_cut = (
            baseline is not None
            and ratio >= self.threshold(self.cut_ratio, dt)
            and s >= self.min_score
            and gap_ok
        )
        suspicious = baseline is not None and ratio >= self.threshold(self.soft_ratio, dt)
        if is_cut:
            # A cut's score isn't normal motion, and the new shot's normal motion is unknown:
            # start a new baseline (no cut until it has min_history scores again).
            self.last_cut_t = t
            self.history.clear()
        else:
            self.history.append((t, s))
        return CutResult(round(s, 3), baseline, round(ratio, 2), is_cut, suspicious)


def match_cuts(pred: list[int], truth: list[int], stride: int) -> dict[str, Any]:
    """Precision/recall of detected cut frames against true ones (first frame of a new shot).

    A detection matches a true cut if it is in [cut - 1, cut + stride]: with a stride the
    first processed frame after the cut is up to stride frames late, and some cuts are a
    2-frame transition whose first frame is already changed.
    """
    used: set[int] = set()
    misses = []
    for c in truth:
        hit = next((p for p in pred if c - 1 <= p <= c + stride and p not in used), None)
        if hit is None:
            misses.append(c)
        else:
            used.add(hit)
    tp = len(truth) - len(misses)
    return {
        "precision": tp / len(pred) if pred else 1.0,
        "recall": tp / len(truth) if truth else 1.0,
        "misses": misses,
        "false_alarms": [p for p in pred if p not in used],
    }


class CutStage(Stage):
    """Runs CutDetector on every processed frame; result in context["cuts"]."""

    name = "cuts"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        settings = {**config.load_config("cuts"), **cfg}
        for key in ("size", "hist_bins"):
            settings[key] = tuple(settings[key])
        self.detector = CutDetector(**settings)
        self.cuts: list[int] = []

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> CutResult:
        result = self.detector.update(context["timestamp"], frame)
        if result.is_cut:
            self.cuts.append(frame_idx)
        return result

    def finalize(self) -> dict[str, Any]:
        return {"image_cuts": len(self.cuts), "image_cut_frames": self.cuts}
