"""BallStage: ball position per frame (detector + Kalman tracker) and hit / bounce events.

Frame by frame: the detector (pipeline/ball/detectors.py: gt, yolo or tracknet) gives
candidates, the tracker (pipeline/ball/kalman.py) picks one, smooths and fills short gaps,
so the result is available live. At the end of an offline run, rewrite() replaces the
online points with the RTS-smoothed trajectory, and make_file() finds the events
(pipeline/ball/events.py) on it, using the wrists from context["pose"] / ["players"] and
the court homography. Time is taken from context["timestamp"]; a scene cut
(context["cuts"]) ends the current track. Config: the `stage` section of configs/ball.yaml.
"""

import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config
from pipeline.ball.detectors import GTDetector, TrackNetDetector, YoloDetector
from pipeline.ball.events import EventConfig, detect_events, wrists_from
from pipeline.ball.kalman import BallTracker, KalmanConfig, TrackPoint, raw_points
from pipeline.court.homography import compute_homography, corners_path, load_corners
from pipeline.schemas import BallEvent, BallFile, BallFrame, VideoMeta
from pipeline.stage import Stage


def ball_frame(p: TrackPoint) -> BallFrame:
    """A tracker point as a contract frame (the four states of docs/data_contract.md)."""
    if not p.labelled:
        return BallFrame(frame=p.frame, x=None, y=None, visible=None, conf=None, interpolated=False)
    if p.detected:
        conf = min(max(p.conf, 0.0), 1.0)
        return BallFrame(frame=p.frame, x=p.x, y=p.y, visible=True, conf=conf, interpolated=False)
    if p.filled:
        return BallFrame(frame=p.frame, x=p.x, y=p.y, visible=False, conf=None, interpolated=True)
    return BallFrame(frame=p.frame, x=None, y=None, visible=False, conf=None, interpolated=False)


def load_stage_cfg(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    from pipeline.ball.train import load_cfg

    return {**load_cfg()["stage"], **(overrides or {})}


class BallStage(Stage):
    name = "ball"
    file_name = "ball.json"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        """cfg overrides the stage section of configs/ball.yaml. Also: cfg["ball_file"]
        (BallFile, for the gt detector), cfg["corners"] (4 points or a file; default
        court_dir/<video>.yaml if it exists), cfg["boxes"] (a fake YOLO for tests)."""
        self.cfg = c = load_stage_cfg(cfg)
        kind = c["detector"]
        self.gt: BallFile | None = c.get("ball_file")
        if kind == "gt":
            if self.gt is None:
                raise ValueError("the gt ball detector needs cfg['ball_file']")
            self.detector = GTDetector(self.gt)
        elif kind == "yolo":
            weights = config.path("weights_dir") / c["yolo_weights"]
            if c.get("boxes") is None and not weights.exists():
                raise FileNotFoundError(f"YOLO ball weights not found: {weights}")
            self.detector = YoloDetector(weights, device=c["device"], boxes=c.get("boxes"))
        elif kind == "tracknet":
            if not c.get("tracknet_checkpoint"):
                raise ValueError("the tracknet ball detector needs a checkpoint")
            self.detector = TrackNetDetector(c["tracknet_checkpoint"], c["device"], c["fp16"])
        else:
            raise ValueError(f"unknown ball detector {kind!r}")
        self.kind = kind
        self.use_kalman = c["kalman"] if c["kalman"] is not None else kind != "gt"
        self.kcfg = KalmanConfig.from_dict(c.get("kalman_cfg") or {})
        self.ecfg = EventConfig.from_dict(c.get("events_cfg") or {})
        self.tracker = (
            BallTracker(self.kcfg, (video.width, video.height)) if self.use_kalman else None
        )

        corners = c.get("corners")
        if corners is None and corners_path(video.path).exists():
            corners = corners_path(video.path)
        if isinstance(corners, (str, Path)):
            corners = load_corners(Path(corners))
        self.homography = compute_homography(corners) if corners is not None else None

        self.times: dict[int, float] = {}
        self.candidates: dict[int, list | None] = {}
        self.cuts: set[int] = set()
        self.wrists: dict[int, list] = {}
        self._smoothed: dict[int, TrackPoint] | None = None
        self.events: list[dict[str, Any]] = []
        self.detect_s = 0.0

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> BallFrame:
        t = context["timestamp"]
        cuts = context.get("cuts")
        cut = bool(cuts is not None and cuts.is_cut)
        start = time.perf_counter()
        cands = self.detector(frame_idx, frame, cut)
        self.detect_s += time.perf_counter() - start
        self.times[frame_idx] = t
        self.candidates[frame_idx] = cands
        if cut:
            self.cuts.add(frame_idx)
        wrists = wrists_from(context.get("pose"), context.get("players"), self.ecfg.hit_wrist_dist)
        if wrists:
            self.wrists[frame_idx] = wrists
        if self.tracker is not None:
            point = self.tracker.update(frame_idx, t, cands, cut)
        else:
            (point,) = raw_points([frame_idx], [t], [cands])
        return ball_frame(point)

    def null_result(self, frame_idx: int) -> BallFrame:
        if self.kind == "gt" and frame_idx in self.detector.by_frame:
            return self.detector.by_frame[frame_idx]  # GT is known on skipped frames too
        return BallFrame(
            frame=frame_idx, x=None, y=None, visible=None, conf=None, interpolated=False
        )

    def rewrite(self, name: str, frame_idx: int, result: Any) -> Any:
        if name != self.name or self.tracker is None or frame_idx not in self.times:
            return result
        if self._smoothed is None:
            self._smoothed = self.tracker.smooth()
        p = self._smoothed.get(frame_idx)
        if p is None:  # outside every track: keep not found / not labelled
            labelled = self.candidates[frame_idx] is not None
            return ball_frame(TrackPoint(frame_idx, self.times[frame_idx], labelled=labelled))
        return ball_frame(p)

    def make_file(self, video: VideoMeta, results: list[BallFrame]) -> BallFile:
        events = []
        if self.cfg["events"]:
            points = [
                (f.frame, self.times[f.frame], f.x, f.y)
                for f in results
                if f.x is not None and f.frame in self.times
            ]
            cuts_t = [self.times[f] for f in sorted(self.cuts)]
            self.events = detect_events(
                points, self.wrists, self.times, self.homography, self.ecfg, cuts_t
            )
            events = [BallEvent(**e) for e in self.events]
        return BallFile(video=video, frames=results, events=events)

    def detections(self) -> dict[str, Any]:
        """Raw candidates per processed frame (ball_detections.json), for re-tracking."""
        return {
            "detector": self.kind,
            "frames": [
                {"frame": f, "t": round(self.times[f], 6), "candidates": self.candidates[f]}
                for f in sorted(self.times)
            ],
            "cuts": sorted(self.cuts),
        }

    def finalize(self) -> dict[str, Any]:
        n = max(len(self.times), 1)
        found = sum(1 for c in self.candidates.values() if c)
        stats: dict[str, Any] = {
            "detector": self.kind,
            "kalman": self.use_kalman,
            "frames_with_detection": found,
            "detector_ms_per_frame": round(1000 * self.detect_s / n, 1),
        }
        if self.tracker is not None:
            stats.update(self.tracker.stats)
        return stats
