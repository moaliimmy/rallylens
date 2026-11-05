"""PlayersStage: the players baseline (YOLO + ByteTrack + IdKeeper) one frame at a time.

Same logic as before the streaming refactor; see pipeline/players/track.py for the
detection, court filter and ID rules.
"""

from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config
from pipeline.court.homography import compute_homography, corners_path, load_corners
from pipeline.players.track import Detection, IdKeeper, buffer_updates, in_court, load_model
from pipeline.schemas import PlayersFile, PlayersFrame, VideoMeta
from pipeline.stage import Stage


class PlayersStage(Stage):
    name = "players"
    file_name = "players.json"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        """cfg overrides configs/players.yaml; cfg["corners"] is the corners file (default:
        court_dir/<video>.yaml)."""
        self.cfg = {**config.load_config("players"), **cfg}
        corners = self.cfg.get("corners") or corners_path(video.path)
        self.h = compute_homography(load_corners(Path(corners)))
        self.model = load_model(self.cfg["model"], config.path("weights_dir"))
        self.keeper = IdKeeper(
            min_dist_m=self.cfg["reassoc_min_dist_m"],
            max_speed_mps=self.cfg["max_player_speed_mps"],
            hold_s=self.cfg["hold_s"],
            release_s=self.cfg["release_s"],
            dup_dist_m=self.cfg["dup_dist_m"],
        )
        self.stats = {"detections": 0, "outside_court": 0}
        self.last_t: float | None = None

    def _set_track_buffer(self, t: float) -> None:
        """Keep ByteTrack's lost tracks for track_buffer_s seconds, whatever the frame rate:
        its buffer counts updates, so set it from the time since the last processed frame."""
        predictor = getattr(self.model, "predictor", None)
        if self.last_t is None or predictor is None or not getattr(predictor, "trackers", None):
            return  # first frame: the tracker is created with track_buffer from its yaml
        updates = buffer_updates(self.cfg["track_buffer_s"], t - self.last_t)
        for tracker in predictor.trackers:
            tracker.max_frames_lost = updates

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> PlayersFrame:
        cfg = self.cfg
        t = context["timestamp"]
        self._set_track_buffer(t)
        self.last_t = t
        result = self.model.track(
            frame,
            persist=True,
            classes=[0],
            imgsz=cfg["imgsz"],
            conf=cfg["conf"],
            iou=cfg["iou"],
            tracker=cfg["tracker"],
            device=cfg["device"],
            verbose=False,
        )[0]
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        detections = [
            Detection(tuple(map(float, xyxy)), float(c), tid)
            for xyxy, c, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), ids, strict=True)
        ]
        people = in_court(detections, self.h, cfg["court_side_margin_m"], cfg["court_end_margin_m"])
        self.stats["detections"] += len(detections)
        self.stats["outside_court"] += len(detections) - len(people)
        return PlayersFrame(frame=frame_idx, players=self.keeper.update(frame_idx, t, people))

    def finalize(self) -> dict[str, Any]:
        return {
            **self.stats,
            **self.keeper.stats(),
            "id_events": self.keeper.events,
            "cut_frames": self.keeper.cuts,
        }

    def null_result(self, frame_idx: int) -> PlayersFrame:
        return PlayersFrame(frame=frame_idx, players=None)

    def make_file(self, video: VideoMeta, results: list[PlayersFrame]) -> PlayersFile:
        return PlayersFile(video=video, frames=results)
