"""PlayersStage: the players baseline (YOLO + ByteTrack + IdKeeper) one frame at a time.

Same logic as before the streaming refactor; see pipeline/players/track.py for the
detection, court filter and ID rules.

Batched processing (process_batch, for offline throughput on a GPU) runs YOLO detection on
all frames of the batch in one call, then updates ByteTrack frame by frame with the same
post-processing Ultralytics applies in model.track().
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
        court_dir/<video>.yaml); cfg["weights_by_name"] loads YOLO weights by name only."""
        self.cfg = {**config.load_config("players"), **cfg}
        corners = self.cfg.get("corners") or corners_path(video.path)
        self.h = compute_homography(load_corners(Path(corners)))
        weights = None if self.cfg.get("weights_by_name") else config.path("weights_dir")
        self.model = load_model(self.cfg["model"], weights)
        self.keeper = IdKeeper(
            min_dist_m=self.cfg["reassoc_min_dist_m"],
            max_speed_mps=self.cfg["max_player_speed_mps"],
            hold_s=self.cfg["hold_s"],
            release_s=self.cfg["release_s"],
            dup_dist_m=self.cfg["dup_dist_m"],
            bystander_window_s=self.cfg["bystander_window_s"],
            bystander_still_m=self.cfg["bystander_still_m"],
            bystander_out_m=self.cfg["bystander_out_m"],
        )
        self.stats = {"detections": 0, "outside_court": 0}
        self.last_t: float | None = None
        self.tracker = None  # our own ByteTrack, only used for batched detection

    def _trackers(self) -> list:
        if self.tracker is not None:
            return [self.tracker]
        predictor = getattr(self.model, "predictor", None)
        return list(getattr(predictor, "trackers", None) or [])

    def _set_track_buffer(self, t: float) -> None:
        """Keep ByteTrack's lost tracks for track_buffer_s seconds, whatever the frame rate:
        its buffer counts updates, so set it from the time since the last processed frame.
        On the first frame the tracker uses track_buffer from its yaml."""
        if self.last_t is not None:
            updates = buffer_updates(self.cfg["track_buffer_s"], t - self.last_t)
            for tracker in self._trackers():
                tracker.max_frames_lost = updates
        self.last_t = t

    def _frame_result(
        self, frame_idx: int, t: float, result, context: dict[str, Any]
    ) -> PlayersFrame:
        cfg = self.cfg
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        detections = [
            Detection(tuple(map(float, xyxy)), float(c), tid)
            for xyxy, c, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), ids, strict=True)
        ]
        people = in_court(detections, self.h, cfg["court_side_margin_m"], cfg["court_end_margin_m"])
        self.stats["detections"] += len(detections)
        self.stats["outside_court"] += len(detections) - len(people)
        cuts = context.get("cuts")  # image-based cut detector (pipeline/cuts.py), if running
        n_cuts = len(self.keeper.cuts)
        boxes = self.keeper.update(
            frame_idx,
            t,
            people,
            image_cut=cuts.is_cut if cuts is not None else None,
            suspicious=cuts.suspicious if cuts is not None else False,
        )
        if len(self.keeper.cuts) > n_cuts:
            context["segment_start"] = True  # tells later stages (identity) a new segment began
        return PlayersFrame(frame=frame_idx, players=boxes)

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> PlayersFrame:
        cfg = self.cfg
        t = context["timestamp"]
        self._set_track_buffer(t)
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
        return self._frame_result(frame_idx, t, result, context)

    def _make_tracker(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        args = IterableSimpleNamespace(**YAML.load(check_yaml(self.cfg["tracker"])))
        if args.tracker_type != "bytetrack":
            raise ValueError("batched players detection supports ByteTrack only")
        return BYTETracker(args=args)  # as Ultralytics creates it in track()

    def _track(self, result):
        """Ultralytics' track() post-processing: keep tracked boxes, with their track IDs."""
        import torch

        tracks = self.tracker.update(result.boxes.cpu().numpy(), result.orig_img)
        if len(tracks) == 0:
            if any(not s.is_activated for s in self.tracker.tracked_stracks):
                return result[:0]  # hide new tracks until confirmed
            return result
        tracked = result[tracks[:, -1].astype(int)]
        tracked.update(boxes=torch.as_tensor(tracks[:, :-1], device=result.boxes.data.device))
        return tracked

    def process_batch(
        self, frame_idxs: list[int], frames: list[np.ndarray], contexts: list[dict[str, Any]]
    ) -> list[PlayersFrame]:
        cfg = self.cfg
        if self.tracker is None:
            self.tracker = self._make_tracker()
        results = self.model.predict(
            list(frames),
            classes=[0],
            imgsz=cfg["imgsz"],
            conf=cfg["conf"],
            iou=cfg["iou"],
            device=cfg["device"],
            verbose=False,
        )
        out = []
        for frame_idx, context, result in zip(frame_idxs, contexts, results, strict=True):
            t = context["timestamp"]
            self._set_track_buffer(t)
            out.append(self._frame_result(frame_idx, t, self._track(result), context))
        return out

    def finalize(self) -> dict[str, Any]:
        return {
            **self.stats,
            **self.keeper.stats(),
            "id_events": self.keeper.events,
            "cut_frames": self.keeper.cuts,
            "cut_sources": self.keeper.cut_sources,
        }

    def null_result(self, frame_idx: int) -> PlayersFrame:
        return PlayersFrame(frame=frame_idx, players=None)

    def make_file(self, video: VideoMeta, results: list[PlayersFrame]) -> PlayersFile:
        return PlayersFile(video=video, frames=results)
