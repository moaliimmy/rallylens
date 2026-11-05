"""PoseStage: YOLO-Pose on crops around this frame's player boxes (context["players"]).

Same logic as before the streaming refactor; see pipeline/pose/estimate.py for the crop,
person choice and keypoint rules. Batched processing (process_batch) runs the crops of all
frames in the batch through YOLO-Pose in one call.
"""

from typing import Any

import numpy as np

from pipeline import config
from pipeline.pose.estimate import crop_box, load_model, pick_person, to_keypoints
from pipeline.schemas import PlayerPose, PlayersFrame, PoseFile, PoseFrame, VideoMeta
from pipeline.stage import Stage

Crop = tuple[int, int, int, int]


class PoseStage(Stage):
    name = "pose"
    file_name = "pose.json"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        """cfg overrides configs/pose.yaml; cfg["weights_by_name"] loads weights by name."""
        self.cfg = {**config.load_config("pose"), **cfg}
        weights = None if self.cfg.get("weights_by_name") else config.path("weights_dir")
        self.model = load_model(self.cfg["model"], weights)
        self.width, self.height = video.width, video.height
        self.stats = {"players": 0, "no_person_in_crop": 0}

    def _crops(self, pf: PlayersFrame) -> list[Crop]:
        pad = self.cfg["crop_pad"]
        return [crop_box(b.bbox, self.width, self.height, pad) for b in pf.players or []]

    def _predict(self, images: list[np.ndarray]) -> list:
        if not images:
            return []
        cfg = self.cfg
        return self.model.predict(
            images,
            imgsz=cfg["imgsz"],
            conf=cfg["conf"],
            classes=[0],
            device=cfg["device"],
            verbose=False,
        )

    def _poses(self, frame_idx: int, pf: PlayersFrame, crops: list[Crop], results) -> PoseFrame:
        poses = []
        for box, (x1, y1, _, _), result in zip(pf.players, crops, results, strict=True):
            target = (box.bbox[0] - x1, box.bbox[1] - y1, box.bbox[2] - x1, box.bbox[3] - y1)
            i = pick_person([tuple(b) for b in result.boxes.xyxy.tolist()], target)
            if i is None or result.keypoints is None:
                self.stats["no_person_in_crop"] += 1
                kps = [None] * 17
            else:
                kp = result.keypoints
                kps = to_keypoints(
                    kp.xy[i].tolist(), kp.conf[i].tolist(), (x1, y1), self.cfg["min_kpt_conf"]
                )
            poses.append(PlayerPose(player_id=box.player_id, keypoints=kps))
        self.stats["players"] += len(poses)
        return PoseFrame(frame=frame_idx, poses=poses)

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> PoseFrame:
        pf = context["players"]
        if pf.players is None:
            return PoseFrame(frame=frame_idx, poses=None)
        crops = self._crops(pf)
        results = self._predict([frame[y1:y2, x1:x2] for x1, y1, x2, y2 in crops])
        return self._poses(frame_idx, pf, crops, results)

    def process_batch(
        self, frame_idxs: list[int], frames: list[np.ndarray], contexts: list[dict[str, Any]]
    ) -> list[PoseFrame]:
        crops = [self._crops(c["players"]) for c in contexts]
        images = [
            frame[y1:y2, x1:x2]
            for frame, frame_crops in zip(frames, crops, strict=True)
            for x1, y1, x2, y2 in frame_crops
        ]
        results = self._predict(images)
        out, start = [], 0
        for frame_idx, context, frame_crops in zip(frame_idxs, contexts, crops, strict=True):
            pf = context["players"]
            if pf.players is None:
                out.append(PoseFrame(frame=frame_idx, poses=None))
                continue
            end = start + len(frame_crops)
            out.append(self._poses(frame_idx, pf, frame_crops, results[start:end]))
            start = end
        return out

    def finalize(self) -> dict[str, Any]:
        return dict(self.stats)

    def null_result(self, frame_idx: int) -> PoseFrame:
        return PoseFrame(frame=frame_idx, poses=None)

    def make_file(self, video: VideoMeta, results: list[PoseFrame]) -> PoseFile:
        return PoseFile(video=video, frames=results)
