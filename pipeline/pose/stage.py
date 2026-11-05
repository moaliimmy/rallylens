"""PoseStage: YOLO-Pose on crops around this frame's player boxes (context["players"]).

Same logic as before the streaming refactor; see pipeline/pose/estimate.py for the crop,
person choice and keypoint rules.
"""

from typing import Any

import numpy as np

from pipeline import config
from pipeline.pose.estimate import crop_box, load_model, pick_person, to_keypoints
from pipeline.schemas import PlayerPose, PoseFile, PoseFrame, VideoMeta
from pipeline.stage import Stage


class PoseStage(Stage):
    name = "pose"
    file_name = "pose.json"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        self.cfg = {**config.load_config("pose"), **cfg}
        self.model = load_model(self.cfg["model"], config.path("weights_dir"))
        self.width, self.height = video.width, video.height
        self.stats = {"players": 0, "no_person_in_crop": 0}

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> PoseFrame:
        pf = context["players"]
        if pf.players is None:
            return PoseFrame(frame=frame_idx, poses=None)
        cfg = self.cfg
        crops = [crop_box(b.bbox, self.width, self.height, cfg["crop_pad"]) for b in pf.players]
        results = (
            self.model.predict(
                [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in crops],
                imgsz=cfg["imgsz"],
                conf=cfg["conf"],
                classes=[0],
                device=cfg["device"],
                verbose=False,
            )
            if crops
            else []
        )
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
                    kp.xy[i].tolist(), kp.conf[i].tolist(), (x1, y1), cfg["min_kpt_conf"]
                )
            poses.append(PlayerPose(player_id=box.player_id, keypoints=kps))
        self.stats["players"] += len(poses)
        return PoseFrame(frame=frame_idx, poses=poses)

    def finalize(self) -> dict[str, Any]:
        return dict(self.stats)

    def null_result(self, frame_idx: int) -> PoseFrame:
        return PoseFrame(frame=frame_idx, poses=None)

    def make_file(self, video: VideoMeta, results: list[PoseFrame]) -> PoseFile:
        return PoseFile(video=video, frames=results)
