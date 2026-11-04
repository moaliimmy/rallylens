"""Pose stage baseline: pretrained YOLO-Pose run on crops around the tracked player boxes.

For every processed frame, each player box from players.json is grown by crop_pad, cropped
and passed to YOLO-Pose (all crops of a frame in one batch). In each crop the detected
person whose box overlaps the player's box most is kept, so poses keep our player IDs.
Keypoints are mapped back to full-frame pixels; keypoints below min_kpt_conf become null.
Frames whose players are null (not processed) get poses null.

Settings come from configs/pose.yaml.

Usage: python -m pipeline.pose.estimate --video VIDEO --players DIR/players.json --out DIR
"""

import argparse
import time
from pathlib import Path
from typing import Any

import cv2

from pipeline import config
from pipeline.players.evaluate import iou
from pipeline.schemas import Keypoint, PlayerPose, PlayersFile, PoseFile, PoseFrame

BBox = tuple[float, float, float, float]


def crop_box(bbox: BBox, width: int, height: int, pad: float) -> tuple[int, int, int, int]:
    """Integer xyxy crop around a box, grown by pad x its size on each side, inside the image."""
    x1, y1, x2, y2 = bbox
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (
        max(0, int(x1 - dx)),
        max(0, int(y1 - dy)),
        min(width, int(x2 + dx + 1)),
        min(height, int(y2 + dy + 1)),
    )


def pick_person(boxes: list[BBox], target: BBox) -> int | None:
    """Index of the detected box (crop coordinates) overlapping the target box most."""
    if not boxes:
        return None
    best = max(range(len(boxes)), key=lambda i: iou(boxes[i], target))
    return best if iou(boxes[best], target) > 0 else None


def to_keypoints(
    xy: list[list[float]], conf: list[float], offset: tuple[int, int], min_conf: float
) -> list[Keypoint | None]:
    """Crop keypoints -> full-frame keypoints; low-confidence ones become None."""
    ox, oy = offset
    return [
        (x + ox, y + oy, round(min(max(c, 0.0), 1.0), 4)) if c >= min_conf else None
        for (x, y), c in zip(xy, conf, strict=True)
    ]


def load_model(name: str, weights_dir: Path):
    from ultralytics import YOLO  # imported here so the rest of the module doesn't need torch

    weights_dir.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_dir / name))


def estimate(
    video: str | Path, players: PlayersFile, overrides: dict[str, Any] | None = None
) -> tuple[PoseFile, dict[str, float]]:
    """Run YOLO-Pose on every processed frame of players.json. Returns (pose file, stats)."""
    cfg = {**config.load_config("pose"), **(overrides or {})}
    model = load_model(cfg["model"], config.path("weights_dir"))
    meta = players.video
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta.start_frame)
    frames: list[PoseFrame] = []
    stats = {"players": 0, "no_person_in_crop": 0}
    processed = 0
    t0 = time.perf_counter()
    t_first = t0
    for pf in players.frames:
        if pf.players is None:
            cap.grab()
            frames.append(PoseFrame(frame=pf.frame, poses=None))
            continue
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"video ended at frame {pf.frame}")
        crops = [crop_box(b.bbox, meta.width, meta.height, cfg["crop_pad"]) for b in pf.players]
        results = (
            model.predict(
                [img[y1:y2, x1:x2] for x1, y1, x2, y2 in crops],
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
                stats["no_person_in_crop"] += 1
                kps = [None] * 17
            else:
                kp = result.keypoints
                kps = to_keypoints(
                    kp.xy[i].tolist(), kp.conf[i].tolist(), (x1, y1), cfg["min_kpt_conf"]
                )
            poses.append(PlayerPose(player_id=box.player_id, keypoints=kps))
        stats["players"] += len(poses)
        frames.append(PoseFrame(frame=pf.frame, poses=poses))
        processed += 1
        if processed == 1:
            t_first = time.perf_counter()
    cap.release()
    end_time = time.perf_counter()
    stats.update(
        seconds=round(end_time - t0, 1),
        processed_frames=processed,
        fps=round((processed - 1) / (end_time - t_first), 2) if processed > 1 else 0.0,
    )
    return PoseFile(video=meta, frames=frames), stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose baseline on tracked player boxes.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--players", type=Path, required=True, help="players.json")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    args = parser.parse_args()

    pose, stats = estimate(args.video, PlayersFile.load(args.players))
    pose.save(args.out / "pose.json")
    print(f"Wrote {args.out / 'pose.json'}")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
