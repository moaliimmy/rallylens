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
from pathlib import Path
from typing import Any

from pipeline.players.evaluate import iou
from pipeline.schemas import Keypoint, PlayersFile, PoseFile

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


def load_model(name: str, weights_dir: Path | None):
    """YOLO weights from weights_dir/name, or by name alone (weights_dir None), e.g. on
    Kaggle/Colab. Ultralytics downloads known weights either way."""
    from ultralytics import YOLO  # imported here so the rest of the module doesn't need torch

    if weights_dir is None:
        return YOLO(name)
    weights_dir.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_dir / name))


def estimate(
    video: str | Path, players: PlayersFile, overrides: dict[str, Any] | None = None
) -> tuple[PoseFile, dict[str, Any]]:
    """Run YOLO-Pose on every processed frame of players.json. Returns (pose file, stats).

    A thin wrapper over PoseStage and the runner, replaying players.json frame by frame.
    """
    from pipeline.pose.stage import PoseStage
    from pipeline.runner import JsonFileSink, Runner
    from pipeline.sources import VideoFileSource
    from pipeline.stage import ReplayStage

    meta = players.video
    only = {f.frame for f in players.frames if f.players is not None}
    end = meta.start_frame + meta.n_frames - 1
    source = VideoFileSource(video, meta.start_frame, end, only=only)
    sink = JsonFileSink(video=meta)
    stages = [ReplayStage("players", players), PoseStage()]
    report = Runner(source, stages, [sink], {"pose": overrides or {}}).run()
    stats = dict(report["stages"]["pose"])
    stats.update(seconds=report["seconds"], processed_frames=report["frames"], fps=report["fps"])
    return sink.files["pose.json"], stats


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
