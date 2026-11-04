"""Draw contract files (players, pose, ball, shots) onto a video, for checking them by eye.

Usage:
    python scripts/draw_overlay.py --video VIDEO --gt data/gt/sample
        --out data/gt/sample/overlay.mp4

The video must be the one the files were made from: frame f of the files is drawn on
frame f of the video (files covering a range start at video.start_frame).
"""

import argparse
from pathlib import Path

from pipeline.schemas import BallFile, PlayersFile, PoseFile, ShotsFile
from pipeline.viz import write_overlay


def load(directory: Path, model, name: str):
    path = directory / name
    return model.load(path) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True, help="Directory with the JSON files.")
    parser.add_argument("--out", type=Path, required=True, help="Output .mp4 path.")
    args = parser.parse_args()

    n = write_overlay(
        args.video,
        args.out,
        players=load(args.gt, PlayersFile, "players.json"),
        poses=load(args.gt, PoseFile, "pose.json"),
        balls=load(args.gt, BallFile, "ball.json"),
        shots=load(args.gt, ShotsFile, "shots.json"),
    )
    print(f"Wrote {args.out} ({n} frames)")


if __name__ == "__main__":
    main()
