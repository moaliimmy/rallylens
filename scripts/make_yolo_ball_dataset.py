"""Export a YOLO-format ball dataset for an Ultralytics yolo11n fine-tune (the baseline).

Usage: python scripts/make_yolo_ball_dataset.py --out DIR [--matches FinalF_1,FinalM_1]
       [--scheme time_block] [--every 2] [--neg-ratio 0.3] [--size 1280 720]
       [--dataset-root PATH] [--video PATH] [--ranges-json '{"train": [[0, 99]], ...}']

train = train + train_extra, val = val of configs/splits.yaml (never test). Then, on a GPU:
    yolo detect train data=DIR/dataset.yaml model=yolo11n.pt imgsz=1280
"""

import argparse
import json
from pathlib import Path

from pipeline import config
from pipeline.ball.data import split_ranges
from pipeline.ball.yolo_export import export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matches", default="FinalF_1,FinalM_1")
    parser.add_argument("--scheme", default="time_block")
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--neg-ratio", type=float, default=0.3)
    parser.add_argument("--min-box", type=float, default=8.0, help="Minimum box side, pixels.")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None, help="Only with a single match.")
    parser.add_argument("--ranges-json", default=None, help="Explicit {set: ranges}, one match.")
    args = parser.parse_args()

    root = args.dataset_root or config.dataset_root()
    train = split_ranges(["train", "train_extra"], args.scheme)
    val = split_ranges(["val"], args.scheme)
    for match in args.matches.split(","):
        if args.ranges_json:
            sets = json.loads(args.ranges_json)
        else:
            sets = {"train": train.get(match, []), "val": val.get(match, [])}
        video = args.video or root / f"2022_BCN_{match}.mp4"
        counts = export(
            video,
            match,
            root / "labels",
            args.out,
            sets,
            args.every,
            tuple(args.size),
            args.min_box,
            args.neg_ratio,
        )
        print(f"{match}: {counts}")
    print(f"Wrote {args.out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
