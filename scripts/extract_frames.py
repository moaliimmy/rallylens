"""Extract resized frames + ball labels for training the ball model (pipeline/ball/frames.py).

Usage: python scripts/extract_frames.py --match FinalF_1 [--out DIR] [--start 0] [--end N]
       [--video PATH] [--dataset-root PATH] [--size 512 288] [--quality 90]

The dataset root comes from configs/paths.yaml or RALLYLENS_DATASET_ROOT (e.g. on Kaggle);
--out defaults to ball_frames_dir. --end defaults to the match's last ball-labelled frame.
Run it again after an interruption: existing frames are skipped.
"""

import argparse
from pathlib import Path

from pipeline import config
from pipeline.ball.frames import extract
from pipeline.data.padeltracker import MATCHES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", required=True, choices=sorted(MATCHES))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None, help="Last frame (inclusive).")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--size", type=int, nargs=2, default=(512, 288), metavar=("W", "H"))
    parser.add_argument("--quality", type=int, default=90)
    args = parser.parse_args()

    root = args.dataset_root or config.dataset_root()
    video = args.video or root / f"2022_BCN_{args.match}.mp4"
    end = args.end if args.end is not None else MATCHES[args.match].last_ball_frame
    out = args.out or config.path("ball_frames_dir")
    counts = extract(
        video, args.match, args.start, end, out, root / "labels", tuple(args.size), args.quality
    )
    print(f"{out / args.match}: {counts}")


if __name__ == "__main__":
    main()
