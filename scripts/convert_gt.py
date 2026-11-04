"""Convert PadelTracker100 labels for one match and frame range into our contract files.

Usage: python scripts/convert_gt.py --match FinalF_1 --start 0 --end 406 --out data/gt/sample
"""

import argparse
from pathlib import Path

from pipeline.data.padeltracker import MATCHES, convert


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", required=True, choices=sorted(MATCHES))
    parser.add_argument("--start", type=int, required=True, help="First frame (inclusive).")
    parser.add_argument("--end", type=int, required=True, help="Last frame (inclusive).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--video", type=Path, default=None, help="Default: the match video.")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Default: configs.")
    args = parser.parse_args()

    gt = convert(args.match, args.start, args.end, args.out, args.dataset_root, args.video)
    print(f"Wrote {', '.join(gt.files)} to {args.out} (validated)")
    for key, value in gt.stats.items():
        print(f"  {key}: {value}")
    for note in gt.notes:
        print(f"  note: {note}")


if __name__ == "__main__":
    main()
