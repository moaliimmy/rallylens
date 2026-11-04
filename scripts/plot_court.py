"""Top-down 20 x 10 m court from court_coords.json: court.mp4 with player trails, plus a
heatmap_P<id>.png per player.

Usage: python scripts/plot_court.py --court DIR/court_coords.json --out DIR [--trail 2]
"""

import argparse
from pathlib import Path

from pipeline.court.draw import write_court_video, write_heatmaps
from pipeline.schemas import CourtFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--court", type=Path, required=True, help="court_coords.json")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--trail", type=float, default=2.0, help="Trail length in seconds.")
    args = parser.parse_args()

    court = CourtFile.load(args.court)
    n = write_court_video(court, args.out / "court.mp4", args.trail)
    print(f"Wrote {args.out / 'court.mp4'} ({n} frames)")
    for path in write_heatmaps(court, args.out):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
