"""Run the full RallyLens pipeline on one video.

Stub for now: parses arguments and prints the stages in order.
"""

import argparse
from pathlib import Path

STAGES: list[tuple[str, str]] = [
    ("players", "players.json"),
    ("ball", "ball.json"),
    ("pose", "pose.json"),
    ("court", "court_coords.json"),
    ("shots", "shots.json"),
    ("rallies", "rallies.json"),
    ("tactics", "report.json"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RallyLens pipeline on one video.")
    parser.add_argument("--video", type=Path, required=True, help="Path to the input video.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Video: {args.video}")
    print(f"Output: {args.out}")
    for i, (stage, output) in enumerate(STAGES, start=1):
        print(f"[{i}/{len(STAGES)}] {stage} -> {args.out / output} (not implemented)")


if __name__ == "__main__":
    main()
