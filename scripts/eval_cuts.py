"""Evaluate the image-based cut detector on a video against hand-checked cut frames.

Usage: python scripts/eval_cuts.py --video VIDEO --truth tests/data/finalf_cuts_0_15000.json
       [--stride 3] [--show-ratios]

Runs only CutDetector (no models), so it is fast and light. The truth file holds the first
frame of each new shot and the frame range it covers.
"""

import argparse
import json
from pathlib import Path

from pipeline.cuts import CutStage, match_cuts
from pipeline.sources import VideoFileSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--show-ratios", action="store_true", help="Print the score ratio at cuts.")
    args = parser.parse_args()

    truth = json.loads(args.truth.read_text())
    start, end = truth["frames"]
    source = VideoFileSource(args.video, start, end, args.stride)
    stage = CutStage()
    stage.init({}, source.video)
    ratios = {}
    for f, t, img in source:
        ratios[f] = stage.process(f, img, {"timestamp": t}).ratio
    pred = stage.cuts

    m = match_cuts(pred, truth["cuts"], args.stride)
    print(f"stride {args.stride}: {len(pred)} detected, {len(truth['cuts'])} true")
    print(f"precision {m['precision']:.3f}  recall {m['recall']:.3f}")
    print(f"misses: {m['misses']}")
    print(f"false alarms: {m['false_alarms']}")
    if args.show_ratios:
        near = {f for c in truth["cuts"] for f in range(c - 1, c + args.stride + 1)}
        other = max((r, f) for f, r in ratios.items() if f not in near)
        weakest = min(
            max(ratios.get(f, 0.0) for f in range(c - 1, c + args.stride + 1))
            for c in truth["cuts"]
        )
        print(f"weakest true cut ratio {weakest:.1f}; ", end="")
        print(f"strongest other frame {other[0]:.1f} at {other[1]}")


if __name__ == "__main__":
    main()
