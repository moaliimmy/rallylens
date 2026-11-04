"""Evaluate predicted pose.json against ground truth: PCK (default alpha 0.2 of GT box height).

Usage: python scripts/eval_pose.py --pred DIR --gt data/gt/sample [--alpha 0.2]
(each directory holds pose.json and players.json)
"""

import argparse
import json
from pathlib import Path

from pipeline.pose.evaluate import pck
from pipeline.schemas import PlayersFile, PoseFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--json", type=Path, default=None, help="Also write the metrics here.")
    args = parser.parse_args()

    m = pck(
        PoseFile.load(args.pred / "pose.json"),
        PlayersFile.load(args.pred / "players.json"),
        PoseFile.load(args.gt / "pose.json"),
        PlayersFile.load(args.gt / "players.json"),
        args.alpha,
    )
    print(f"PCK@{m['alpha']}: all {m['pck']:.3f}  near {m['near']:.3f}  far {m['far']:.3f}")
    print(
        f"{m['frames']} frames, {m['keypoints_evaluated']} GT keypoints, "
        f"{m['paired_pct']:.1f}% of GT players paired with a prediction"
    )
    worst = sorted(m["per_keypoint"].items(), key=lambda kv: kv[1])[:5]
    print("Hardest keypoints: " + ", ".join(f"{k} {v:.2f}" for k, v in worst))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
