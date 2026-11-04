"""Evaluate a predicted players.json against a ground-truth players.json.

Usage: python scripts/eval_players.py --pred data/pred/players.json --gt data/gt/sample/players.json
"""

import argparse
import json
from pathlib import Path

from pipeline.players.evaluate import evaluate
from pipeline.schemas import PlayersFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--json", type=Path, default=None, help="Also write the metrics here.")
    args = parser.parse_args()

    m = evaluate(PlayersFile.load(args.pred), PlayersFile.load(args.gt), args.iou)
    print(f"Frames evaluated: {m['frames']}")
    print(f"{'':6} {'precision':>9} {'recall':>7} {'AP@0.5':>7} {'GT':>6} {'pred':>6}")
    for key in ("all", "near", "far"):
        r = m[key]
        print(
            f"{key:6} {r['precision']:9.3f} {r['recall']:7.3f} {r['ap50']:7.3f} "
            f"{r['gt_boxes']:6d} {r['pred_boxes']:6d}"
        )
    print(f"Frames with exactly 4 players: {m['exactly_4_pct']:.1f}%")
    print(
        f"ID changes per GT player: {m['id_changes']} (GT people linked: {m['gt_people_linked']})"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
