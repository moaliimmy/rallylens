"""Evaluate a predicted players.json against a ground-truth players.json.

Usage: python scripts/eval_players.py --pred data/pred/players.json --gt data/gt/sample/players.json
       [--identity-labels FILE]

ID changes are only reported with --identity-labels: a players.json whose player_id values are
hand-labelled identities. The converted GT's IDs are positional (docs/data_contract.md).
"""

import argparse
import json
from pathlib import Path

from pipeline.players.evaluate import evaluate, id_changes
from pipeline.schemas import PlayersFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument(
        "--identity-labels", type=Path, default=None, help="players.json with true identities."
    )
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
    if args.identity_labels:
        ids = id_changes(
            PlayersFile.load(args.pred), PlayersFile.load(args.identity_labels), args.iou
        )
        m["identity"] = ids
        print(
            f"ID changes per player: {ids['id_changes']} ({ids['frames']} identity-labelled frames)"
        )
    else:
        print(
            "ID changes not shown: GT player IDs are positional (they swap when partners cross); "
            "pass --identity-labels with hand-labelled identities."
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
