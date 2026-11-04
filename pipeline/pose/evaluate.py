"""PCK of predicted poses against ground-truth poses.

Predicted and GT players are paired per frame by box IoU (Hungarian matching, IoU > 0.1),
not by player_id: GT IDs are positional and predicted IDs come from the tracker, so the IDs
don't have to agree. For every paired player and every GT keypoint that is labelled (not
null), the prediction is correct if its keypoint exists and lies within alpha x the GT box
height of the GT keypoint. GT players with no paired prediction count all their labelled
keypoints as misses, so PCK includes detection misses. Results are given overall, near vs
far (by GT side), and per keypoint.
"""

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.players.evaluate import iou
from pipeline.schemas import COCO_KEYPOINTS, PlayersFile, PoseFile

MIN_PAIR_IOU = 0.1


def pair_players(pred_boxes: list, gt_boxes: list) -> list[tuple[int, int]]:
    """(pred index, gt index) pairs maximising total IoU, keeping pairs with IoU > 0.1."""
    if not pred_boxes or not gt_boxes:
        return []
    cost = np.array([[1 - iou(p.bbox, g.bbox) for g in gt_boxes] for p in pred_boxes])
    rows, cols = linear_sum_assignment(cost)
    return [(r, c) for r, c in zip(rows, cols, strict=True) if 1 - cost[r, c] > MIN_PAIR_IOU]


def pck(
    pred_pose: PoseFile,
    pred_players: PlayersFile,
    gt_pose: PoseFile,
    gt_players: PlayersFile,
    alpha: float = 0.2,
) -> dict:
    pred_boxes = {f.frame: f.players for f in pred_players.frames}
    pred_poses = {f.frame: f.poses for f in pred_pose.frames}
    gt_poses = {f.frame: f.poses for f in gt_pose.frames}
    hits: dict[str, int] = defaultdict(int)
    totals: dict[str, int] = defaultdict(int)
    gt_count = paired = frames = 0
    for gf in gt_players.frames:
        boxes = pred_boxes.get(gf.frame)
        if gf.players is None or boxes is None or gt_poses.get(gf.frame) is None:
            continue  # GT unlabelled or frame not processed
        frames += 1
        gt_by_id = {p.player_id: p.keypoints for p in gt_poses[gf.frame]}
        pred_by_id = {p.player_id: p.keypoints for p in pred_poses.get(gf.frame) or []}
        partner = {c: r for r, c in pair_players(boxes, gf.players)}
        for j, g in enumerate(gf.players):
            gt_count += 1
            pred_kps = pred_by_id.get(boxes[partner[j]].player_id) if j in partner else None
            paired += pred_kps is not None
            limit = alpha * (g.bbox[3] - g.bbox[1])
            for k, gt_kp in enumerate(gt_by_id.get(g.player_id, [])):
                if gt_kp is None:
                    continue
                p = pred_kps[k] if pred_kps else None
                ok = p is not None and math.dist(p[:2], gt_kp[:2]) <= limit
                for key in ("all", g.side, COCO_KEYPOINTS[k]):
                    totals[key] += 1
                    hits[key] += ok
    rate = {key: hits[key] / totals[key] for key in totals}
    return {
        "alpha": alpha,
        "frames": frames,
        "pck": rate.get("all", float("nan")),
        "near": rate.get("near", float("nan")),
        "far": rate.get("far", float("nan")),
        "keypoints_evaluated": totals["all"],
        "gt_players": gt_count,
        "paired_pct": 100 * paired / gt_count if gt_count else float("nan"),
        "per_keypoint": {name: rate[name] for name in COCO_KEYPOINTS if name in rate},
    }
