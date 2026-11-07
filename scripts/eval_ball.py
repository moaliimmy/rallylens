"""Evaluate the ball stage of a pipeline run against PadelTracker100 ground truth.

Usage: python scripts/eval_ball.py --run DIR --match FinalF_1 [--dataset-root PATH]
       [--tol 3] [--json out.json]

DIR is a `pipeline.run ... --ball yolo` output (players.json, pose.json, ball_detections.json;
corners from the video's court file). No models and no video decoding: the trajectory is
rebuilt from the saved detections, so filters can be compared on identical detections.

1. Ball position vs GT ball.json, at 15 and 30 px in 1080p (= 4 and 8 px at 512x288, the
   TrackNet/YOLO metrics): the detector's best box per frame (no filter) vs the Kalman
   output (smoothed + filled gaps).
2. Hits vs the GT shots' hit_frame within +-tol frames, for the GT ball trajectory and for
   the YOLO + Kalman trajectory, both with our pose (pose.json) for the wrists. Note: a GT
   hit_frame is itself derived (the frame of the shot run with the ball closest to a GT
   wrist; pipeline/data/padeltracker.py), so it is a proxy for the true contact frame.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from pipeline import config
from pipeline.ball.evaluate import match_predictions
from pipeline.ball.events import EventConfig, detect_events, match_events, wrists_from
from pipeline.ball.kalman import KalmanConfig, raw_points, track
from pipeline.ball.stage import load_stage_cfg
from pipeline.court.homography import compute_homography, corners_path, load_corners
from pipeline.data.padeltracker import convert
from pipeline.schemas import PlayersFile, PoseFile

DIST_PX = (15.0, 30.0)  # 1080p; 4 and 8 px at 512x288


def position_metrics(points, gt_by_frame) -> dict[str, Any]:
    preds, targets = [], []
    for p in points:
        g = gt_by_frame.get(p.frame)
        if g is None or g.visible is None:
            continue  # not labelled in GT: not scored
        targets.append((bool(g.visible), g.x if g.visible else -1.0, g.y if g.visible else -1.0))
        preds.append((p.x, p.y) if p.x is not None else None)
    return {f"{d:g}px": match_predictions(preds, targets, d) for d in DIST_PX} | {
        "frames": len(targets)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--match", default="FinalF_1")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--corners", type=Path, default=None)
    parser.add_argument("--tol", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    run = args.run
    dets = json.loads((run / "ball_detections.json").read_text(encoding="utf-8"))
    players = PlayersFile.load(run / "players.json")
    pose = PoseFile.load(run / "pose.json")
    video = players.video
    start, end = video.start_frame, video.start_frame + video.n_frames - 1
    video_path = Path(video.path)
    if not video_path.exists():  # e.g. a run made on Kaggle: the same video in the local dataset
        video_path = (args.dataset_root or config.dataset_root()) / Path(
            video.path.replace("\\", "/")
        ).name
    gt = convert(args.match, start, end, run / "gt", args.dataset_root, video_path)
    gt_ball = {f.frame: f for f in gt.files["ball.json"].frames}
    shots = gt.files.get("shots.json")
    hit_truth = sorted(s.hit_frame for s in shots.shots if s.hit_frame is not None) if shots else []

    cfg = load_stage_cfg()
    kcfg = KalmanConfig.from_dict(cfg["kalman_cfg"])
    ecfg = EventConfig.from_dict(cfg["events_cfg"])
    corners = load_corners(args.corners or corners_path(video.path))
    homography = compute_homography(corners)

    rows = dets["frames"]
    frames = [r["frame"] for r in rows]
    times = [r["t"] for r in rows]
    cands = [None if r["candidates"] is None else [tuple(c) for c in r["candidates"]] for r in rows]
    cuts = set(dets.get("cuts", []))
    t_of = dict(zip(frames, times, strict=True))

    players_at = {f.frame: f for f in players.frames}
    wrists = {}
    for pf in pose.frames:
        w = wrists_from(pf, players_at.get(pf.frame), ecfg.hit_wrist_dist)
        if w and pf.frame in t_of:
            wrists[pf.frame] = w

    raw = raw_points(frames, times, cands)
    kal = track(frames, times, cands, cuts, kcfg, (video.width, video.height))
    gt_cands = [
        None if (g := gt_ball.get(f)) is None or g.visible is None
        else ([(g.x, g.y, 1.0)] if g.visible else [])
        for f in frames
    ]  # fmt: skip
    gt_pts = raw_points(frames, times, gt_cands)

    def events_of(points):
        pts = [(p.frame, p.t, p.x, p.y) for p in points if p.x is not None]
        cuts_t = [t_of[f] for f in sorted(cuts) if f in t_of]
        return detect_events(pts, wrists, t_of, homography, ecfg, cuts_t)

    result: dict[str, Any] = {
        "run": str(run),
        "frames": [start, end],
        "processed_frames": len(frames),
        "position": {
            "yolo_raw": position_metrics(raw, gt_ball),
            "yolo_kalman": position_metrics(kal, gt_ball),
        },
        "hits": {},
        "bounces": {},
        "walls": {},
        "hit_truth": len(hit_truth),
        "tol_frames": args.tol,
    }
    for name, pts in (("gt_ball", gt_pts), ("yolo_raw", raw), ("yolo_kalman", kal)):
        ev = events_of(pts)
        hits = [e["frame"] for e in ev if e["type"] == "hit"]
        result["hits"][name] = match_events(hits, hit_truth, args.tol)
        result["bounces"][name] = sum(e["type"] == "bounce" for e in ev)
        result["walls"][name] = sum(e["type"] == "wall" for e in ev)

    print(f"Ball on {args.match} {start}-{end} ({len(frames)} processed frames)")
    head = ("trajectory", "dist", "P", "R", "F1", "visF1", "FA rate")
    print("{:12s} {:>5s} {:>6s} {:>6s} {:>6s} {:>6s} {:>7s}".format(*head))
    for name, m in result["position"].items():
        for d in DIST_PX:
            r = m[f"{d:g}px"]
            print(
                f"{name:12s} {d:>4g}px {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} "
                f"{r['visible']['f1']:6.3f} {r['not_visible']['false_alarm_rate']:7.3f}"
            )
    print(f"\nHits vs GT hit_frame (+-{args.tol} frames, {len(hit_truth)} GT hits, our pose):")
    for name, m in result["hits"].items():
        print(
            f"  {name:12s} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
            f"({m['tp']}/{m['pred']} predicted), bounces {result['bounces'][name]}, "
            f"walls {result['walls'][name]}"
        )
    if args.json:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
