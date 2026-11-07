"""Diagnose ball events of a pipeline run: every direction-change candidate with its features,
which ones the old hit rule (feat/ball-stage) and the current rules call a hit, and how
they match the GT hit frames (+-tol).

Usage: python scripts/diag_ball.py --run DIR --match FinalF_1 [--trajectory gt|kalman]
       [--tol 3] [--csv out.csv]

Prints every false-positive hit of the old rule with its features, then for true vs
false hits: how many look like a floor bounce (down -> up in the image, inside the court),
how many are near a wall, go away from the opponents, or slow down. No models.
"""

import argparse
import csv
import json
from pathlib import Path

from pipeline import config
from pipeline.ball.events import (
    EventConfig,
    candidates,
    classify,
    detect_events,
    toward_opponents,
    wrists_from,
)
from pipeline.ball.kalman import KalmanConfig, raw_points, track
from pipeline.ball.stage import load_stage_cfg
from pipeline.court.homography import compute_homography, corners_path, load_corners
from pipeline.data.padeltracker import convert
from pipeline.schemas import PlayersFile, PoseFile


def load_run(run: Path, match: str, dataset_root: Path | None, trajectory: str):
    """(points, wrists, times, homography, cut times, GT hit frames, video) of a run."""
    players = PlayersFile.load(run / "players.json")
    pose = PoseFile.load(run / "pose.json")
    video = players.video
    start, end = video.start_frame, video.start_frame + video.n_frames - 1
    video_path = Path(video.path)
    if not video_path.exists():
        root = dataset_root or config.dataset_root()
        video_path = root / Path(video.path.replace("\\", "/")).name
    gt = convert(match, start, end, run / "gt", dataset_root, video_path)
    shots = gt.files.get("shots.json")
    hit_truth = sorted(s.hit_frame for s in shots.shots if s.hit_frame is not None)

    cfg = load_stage_cfg()
    ecfg = EventConfig.from_dict(cfg["events_cfg"])
    dets = json.loads((run / "ball_detections.json").read_text(encoding="utf-8"))
    rows = dets["frames"]
    frames, times = [r["frame"] for r in rows], [r["t"] for r in rows]
    t_of = dict(zip(frames, times, strict=True))
    if trajectory == "gt":
        gb = {f.frame: f for f in gt.files["ball.json"].frames}
        cands = [
            None if (g := gb.get(f)) is None or g.visible is None
            else ([(g.x, g.y, 1.0)] if g.visible else [])
            for f in frames
        ]  # fmt: skip
        pts = raw_points(frames, times, cands)
    else:
        cands = [
            [tuple(c) for c in r["candidates"]] if r["candidates"] is not None else None
            for r in rows
        ]
        kcfg = KalmanConfig.from_dict(cfg["kalman_cfg"])
        pts = track(frames, times, cands, set(dets["cuts"]), kcfg, (video.width, video.height))
    points = [(p.frame, p.t, p.x, p.y) for p in pts if p.x is not None]
    players_at = {f.frame: f for f in players.frames}
    wrists = {}
    for pf in pose.frames:
        w = wrists_from(pf, players_at.get(pf.frame), ecfg.hit_wrist_dist)
        if w and pf.frame in t_of:
            wrists[pf.frame] = w
    corners = load_corners(corners_path(video.path.replace("\\", "/")))
    cuts_t = [t_of[f] for f in dets["cuts"] if f in t_of]
    return points, wrists, t_of, compute_homography(corners), cuts_t, hit_truth, ecfg


def nearest(frame: int, truth: list[int]) -> int | None:
    return min((g - frame for g in truth), key=abs, default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--match", default="FinalF_1")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--trajectory", choices=("gt", "kalman"), default="gt")
    parser.add_argument("--tol", type=int, default=3)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    points, wrists, t_of, h, cuts_t, truth, ecfg = load_run(
        args.run, args.match, args.dataset_root, args.trajectory
    )
    cands = candidates(points, wrists, t_of, h, ecfg)
    final = {e["frame"]: e["type"] for e in detect_events(points, wrists, t_of, h, ecfg, cuts_t)}
    rows = []
    for c in cands:
        near = nearest(c["frame"], truth)
        old_hit = (
            c["wrist_rel"] is not None
            and c["wrist_rel"] <= 1.0
            and (c["turn_deg"] >= 40 or max(c["speedup"], 1 / c["speedup"]) >= 1.8)
        )
        kind, _ = classify(c, ecfg)
        rows.append({
            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()},
            "toward": round(toward_opponents(c), 3),
            "vy_flip": c["vy_in"] - c["vy_out"] >= ecfg.bounce_kink_px_s,
            "gt_hit_dist": near,
            "is_gt_hit": near is not None and abs(near) <= args.tol,
            "old_hit": old_hit,
            "class": kind,
            "final": final.get(c["frame"]),
        })  # fmt: skip

    print(
        f"{args.run.name} ({args.trajectory} ball): {len(cands)} candidates, {len(truth)} GT hits"
    )
    old_fp = [r for r in rows if r["old_hit"] and not r["is_gt_hit"]]
    old_tp = [r for r in rows if r["old_hit"] and r["is_gt_hit"]]
    cols = ["frame", "turn_deg", "speedup", "wrist_rel", "side", "toward", "vy_flip",
            "court_x", "court_y", "wall_dist_m", "gt_hit_dist", "class"]  # fmt: skip
    print(f"\nOld-rule false-positive hits ({len(old_fp)}):")
    print("  " + " ".join(f"{c:>10s}" for c in cols))
    for r in old_fp:
        print("  " + " ".join(f"{str(r[c]):>10s}" for c in cols))

    def profile(name, rs):
        n = max(len(rs), 1)
        bounce = sum(r["vy_flip"] and (r["wall_dist_m"] or 0) >= -0.5 for r in rs)
        wall = sum(
            r["wall_dist_m"] is not None and r["wall_dist_m"] <= ecfg.wall_margin_m for r in rs
        )
        away = sum(r["toward"] < 0 for r in rs)
        slow = sum(
            r["speedup"] < ecfg.hit_speedup and r["turn_deg"] < ecfg.hit_turn_deg for r in rs
        )
        print(
            f"  {name:16s} n={len(rs):3d}  floor-bounce-like {bounce / n:5.0%}  near/behind wall "
            f"{wall / n:5.0%}  not toward opponents {away / n:5.0%}  "
            f"no speed-up/sharp turn {slow / n:5.0%}"
        )

    print("\nFeature profile (old rule):")
    profile("true hits", old_tp)
    profile("false hits", old_fp)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
