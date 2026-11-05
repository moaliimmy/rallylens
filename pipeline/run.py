"""Run the RallyLens pipeline on one video.

Implemented: players -> pose -> court, then rendering (overlay.mp4 on the video, court.mp4
top-down, heatmap_P<id>.png per player). Ball and shots are stubs: with --use-gt-ball /
--use-gt-shots, ground truth converted from PadelTracker100 is used instead (the match is
taken from the video name, e.g. 2022_BCN_FinalF_1_sample.mp4 -> FinalF_1, or --match).
Rallies and tactics are not implemented yet.

With --stride N only every Nth frame is processed; the other frames are null in the output
files and are left out of the videos (which then play at fps / N).

Usage: python -m pipeline.run --video VIDEO --out DIR [--start 0] [--end 406] [--stride 1]
       [--stages players,pose,court,render] [--use-gt-ball] [--use-gt-shots]
"""

import argparse
import json
import re
import time
from pathlib import Path

from pipeline.court.homography import corners_path, load_corners
from pipeline.schemas import validate_match

STAGES: list[tuple[str, str]] = [
    ("players", "players.json"),
    ("ball", "ball.json"),
    ("pose", "pose.json"),
    ("court", "court_coords.json"),
    ("shots", "shots.json"),
    ("rallies", "rallies.json"),
    ("tactics", "report.json"),
]
RUNNABLE = ("players", "pose", "court", "render")


def infer_match(video: str | Path) -> str | None:
    """PadelTracker100 match name from a video file name, e.g. FinalF_1."""
    m = re.search(r"(Final[FM]_\d+)", Path(video).name)
    return m.group(1) if m else None


def parse_stages(text: str) -> list[str]:
    stages = [s.strip() for s in text.split(",") if s.strip()]
    unknown = set(stages) - set(RUNNABLE)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown stages {sorted(unknown)}; choose from {RUNNABLE}"
        )
    if "players" not in stages:
        raise argparse.ArgumentTypeError("the players stage is required (pose and court use it)")
    return stages


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RallyLens pipeline on one video.")
    parser.add_argument("--video", type=Path, required=True, help="Path to the input video.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--start", type=int, default=0, help="First frame (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="Last frame (inclusive).")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    parser.add_argument(
        "--stages",
        type=parse_stages,
        default=list(RUNNABLE),
        help=f"Comma-separated, from {','.join(RUNNABLE)} (default: all).",
    )
    parser.add_argument(
        "--corners", type=Path, default=None, help="Default: court_dir/<video>.yaml"
    )
    parser.add_argument("--use-gt-ball", action="store_true", help="Use PadelTracker100 GT ball.")
    parser.add_argument("--use-gt-shots", action="store_true", help="Use PadelTracker100 GT shots.")
    parser.add_argument("--match", default=None, help="GT match name (default: from video name).")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Default: configs.")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, dict]:
    """Run the requested stages; returns per-stage timings and stats."""
    # Imported here so `--help` and the stage list work without loading torch.
    from pipeline.court.draw import write_court_video, write_heatmaps
    from pipeline.court.project import project
    from pipeline.data.padeltracker import convert
    from pipeline.players.track import track
    from pipeline.pose.estimate import estimate
    from pipeline.viz import write_overlay

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    corners = load_corners(args.corners or corners_path(args.video))
    report: dict[str, dict] = {}
    written: set[str] = set()

    def timed(name: str, fn):
        t = time.perf_counter()
        result = fn()
        report.setdefault(name, {})["seconds"] = round(time.perf_counter() - t, 1)
        return result

    players, stats = timed(
        "players",
        lambda: track(args.video, args.start, args.end, corners=args.corners, stride=args.stride),
    )
    events = {"cut_frames": stats.pop("cut_frames"), "events": stats.pop("id_events")}
    report["players"].update(stats)
    players.save(out / "players.json")
    (out / "id_events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    written.add("players.json")
    end = players.video.start_frame + players.video.n_frames - 1

    ball = shots = None
    if args.use_gt_ball or args.use_gt_shots:
        match = args.match or infer_match(args.video)
        if match is None:
            raise SystemExit("can't tell the GT match from the video name; pass --match")
        gt = timed(
            "ground_truth",
            lambda: convert(match, args.start, end, out / "gt", args.dataset_root, args.video),
        )
        report["ground_truth"]["notes"] = gt.notes
        if args.use_gt_ball:
            ball = gt.files["ball.json"]
            ball.save(out / "ball.json")
            written.add("ball.json")
        if args.use_gt_shots:
            shots = gt.files.get("shots.json")
            if shots is None:
                print("  note: no GT shots for this range (labelled only up to frame 20,099)")
            else:
                shots.save(out / "shots.json")
                written.add("shots.json")

    pose = None
    if "pose" in args.stages:
        pose, stats = timed("pose", lambda: estimate(args.video, players))
        report["pose"].update(stats)
        pose.save(out / "pose.json")
        written.add("pose.json")

    court = None
    if "court" in args.stages:
        court = timed("court", lambda: project(players, corners, ball))
        court.save(out / "court_coords.json")
        written.add("court_coords.json")

    if "render" in args.stages:

        def render() -> dict:
            n = write_overlay(args.video, out / "overlay.mp4", players, pose, ball, shots)
            stats = {"overlay_frames": n}
            if court is not None:
                stats["court_frames"] = write_court_video(court, out / "court.mp4")
                stats["heatmaps"] = len(write_heatmaps(court, out))
            return stats

        report["render"] = timed("render", render) | report.get("render", {})

    # Old outputs of stages that didn't run would mix with this run's files.
    for _, name in STAGES:
        stale = out / name
        if name not in written and stale.exists():
            stale.unlink()
            print(f"  removed stale {stale}")
    validate_match(out)
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Video: {args.video}  frames {args.start}..{args.end or 'end'}  stride {args.stride}")
    report = run(args)
    for stage, _ in STAGES:
        if stage not in report:
            gt_flag = {"ball": args.use_gt_ball, "shots": args.use_gt_shots}.get(stage)
            note = "from GT" if gt_flag else "not implemented (stub)"
            if stage == "pose" or stage == "court":
                note = "skipped (--stages)"
            print(f"  {stage:8} {note}")
    print(f"{'stage':14} {'seconds':>8}  details")
    for stage, info in report.items():
        details = {k: v for k, v in info.items() if k != "seconds"}
        print(f"{stage:14} {info['seconds']:8.1f}  {details}")
    (args.out / "timings.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
