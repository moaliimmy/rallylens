"""Run the RallyLens pipeline on one video, or live on a stream.

The pipeline is frame-by-frame: a frame source (pipeline/sources.py) feeds each frame
through the stages in order (pipeline/stage.py, pipeline/runner.py), and sinks receive the
per-frame results.

Offline (--video): players -> pose -> ball -> court, written as our contract files, then
rendering (overlay.mp4 on the video with the ball trail and events, court.mp4 top-down,
heatmap_P<id>.png per player). The ball stage runs with --ball gt|yolo|tracknet (gt
replays PadelTracker100 ground truth; --use-gt-ball is the same as --ball gt); its raw
detections also go to ball_detections.json. Shots: --shots model classifies hit
candidates with a trained model (pipeline/shots/, configs/shots.yaml stage.model or
--shots-model; needs --ball and the pose stage); --use-gt-shots uses ground truth (the
match is taken from the video name, e.g. 2022_BCN_FinalF_1_sample.mp4 -> FinalF_1, or
--match). Rallies and tactics are not implemented yet. With --stride N only
every Nth frame is processed; the other frames are null in the output files and are left
out of the videos (which then play at fps / N).

Live (--live URL|INDEX): players + court on an RTSP/HTTP stream, a webcam index or a video
file played as a stream; prints fps once per second. Needs --corners.

Usage: python -m pipeline.run --video VIDEO --out DIR [--start 0] [--end 406] [--stride 1]
       [--stages players,pose,court,render] [--ball gt|yolo|tracknet] [--ball-checkpoint PT]
       [--no-kalman] [--use-gt-shots | --shots model [--shots-model JOBLIB]]
       python -m pipeline.run --live URL --corners FILE [--max-seconds 20]
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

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
    parser.add_argument("--video", type=Path, default=None, help="Path to the input video.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory.")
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
    parser.add_argument(
        "--ball", choices=("gt", "yolo", "tracknet"), default=None, help="Ball detector."
    )
    parser.add_argument("--ball-checkpoint", type=Path, default=None, help="TrackNet best.pt.")
    parser.add_argument("--no-kalman", action="store_true", help="Raw ball detections only.")
    parser.add_argument("--use-gt-ball", action="store_true", help="Same as --ball gt.")
    parser.add_argument("--use-gt-shots", action="store_true", help="Use PadelTracker100 GT shots.")
    parser.add_argument(
        "--shots", choices=("model",), default=None, help="Classify shots with a trained model."
    )
    parser.add_argument("--shots-model", type=Path, default=None, help="ShotModel .joblib.")
    parser.add_argument("--match", default=None, help="GT match name (default: from video name).")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Default: configs.")
    parser.add_argument(
        "--live", default=None, help="Stream URL, webcam index or video file: players + court live."
    )
    parser.add_argument("--max-seconds", type=float, default=None, help="Stop live after this.")
    args = parser.parse_args(argv)
    if args.live is None and (args.video is None or args.out is None):
        parser.error("--video and --out are required (or use --live)")
    if args.live is not None and args.corners is None:
        parser.error("--live needs --corners")
    if args.use_gt_ball:
        if args.ball not in (None, "gt"):
            parser.error("--use-gt-ball conflicts with --ball " + args.ball)
        args.ball = "gt"
    args.use_gt_ball = args.ball == "gt"
    if args.shots and args.use_gt_shots:
        parser.error("--shots model conflicts with --use-gt-shots")
    if args.shots and (args.ball is None or "pose" not in args.stages):
        parser.error("--shots model needs --ball and the pose stage")
    if args.ball == "tracknet" and args.ball_checkpoint is None:
        parser.error("--ball tracknet needs --ball-checkpoint")
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the requested stages offline; returns the report (timings and stage stats)."""
    # Imported here so `--help` and the stage list work without loading torch.
    from pipeline.ball.stage import BallStage
    from pipeline.court.draw import write_court_video, write_heatmaps
    from pipeline.court.stage import CourtStage
    from pipeline.cuts import CutStage
    from pipeline.data.padeltracker import convert
    from pipeline.players.identity import IdentityStage
    from pipeline.players.stage import PlayersStage
    from pipeline.pose.stage import PoseStage
    from pipeline.runner import JsonFileSink, Runner
    from pipeline.shots.stage import ShotsStage
    from pipeline.sources import VideoFileSource
    from pipeline.viz import write_overlay

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    corners = load_corners(args.corners or corners_path(args.video))
    source = VideoFileSource(args.video, args.start, args.end, args.stride)
    video = source.video
    end = video.start_frame + video.n_frames - 1
    report: dict[str, Any] = {}
    written: set[str] = set()

    gt_ball = shots = None
    if args.use_gt_ball or args.use_gt_shots:
        match = args.match or infer_match(args.video)
        if match is None:
            raise SystemExit("can't tell the GT match from the video name; pass --match")
        t = time.perf_counter()
        gt = convert(match, args.start, end, out / "gt", args.dataset_root, args.video)
        report["ground_truth"] = {"seconds": round(time.perf_counter() - t, 1), "notes": gt.notes}
        if args.use_gt_ball:
            gt_ball = gt.files["ball.json"]
        if args.use_gt_shots:
            shots = gt.files.get("shots.json")
            if shots is None:
                print("  note: no GT shots for this range (labelled only up to frame 20,099)")
            else:
                shots.save(out / "shots.json")
                written.add("shots.json")

    # Scene cuts first (they reset the tracker), identity last (it needs pose and positions).
    # Ball after pose (hits need the wrists) and before court (which projects the ball).
    stages = [CutStage(), PlayersStage()]
    if "pose" in args.stages:
        stages.append(PoseStage())
    ball_stage = None
    if args.ball is not None:
        ball_stage = BallStage()
        stages.append(ball_stage)
    if "court" in args.stages:
        stages.append(CourtStage())
    stages.append(IdentityStage())
    shots_stage = None
    if args.shots:  # last: it reads every stage's final (smoothed, relabelled) results
        shots_stage = ShotsStage()
        stages.append(shots_stage)
    configs = {
        "shots": {"model_path": args.shots_model, "corners": corners},
        "players": {"corners": args.corners},
        "court": {"corners": corners, "ball": gt_ball},
        "identity": {"corners": corners},
        "ball": {
            "detector": args.ball,
            "ball_file": gt_ball,
            "corners": corners,
            "tracknet_checkpoint": args.ball_checkpoint,
            **({"kalman": False} if args.no_kalman else {}),
        },
    }
    sink = JsonFileSink(out)
    result = Runner(source, stages, [sink], configs).run()
    written |= set(sink.files)

    players_stats = result["stages"]["players"]
    events = {
        "cut_frames": players_stats.pop("cut_frames"),
        "cut_sources": players_stats.pop("cut_sources"),
        "events": players_stats.pop("id_events"),
    }
    (out / "id_events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    identity = result["stages"]["identity"].pop("segments")
    (out / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    result["stages"]["cuts"].pop("image_cut_frames")
    ball = sink.files.get("ball.json")
    if ball_stage is not None:
        (out / "ball_detections.json").write_text(
            json.dumps(ball_stage.detections()), encoding="utf-8"
        )
        kinds = [e.type for e in ball.events]
        result["stages"]["ball"].update(
            {"hits": kinds.count("hit"), "bounces": kinds.count("bounce")}
        )
    if shots_stage is not None:
        result["stages"]["shots"].update(shots_stage.stats)
        shots = sink.files.get("shots.json")
    report["runner"] = {k: v for k, v in result.items() if k != "stages"}
    report.update(result["stages"])

    # Rallies + tactics (offline post-processing from the contract files, like rendering).
    if shots is not None:
        from pipeline.rallies.build import build_rallies
        from pipeline.tactics.build import build_report

        rallies_file = build_rallies(shots, ball, events["cut_frames"], video=video)
        rallies_file.save(out / "rallies.json")
        written.add("rallies.json")
        report["rallies"] = {"count": len(rallies_file.rallies)}

        report_file = build_report(
            shots, rallies_file, sink.files.get("court_coords.json"), video=video
        )
        report_file.save(out / "report.json")
        written.add("report.json")
        report["tactics"] = {
            "players": len(report_file.players),
            "insights": len(report_file.insights),
        }

    if "render" in args.stages:
        t = time.perf_counter()
        players = sink.files["players.json"]
        pose = sink.files.get("pose.json")
        court = sink.files.get("court_coords.json")
        render = {
            "overlay_frames": write_overlay(
                args.video, out / "overlay.mp4", players, pose, ball, shots
            )
        }
        if court is not None:
            render["court_frames"] = write_court_video(court, out / "court.mp4")
            render["heatmaps"] = len(write_heatmaps(court, out))
        report["render"] = {"seconds": round(time.perf_counter() - t, 1), **render}

    # Old outputs of stages that didn't run would mix with this run's files.
    for _, name in STAGES:
        stale = out / name
        if name not in written and stale.exists():
            stale.unlink()
            print(f"  removed stale {stale}")
    validate_match(out)
    return report


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    """Players + court on a live stream, printing fps once per second."""
    from pipeline.court.stage import CourtStage
    from pipeline.cuts import CutStage
    from pipeline.players.identity import IdentityStage
    from pipeline.players.stage import PlayersStage
    from pipeline.runner import CallbackSink, Runner
    from pipeline.sources import LiveSource

    source = LiveSource(args.live, max_seconds=args.max_seconds)
    print(f"Live: {args.live}  {source.video.width}x{source.video.height} @ {source.fps:.1f} fps")
    state = {"t0": None, "last": 0.0, "n": 0}

    def show(frame_idx: int, timestamp: float, context: dict[str, Any]) -> None:
        now = time.perf_counter()
        if state["t0"] is None:
            state["t0"] = now  # start counting after the first frame (model warm-up)
            return
        state["n"] += 1
        elapsed = now - state["t0"]
        if elapsed - state["last"] >= 1.0:
            state["last"] = elapsed
            players = context["players"].players or []
            print(
                f"{elapsed:6.1f}s  processed {state['n'] / elapsed:5.2f} fps | "
                f"stream {source.read} frames | dropped {source.dropped} | players {len(players)}"
            )

    corners = load_corners(args.corners)
    configs = {
        "players": {"corners": args.corners},
        "court": {"corners": corners},
        "identity": {"corners": corners},
    }
    stages = [CutStage(), PlayersStage(), CourtStage(), IdentityStage()]
    return Runner(source, stages, [CallbackSink(show)], configs).run()


def print_report(report: dict[str, Any]) -> None:
    runner = report.get("runner", report)
    print(
        f"{runner['frames']} frames in {runner['seconds']} s: {runner['fps']} fps after the first "
        f"frame, source {runner['source_ms_per_frame']} ms/frame, dropped {runner['dropped']}"
    )
    stages = report.get("stages", report)
    print(f"{'stage':14} {'ms/frame':>9}  details")
    for name, info in stages.items():
        if not isinstance(info, dict) or name == "runner":
            continue
        if "ms_per_frame" in info:
            details = {k: v for k, v in info.items() if k not in ("ms_per_frame", "id_events")}
            print(f"{name:14} {info['ms_per_frame']:9.1f}  {details}")
        else:
            print(f"{name:14} {'':9}  {info}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.live is not None:
        report = run_live(args)
        print_report(report)
        return
    print(f"Video: {args.video}  frames {args.start}..{args.end or 'end'}  stride {args.stride}")
    report = run(args)
    for stage, _ in STAGES:
        if stage not in report:
            gt_flag = {"ball": args.use_gt_ball, "shots": args.use_gt_shots}.get(stage)
            note = "from GT" if gt_flag else "not implemented (stub)"
            if stage == "ball":
                note = "off (use --ball gt|yolo|tracknet)"
            if stage == "pose" or stage == "court":
                note = "skipped (--stages)"
            print(f"  {stage:8} {note}")
    print_report(report)
    (args.out / "timings.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
