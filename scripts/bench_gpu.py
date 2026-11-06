"""Speed benchmark of players + pose + court on a GPU (Kaggle/Colab) or CPU.

Runs the existing pipeline (pipeline/runner.py) with no ground truth and no dataset, for
every combination of stride and batch, and reports ms/frame per stage, total fps and peak
GPU memory. YOLO weights are loaded by name, so Ultralytics downloads them; no
configs/paths.local.yaml is needed.

Setup on Kaggle/Colab (from a clone of the repo):
    pip install -e . --no-deps
    pip install ultralytics lap filterpy ijson pydantic pyyaml

Usage:
    python scripts/bench_gpu.py --video match.mp4 --court corners.yaml --device cuda
        [--start 0] [--end LAST_FRAME] [--strides 1,2,3] [--batch 1,8] [--imgsz 1280]

--imgsz overrides the player detector's input size only (pose runs on small crops with its
own size from configs/pose.yaml). Lower it if a batch runs out of memory.
        [--out bench_results.json]

--batch 1 is the frame-by-frame path used live; larger batches run YOLO on several
frames per call (offline throughput).
"""

import argparse
import gc
import json
import platform
import time
from itertools import product
from pathlib import Path

STAGE_NAMES = ("players", "pose", "court")


def int_list(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def device_name(device: str) -> str:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.device(device))
    return f"CPU ({platform.processor() or platform.machine()})"


def free_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one(args: argparse.Namespace, stride: int, batch: int) -> dict:
    import torch

    from pipeline.court.stage import CourtStage
    from pipeline.players.stage import PlayersStage
    from pipeline.pose.stage import PoseStage
    from pipeline.runner import Runner
    from pipeline.sources import VideoFileSource

    cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model_cfg = {"device": args.device, "weights_by_name": True}
    players_cfg = {**model_cfg, "corners": str(args.court)}
    if args.imgsz:
        players_cfg["imgsz"] = args.imgsz  # pose keeps its own (small) crop size
    configs = {
        "players": players_cfg,
        "pose": dict(model_cfg),
        "court": {"corners": str(args.court)},
    }
    stages = [PlayersStage(), PoseStage(), CourtStage()]
    source = VideoFileSource(args.video, args.start, args.end, stride)
    report = Runner(source, stages, [], configs, batch=batch).run()
    peak_mb = round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None
    del stages
    free_memory()
    return {
        "stride": stride,
        "batch": batch,
        "frames": report["frames"],
        "fps": report["fps"],
        "source_ms_per_frame": report["source_ms_per_frame"],
        "ms_per_frame": {n: report["stages"][n]["ms_per_frame"] for n in STAGE_NAMES},
        "first_frame_ms": {n: report["stages"][n]["first_frame_ms"] for n in STAGE_NAMES},
        "peak_gpu_mb": peak_mb,
    }


def print_table(device: str, rows: list[dict]) -> None:
    print(f"\nDevice: {device}")
    head = f"{'stride':>6} {'batch':>5} {'frames':>6} " + " ".join(f"{n:>9}" for n in STAGE_NAMES)
    print(head + f" {'source':>7} {'fps':>7} {'peak GPU':>9}")
    print(" " * 20 + "   ms/frame" * 3 + "  ms/frame")
    for r in rows:
        if "error" in r:
            print(f"{r['stride']:>6} {r['batch']:>5}  failed: {r['error'][:90]}")
            continue
        stages = " ".join(f"{r['ms_per_frame'][n]:9.1f}" for n in STAGE_NAMES)
        peak = f"{r['peak_gpu_mb']} MB" if r["peak_gpu_mb"] is not None else "-"
        print(
            f"{r['stride']:>6} {r['batch']:>5} {r['frames']:>6} {stages} "
            f"{r['source_ms_per_frame']:7.1f} {r['fps']:7.2f} {peak:>9}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--court", type=Path, required=True, help="Court corners yaml.")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--end", type=int, default=None, help="Last frame, inclusive (default: the last one)."
    )
    parser.add_argument("--strides", type=int_list, default=[1, 2, 3])
    parser.add_argument("--batch", type=int_list, default=[1], help="e.g. 1,8")
    parser.add_argument(
        "--imgsz", type=int, default=None, help="Player detector input size (default: config)."
    )
    parser.add_argument("--out", type=Path, default=Path("bench_results.json"))
    args = parser.parse_args()

    from pipeline.video import read_video_meta

    video = read_video_meta(args.video, args.start, args.end)
    args.end = video.start_frame + video.n_frames - 1  # resolve the default: last frame
    print(f"Frames {args.start}..{args.end} of {args.video}", flush=True)
    device = device_name(args.device)
    rows = []
    for stride, batch in product(args.strides, args.batch):
        print(f"Running stride {stride}, batch {batch} ...", flush=True)
        t = time.perf_counter()
        try:
            rows.append(run_one(args, stride, batch))
        except RuntimeError as e:  # includes CUDA / CPU out of memory: record it, go on
            print(f"  failed: {str(e).splitlines()[0][:200]}", flush=True)
            rows.append({"stride": stride, "batch": batch, "error": str(e).splitlines()[0]})
            free_memory()
            continue
        print(f"  done in {time.perf_counter() - t:.1f} s", flush=True)
    print_table(device, rows)
    result = {
        "device": device,
        "video": str(args.video),
        "frames": [args.start, args.end],
        "imgsz": args.imgsz,
        "runs": rows,
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
