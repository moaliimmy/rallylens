"""Score a YOLO ball detector (the baseline) on exactly TrackNet's targets and metrics.

The target frames and labels are BallDataset's (same split ranges, same frames512
labels.csv, same skipped frames), so both models are scored on identical frames with
pipeline.ball.evaluate.match_predictions. Each target frame is decoded from the original
video and resized to yolo.size (as scripts/make_yolo_ball_dataset.py did for training);
the most confident box gives the ball centre, which is scaled to the extracted frame size
(512x288) before matching. Detections are kept down to a low confidence, so metrics for a
range of confidence thresholds come from one pass. ms/frame: the detector call at batch 1
(pre-processing, inference, NMS) on the resized frame.

Usage: python -m pipeline.ball.yolo_eval --weights best.pt [--frames-dir DIR]
       [--splits val] [--dataset-root PATH] [--video PATH] [--device 0] [--json out.json]
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline import config
from pipeline.ball.data import BallDataset
from pipeline.ball.evaluate import Point, Target, match_predictions, print_metrics
from pipeline.ball.frames import frame_path
from pipeline.sources import VideoFileSource

Detection = tuple[float, float, float]  # x, y (pixels of the detector's input), confidence
Detector = Callable[[np.ndarray], Detection | None]
CONF_SWEEP = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)


def ultralytics_detector(
    weights: str | Path, imgsz: int = 1280, device: str | int | None = None, min_conf: float = 0.05
) -> Detector:
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(img: np.ndarray) -> Detection | None:
        r = model.predict(img, imgsz=imgsz, conf=min_conf, device=device, verbose=False)[0]
        if not len(r.boxes):
            return None
        i = int(r.boxes.conf.argmax())
        x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
        return (x1 + x2) / 2, (y1 + y2) / 2, float(r.boxes.conf[i])

    return detect


def targets_of(dataset: BallDataset) -> list[tuple[str, int, Target]]:
    out = []
    for match, t in dataset.samples:
        visible, x, y = dataset.labels[match][t]
        out.append((match, t, (bool(visible), x if visible else -1.0, y if visible else -1.0)))
    return out


def detect_frames(
    detect: Detector, video: str | Path, frames: list[int], size: tuple[int, int], warmup: int = 3
) -> tuple[dict[int, Detection | None], list[float]]:
    """Detections per frame (in `size` pixels) and the detector's ms per frame."""
    dets: dict[int, Detection | None] = {}
    ms: list[float] = []
    for f, _, img in VideoFileSource(video, min(frames), max(frames), only=set(frames)):
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        start = time.perf_counter()
        dets[f] = detect(small)
        ms.append(1000 * (time.perf_counter() - start))
    return dets, ms[warmup:] if len(ms) > warmup else ms


def evaluate_yolo(
    detect: Detector,
    dataset: BallDataset,
    videos: dict[str, Path],
    size: tuple[int, int] = (1280, 720),
    dist_px: tuple[float, ...] = (4, 8),
    conf: float = 0.25,
) -> dict[str, Any]:
    targets = targets_of(dataset)
    match0, t0 = dataset.samples[0]
    h, w = cv2.imread(str(frame_path(dataset.dir / match0, t0))).shape[:2]  # e.g. 288, 512
    sx, sy = w / size[0], h / size[1]
    dets: dict[tuple[str, int], Detection | None] = {}
    ms: list[float] = []
    for match in sorted({m for m, _, _ in targets}):
        frames = sorted(t for m, t, _ in targets if m == match)
        d, times = detect_frames(detect, videos[match], frames, size)
        dets.update({(match, f): v for f, v in d.items()})
        ms += times

    def preds_at(c: float) -> list[Point | None]:
        out: list[Point | None] = []
        for m, t, _ in targets:
            d = dets[(m, t)]
            out.append((d[0] * sx, d[1] * sy) if d and d[2] >= c else None)
        return out

    gts = [g for _, _, g in targets]
    preds = preds_at(conf)
    result: dict[str, Any] = {"samples": len(targets), "conf": conf}
    for d in dist_px:
        result[f"{d:g}px"] = match_predictions(preds, gts, d)
    result["by_conf"] = {
        f"{c:g}": {f"f1_{d:g}px": match_predictions(preds_at(c), gts, d)["f1"] for d in dist_px}
        for c in CONF_SWEEP
    }
    result["ms_per_frame"] = round(float(np.mean(ms)), 2) if ms else None
    result["ms_per_frame_median"] = round(float(np.median(ms)), 2) if ms else None
    return result


def main() -> None:
    from pipeline.ball.train import frames_dir_from, load_cfg

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True, help="Ultralytics best.pt.")
    parser.add_argument("--config", type=Path, default=config.CONFIG_DIR / "ball.yaml")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Extracted 512x288 frames.")
    parser.add_argument("--splits", default="val")
    parser.add_argument("--scheme", default=None)
    parser.add_argument("--ranges-json", default=None, help="Explicit ranges instead of splits.")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None, help="Only with a single match.")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--device", default=None, help="e.g. 0 or cpu.")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    yc, ev = cfg["yolo"], cfg["eval"]
    dataset = BallDataset(
        frames_dir_from(cfg, args.frames_dir),
        splits=args.splits.split(","),
        scheme=args.scheme or cfg["split_scheme"],
        ranges=json.loads(args.ranges_json) if args.ranges_json else None,
        in_frames=cfg["model"]["in_frames"],
    )
    root = args.dataset_root or config.dataset_root()
    matches = sorted({m for m, _ in dataset.samples})
    if args.video and len(matches) > 1:
        raise ValueError("--video needs a single match")
    videos = {m: args.video or root / f"2022_BCN_{m}.mp4" for m in matches}
    device = args.device
    detect = ultralytics_detector(args.weights, yc["imgsz"], device)
    conf = args.conf if args.conf is not None else yc["conf"]
    m = evaluate_yolo(detect, dataset, videos, tuple(yc["size"]), tuple(ev["dist_px"]), conf)
    m["weights"] = str(args.weights)
    print_metrics(m, ev["dist_px"], str(device))
    print("F1 by confidence:", json.dumps(m["by_conf"]))
    if args.json:
        args.json.write_text(json.dumps(m, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
