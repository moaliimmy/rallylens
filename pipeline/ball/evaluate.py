"""Evaluate a ball heatmap model: precision / recall / F1 at a distance threshold.

Per target frame (TrackNet convention):
- ball visible: TP if the prediction is within dist_px, FP if it is further away (a wrong
  position), FN if there is no prediction;
- no ball: TN if there is no prediction, FP if there is one (a false alarm).
precision = TP / (TP + FP), recall = TP / (TP + FN). Distances are in the model's input
pixels (512x288: 4 px ~ 15 px and 8 px ~ 30 px in 1080p). Also reports ms/frame of the
forward pass at batch 1.

Usage: python -m pipeline.ball.evaluate --checkpoint best.pt [--frames-dir DIR]
       [--splits val] [--scheme time_block] [--ranges-json '{"FinalF_1": [[100, 149]]}']
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from pipeline.ball.data import BallDataset
from pipeline.ball.tracknet import TrackNet, decode_heatmap

Point = tuple[float, float]
Target = tuple[bool, float, float]  # visible, x, y


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def match_predictions(
    preds: list[Point | None], targets: list[Target], dist_px: float
) -> dict[str, Any]:
    c = {"tp": 0, "fp_far": 0, "fn": 0, "tn": 0, "fp_no_ball": 0}
    for pred, (visible, x, y) in zip(preds, targets, strict=True):
        if visible:
            if pred is None:
                c["fn"] += 1
            elif ((pred[0] - x) ** 2 + (pred[1] - y) ** 2) ** 0.5 <= dist_px:
                c["tp"] += 1
            else:
                c["fp_far"] += 1
        elif pred is None:
            c["tn"] += 1
        else:
            c["fp_no_ball"] += 1
    n_vis = c["tp"] + c["fp_far"] + c["fn"]
    n_no = c["tn"] + c["fp_no_ball"]
    return {
        **_prf(c["tp"], c["fp_far"] + c["fp_no_ball"], c["fn"]),
        "counts": c,
        "visible": {
            "frames": n_vis,
            **_prf(c["tp"], c["fp_far"], c["fn"]),
        },
        "not_visible": {
            "frames": n_no,
            "false_alarm_rate": c["fp_no_ball"] / n_no if n_no else 0.0,
        },
    }


@torch.no_grad()
def predict(
    model: TrackNet,
    dataset: BallDataset,
    device: str,
    threshold: float = 0.5,
    batch: int = 8,
    num_workers: int = 0,
) -> tuple[list[Point | None], list[Target]]:
    model.eval()
    preds: list[Point | None] = []
    targets: list[Target] = []
    for x, _, meta in DataLoader(dataset, batch_size=batch, num_workers=num_workers):
        heat = torch.sigmoid(model(x.to(device))).float().cpu().numpy()[:, 0]
        for i, h in enumerate(heat):
            d = decode_heatmap(h, threshold)
            preds.append(d[:2] if d else None)
            targets.append((bool(meta["visible"][i]), float(meta["x"][i]), float(meta["y"][i])))
    return preds, targets


@torch.no_grad()
def ms_per_frame(model: TrackNet, dataset: BallDataset, device: str, n: int = 20) -> float:
    """Forward pass at batch 1 (after 2 warm-up runs), as in live use."""
    model.eval()
    n = min(n, len(dataset))
    xs = [dataset[i][0][None].to(device) for i in range(min(n + 2, len(dataset)))]
    for x in xs[:2]:
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for x in xs[-n:]:
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / max(n, 1)


def evaluate(
    model: TrackNet,
    dataset: BallDataset,
    device: str,
    dist_px: tuple[float, ...] = (4, 8),
    threshold: float = 0.5,
    batch: int = 8,
    timing: bool = True,
    num_workers: int = 0,
) -> dict[str, Any]:
    preds, targets = predict(model, dataset, device, threshold, batch, num_workers)
    out: dict[str, Any] = {"samples": len(targets)}
    for d in dist_px:
        out[f"{d:g}px"] = match_predictions(preds, targets, d)
    if timing:
        out["ms_per_frame"] = round(ms_per_frame(model, dataset, device), 2)
    return out


def load_checkpoint(path: str | Path, device: str) -> tuple[TrackNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = ckpt["cfg"]["model"]
    model = TrackNet(m["in_frames"], m["base"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def main() -> None:
    from pipeline.ball.train import frames_dir_from

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--splits", default="val", help="Comma-separated, e.g. val.")
    parser.add_argument("--scheme", default=None, help="Default: the checkpoint's.")
    parser.add_argument("--ranges-json", default=None, help="Explicit ranges instead of splits.")
    parser.add_argument("--allow-test", action="store_true", help="Final evaluation only.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="Also write the metrics here.")
    args = parser.parse_args()

    model, ckpt = load_checkpoint(args.checkpoint, args.device)
    cfg = ckpt["cfg"]
    dataset = BallDataset(
        frames_dir_from(cfg, args.frames_dir),
        splits=args.splits.split(","),
        scheme=args.scheme or cfg["split_scheme"],
        ranges=json.loads(args.ranges_json) if args.ranges_json else None,
        sigma=cfg["sigma"],
        in_frames=cfg["model"]["in_frames"],
        allow_test=args.allow_test,
    )
    ev = cfg["eval"]
    m = evaluate(
        model,
        dataset,
        args.device,
        tuple(ev["dist_px"]),
        ev["threshold"],
        args.batch,
        num_workers=args.num_workers,
    )
    m["checkpoint"] = {"path": str(args.checkpoint), "iter": ckpt.get("iter")}
    print_metrics(m, ev["dist_px"], args.device)
    if args.json:
        args.json.write_text(json.dumps(m, indent=1), encoding="utf-8")


def print_metrics(m: dict[str, Any], dist_px: list[float], device: str) -> None:
    for d in dist_px:
        r = m[f"{d:g}px"]
        print(
            f"{d:g} px: P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} | "
            f"visible F1 {r['visible']['f1']:.3f} ({r['visible']['frames']} frames) | "
            f"no-ball false alarms {r['not_visible']['false_alarm_rate']:.3f} "
            f"({r['not_visible']['frames']} frames)"
        )
    print(f"{m['samples']} samples, {m.get('ms_per_frame')} ms/frame on {device}")


if __name__ == "__main__":
    main()
