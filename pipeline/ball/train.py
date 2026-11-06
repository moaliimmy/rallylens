"""Train the TrackNet ball model (config: configs/ball.yaml). Meant for Kaggle/Colab GPUs.

- AdamW with cosine decay over train.iters iterations.
- Loss: "wbce", TrackNetV2's weighted BCE  -[(1-p)^2 y log p + p^2 (1-y) log(1-p)], which
  down-weights the easy background so the tiny ball area counts; or "focal", the
  penalty-reduced focal loss for Gaussian targets (CornerNet), normalised by ball count.
- Mixed precision on CUDA only. Validation every train.val_every iterations (and at the
  end); the best val F1 at eval.best_on_px is saved to <out>/best.pt with its config and
  metrics (out defaults to weights_dir/ball/<run_name>; weights are never committed).
- Weights & Biases logging only if WANDB_API_KEY is set.

Usage: python -m pipeline.ball.train [--config configs/ball.yaml] [--frames-dir DIR]
       [--iters N] [--device cpu|cuda] [--base 64] [--batch 8] [--val-every N]
       [--ranges-json '{"train": {"FinalF_1": [[0, 99]]}, "val": {"FinalF_1": [[100, 149]]}}']
"""

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from pipeline import config
from pipeline.ball.data import BallDataset
from pipeline.ball.evaluate import evaluate
from pipeline.ball.tracknet import TrackNet, count_parameters


def load_cfg(path: str | Path = config.CONFIG_DIR / "ball.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def frames_dir_from(cfg: dict[str, Any], override: str | Path | None = None) -> Path:
    if override:
        return Path(override)
    return Path(cfg["frames_dir"]) if cfg.get("frames_dir") else config.path("ball_frames_dir")


def wbce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    pos = (1 - p) ** 2 * target * F.logsigmoid(logits)
    neg = p**2 * (1 - target) * F.logsigmoid(-logits)
    return -(pos + neg).mean()


def focal_loss(logits: torch.Tensor, target: torch.Tensor, a: float = 2, b: float = 4):
    p = torch.sigmoid(logits)
    peak = target.amax(dim=(2, 3), keepdim=True)
    is_pos = (target >= peak) & (peak > 0.5)  # the Gaussian's centre pixel
    pos = (1 - p) ** a * F.logsigmoid(logits) * is_pos
    neg = (1 - target) ** b * p**a * F.logsigmoid(-logits) * ~is_pos
    return -(pos.sum() + neg.sum()) / is_pos.sum().clamp(min=1)


LOSSES = {"wbce": wbce_loss, "focal": focal_loss}


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _datasets(cfg: dict[str, Any], frames_dir: Path) -> tuple[BallDataset, BallDataset]:
    ranges = cfg.get("ranges") or {}
    common = {"sigma": cfg["sigma"], "in_frames": cfg["model"]["in_frames"]}
    train = BallDataset(
        frames_dir,
        cfg["train_splits"],
        cfg["split_scheme"],
        ranges.get("train"),
        augment=cfg["train"]["augment"],
        **common,
    )
    val = BallDataset(
        frames_dir, cfg["val_splits"], cfg["split_scheme"], ranges.get("val"), **common
    )
    if not len(train) or not len(val):
        raise ValueError(f"empty dataset: {len(train)} train / {len(val)} val samples")
    return train, val


def train(
    cfg: dict[str, Any], frames_dir: str | Path | None = None, out: str | Path | None = None
) -> dict[str, Any]:
    tc, ev = cfg["train"], cfg["eval"]
    device = resolve_device(tc["device"])
    torch.manual_seed(tc["seed"])
    frames_dir = frames_dir_from(cfg, frames_dir)
    out = Path(out) if out else config.path("weights_dir") / "ball" / tc["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    train_set, val_set = _datasets(cfg, frames_dir)
    loader = DataLoader(
        train_set,
        batch_size=tc["batch"],
        shuffle=True,
        drop_last=len(train_set) >= tc["batch"],
        num_workers=tc["num_workers"],
        pin_memory=device == "cuda",
        persistent_workers=tc["num_workers"] > 0,
    )
    model = TrackNet(cfg["model"]["in_frames"], cfg["model"]["base"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["iters"])
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = LOSSES[tc["loss"]]
    key = f"{ev['best_on_px']:g}px"

    run = None
    if os.environ.get("WANDB_API_KEY"):
        import wandb

        run = wandb.init(project=tc["wandb_project"], name=tc["run_name"], config=cfg)
    print(
        f"{len(train_set)} train / {len(val_set)} val samples, "
        f"{count_parameters(model) / 1e6:.2f} M params, {device}"
    )

    best: dict[str, Any] = {"f1": -1.0}
    it, start = 0, time.perf_counter()
    while it < tc["iters"]:
        for x, target, _ in loader:
            model.train()
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            it += 1
            if it % 10 == 0 or it == 1:
                print(f"iter {it}/{tc['iters']} loss {loss.item():.5f}", flush=True)
            log = {"loss": loss.item(), "lr": sched.get_last_lr()[0]}
            if it % tc["val_every"] == 0 or it == tc["iters"]:
                m = evaluate(
                    model, val_set, device, tuple(ev["dist_px"]), ev["threshold"], timing=False
                )
                f1 = m[key]["f1"]
                log.update({f"val/f1_{d:g}px": m[f"{d:g}px"]["f1"] for d in ev["dist_px"]})
                print(f"iter {it}: val F1@{key} {f1:.3f}", flush=True)
                if f1 > best["f1"]:
                    best = {"f1": f1, "iter": it, "metrics": m}
                    torch.save(
                        {"model": model.state_dict(), "cfg": cfg, "iter": it, "val": m},
                        out / "best.pt",
                    )
            if run is not None:
                run.log(log, step=it)
            if it >= tc["iters"]:
                break
    if run is not None:
        run.finish()
    seconds = time.perf_counter() - start
    return {
        "checkpoint": str(out / "best.pt"),
        "best_iter": best.get("iter"),
        f"best_val_f1_{key}": best["f1"],
        "seconds": round(seconds, 1),
        "s_per_iter": round(seconds / max(it, 1), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=config.CONFIG_DIR / "ball.yaml")
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Checkpoint directory.")
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--base", type=int, default=None, help="Model width (64 = TrackNetV2).")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--loss", choices=sorted(LOSSES), default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--ranges-json", default=None, help='{"train": {...}, "val": {...}}')
    args = parser.parse_args()

    cfg = copy.deepcopy(load_cfg(args.config))
    tc = cfg["train"]
    for key, value in {
        "iters": args.iters,
        "device": args.device,
        "batch": args.batch,
        "val_every": args.val_every,
        "num_workers": args.num_workers,
        "loss": args.loss,
        "run_name": args.run_name,
    }.items():
        if value is not None:
            tc[key] = value
    if args.base is not None:
        cfg["model"]["base"] = args.base
    if args.ranges_json:
        cfg["ranges"] = json.loads(args.ranges_json)
    result = train(cfg, args.frames_dir, args.out)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
