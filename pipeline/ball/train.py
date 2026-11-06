"""Train the TrackNet ball model (config: configs/ball.yaml). Meant for Kaggle/Colab GPUs.

- AdamW with cosine decay over the whole run; mixed precision on CUDA only.
- Loss: "wbce", TrackNetV2's weighted BCE  -[(1-p)^2 y log p + p^2 (1-y) log(1-p)], which
  down-weights the easy background so the tiny ball area counts; or "focal", the
  penalty-reduced focal loss for Gaussian targets (CornerNet), normalised by ball count.
- Epochs: a number, or "auto": after train.probe_iters iterations the time per epoch
  (training + validation) is measured and printed, and the number of epochs is picked to
  fit train.target_hours.
- Every epoch: validate, save <out>/last.pt (model, optimiser, position, best so far) and
  <out>/best.pt when val F1 at eval.best_on_px improves (weights are never committed).
- Time guard: with train.time_limit_hours the run stops cleanly before that limit (saves
  last.pt mid-epoch). --resume last.pt continues exactly where it stopped (same data order,
  learning rate and W&B run), e.g. from a previous Kaggle version's output.
- Weights & Biases logging only if WANDB_API_KEY is set.

Usage: python -m pipeline.ball.train [--config configs/ball.yaml] [--frames-dir DIR]
       [--out DIR] [--epochs N|auto] [--target-hours 8] [--time-limit-hours 11]
       [--resume last.pt] [--device cpu|cuda] [--base 64] [--batch 8] [--max-iters N]
       [--ranges-json '{"train": {"FinalF_1": [[0, 99]]}, "val": {"FinalF_1": [[100, 149]]}}']
"""

import argparse
import copy
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Sampler, Subset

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


def cosine_lr(base_lr: float, it: int, total: int | None) -> float:
    """Cosine decay to 0 at `total`; constant while the total is still unknown."""
    if not total:
        return base_lr
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(it, total) / total))


def pick_epochs(target_s: float, epoch_s: float) -> int:
    return max(1, int(target_s // max(epoch_s, 1e-9)))


class EpochSampler(Sampler[int]):
    """A fixed shuffle per (seed, epoch), started at batch `skip` - so a resumed run sees
    exactly the batches it has not seen yet."""

    def __init__(self, n: int, seed: int, epoch: int, skip: int, batch: int) -> None:
        g = torch.Generator().manual_seed(seed * 100_003 + epoch)
        self.order = torch.randperm(n, generator=g)[skip * batch :].tolist()

    def __iter__(self) -> Iterator[int]:
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)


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
    cfg: dict[str, Any],
    frames_dir: str | Path | None = None,
    out: str | Path | None = None,
    resume: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = resolve_device(cfg["train"]["device"])
    ckpt = None
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        # the run's own settings win (same data, schedule and model), except where to run
        keep = {k: cfg["train"][k] for k in ("device", "num_workers", "time_limit_hours")}
        cfg = copy.deepcopy(ckpt["cfg"])
        cfg["train"].update(keep)
    tc, ev = cfg["train"], cfg["eval"]
    torch.manual_seed(tc["seed"] + (ckpt["iter"] if ckpt else 0))
    frames_dir = frames_dir_from(cfg, frames_dir)
    out = Path(out) if out else config.path("weights_dir") / "ball" / tc["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    train_set, val_set = _datasets(cfg, frames_dir)
    steps = len(train_set) // tc["batch"] or 1  # batches per epoch (drop_last)
    model = TrackNet(cfg["model"]["in_frames"], cfg["model"]["base"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = LOSSES[tc["loss"]]
    key = f"{ev['best_on_px']:g}px"
    workers = tc["num_workers"]

    def validate(dataset=val_set) -> dict[str, Any]:
        return evaluate(
            model,
            dataset,
            device,
            tuple(ev["dist_px"]),
            ev["threshold"],
            batch=tc["batch"],
            timing=False,
            num_workers=workers,
        )

    # run state (everything needed to resume)
    st: dict[str, Any] = {
        "iter": 0,
        "epoch": 0,
        "step": 0,  # batches done in the current epoch
        "total_iters": None,
        "epochs": None,
        "best_f1": -1.0,
        "best_iter": None,
        "wandb_id": None,
        "finished": False,
    }
    if ckpt:
        if ckpt["steps_per_epoch"] != steps:
            raise ValueError("the frames differ from the resumed run's (steps per epoch)")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        st.update({k: ckpt[k] for k in st})
        if st["finished"]:
            print("resumed run is already finished")
    elif tc["epochs"] != "auto":
        st["epochs"] = int(tc["epochs"])
        st["total_iters"] = st["epochs"] * steps
    if tc.get("max_iters") and st["total_iters"]:
        st["total_iters"] = min(st["total_iters"], tc["max_iters"])

    deadline = None
    if tc.get("time_limit_hours"):
        deadline = t0 + 3600 * tc["time_limit_hours"]

    run = None
    if os.environ.get("WANDB_API_KEY"):
        import wandb

        st["wandb_id"] = st["wandb_id"] or wandb.util.generate_id()
        run = wandb.init(
            project=tc["wandb_project"],
            name=tc["run_name"],
            config=cfg,
            id=st["wandb_id"],
            resume="allow",
        )
    print(
        f"{len(train_set)} train / {len(val_set)} val samples, {steps} batches/epoch, "
        f"{count_parameters(model) / 1e6:.2f} M params, {device}"
        + (f", resumed at iter {st['iter']} (epoch {st['epoch'] + 1})" if ckpt else ""),
        flush=True,
    )

    def save_last() -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "cfg": cfg,
                "steps_per_epoch": steps,
                **st,
            },
            out / "last.pt.tmp",
        )
        os.replace(out / "last.pt.tmp", out / "last.pt")

    def end_epoch_validation() -> dict[str, Any]:
        m = validate()
        f1 = m[key]["f1"]
        log = {f"val/f1_{d:g}px": m[f"{d:g}px"]["f1"] for d in ev["dist_px"]}
        log[f"val/false_alarm_{key}"] = m[key]["not_visible"]["false_alarm_rate"]
        log["epoch"] = st["epoch"] + (st["step"] / steps)
        print(
            f"epoch {st['epoch'] + 1}: iter {st['iter']} val F1@{key} {f1:.3f} "
            f"(best {max(f1, st['best_f1']):.3f}), {(time.perf_counter() - t0) / 3600:.2f} h",
            flush=True,
        )
        if f1 > st["best_f1"]:
            st["best_f1"], st["best_iter"] = f1, st["iter"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "iter": st["iter"],
                    "epoch": st["epoch"] + 1,
                    "val": m,
                },
                out / "best.pt",
            )
        if run is not None:
            run.log(log, step=st["iter"])
        return m

    stop_reason = None
    probe_start = None  # (time, iter) after warm-up, for the epoch-time estimate
    s_per_iter = val_s = None
    while not st["finished"] and stop_reason is None:
        loader = DataLoader(
            train_set,
            batch_size=tc["batch"],
            sampler=EpochSampler(len(train_set), tc["seed"], st["epoch"], st["step"], tc["batch"]),
            drop_last=len(train_set) >= tc["batch"],
            num_workers=workers,
            pin_memory=device == "cuda",
        )
        for x, target, _ in loader:
            model.train()
            lr = cosine_lr(tc["lr"], st["iter"], st["total_iters"])
            for g in opt.param_groups:
                g["lr"] = lr
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            st["iter"] += 1
            st["step"] += 1
            it = st["iter"]
            if it % 50 == 0 or it == 1:
                print(f"iter {it}/{st['total_iters'] or '?'} loss {loss.item():.5f}", flush=True)
            if run is not None:
                run.log({"loss": loss.item(), "lr": lr}, step=it)

            # time per epoch, measured once per process after a short warm-up
            warm = min(20, max(tc["probe_iters"] // 10, 1))
            if probe_start is None and st["step"] >= warm:
                probe_start = (time.perf_counter(), it)
            elif (
                s_per_iter is None
                and probe_start
                and it - probe_start[1] >= min(tc["probe_iters"], steps)
            ):
                s_per_iter = (time.perf_counter() - probe_start[0]) / (it - probe_start[1])
                n = min(len(val_set), 50 * tc["batch"])
                v0 = time.perf_counter()
                validate(Subset(val_set, range(n)))
                val_s = (time.perf_counter() - v0) * len(val_set) / n
                epoch_s = steps * s_per_iter + val_s
                print(
                    f"timing: {s_per_iter:.3f} s/iter, {steps * s_per_iter / 60:.1f} min "
                    f"training + {val_s / 60:.1f} min validation = {epoch_s / 60:.1f} min/epoch",
                    flush=True,
                )
                if st["total_iters"] is None:
                    st["epochs"] = pick_epochs(3600 * tc["target_hours"], epoch_s)
                    st["total_iters"] = st["epochs"] * steps
                    if tc.get("max_iters"):
                        st["total_iters"] = min(st["total_iters"], tc["max_iters"])
                    print(
                        f"auto: {st['epochs']} epochs ({st['total_iters']} iters) "
                        f"~ {st['epochs'] * epoch_s / 3600:.1f} h for target "
                        f"{tc['target_hours']} h",
                        flush=True,
                    )

            if st["total_iters"] and it >= st["total_iters"]:
                st["finished"] = True
                break
            if deadline and s_per_iter is not None:
                reserve = val_s + 20 * s_per_iter + 60  # final validation + saving
                if time.perf_counter() + reserve > deadline:
                    stop_reason = "time limit"
                    break
        else:  # a full epoch
            end_epoch_validation()
            st["epoch"] += 1
            st["step"] = 0
            save_last()
            continue
        # finished or stopped mid-epoch: validate what we have, keep the position
        end_epoch_validation()
        if st["finished"]:
            st["epoch"] += 1
            st["step"] = 0
        save_last()

    if run is not None:
        run.summary.update({f"best_val_f1_{key}": st["best_f1"], "stopped": stop_reason})
        run.finish()
    seconds = time.perf_counter() - t0
    if stop_reason:
        print(f"stopped cleanly ({stop_reason}) at iter {st['iter']}; resume from last.pt")
    return {
        "checkpoint": str(out / "best.pt"),
        "last": str(out / "last.pt"),
        "finished": st["finished"],
        "stopped": stop_reason,
        "iter": st["iter"],
        "total_iters": st["total_iters"],
        "epochs": st["epochs"],
        "best_iter": st["best_iter"],
        f"best_val_f1_{key}": st["best_f1"],
        "seconds": round(seconds, 1),
        "s_per_iter": round(s_per_iter, 4) if s_per_iter else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=config.CONFIG_DIR / "ball.yaml")
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Checkpoint directory.")
    parser.add_argument("--resume", type=Path, default=None, help="A previous run's last.pt.")
    parser.add_argument("--epochs", default=None, help="A number or auto.")
    parser.add_argument("--target-hours", type=float, default=None)
    parser.add_argument("--time-limit-hours", type=float, default=None)
    parser.add_argument("--probe-iters", type=int, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--base", type=int, default=None, help="Model width (64 = TrackNetV2).")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--loss", choices=sorted(LOSSES), default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--ranges-json", default=None, help='{"train": {...}, "val": {...}}')
    args = parser.parse_args()

    cfg = copy.deepcopy(load_cfg(args.config))
    tc = cfg["train"]
    for key, value in {
        "epochs": args.epochs,
        "target_hours": args.target_hours,
        "time_limit_hours": args.time_limit_hours,
        "probe_iters": args.probe_iters,
        "max_iters": args.max_iters,
        "device": args.device,
        "batch": args.batch,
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
    result = train(cfg, args.frames_dir, args.out, args.resume)
    print(json.dumps(result, indent=1))
    (Path(result["last"]).parent / "train_result.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
