"""PyTorch dataset over extracted ball frames (pipeline/ball/frames.py).

A sample is 3 consecutive frames t-2, t-1, t (all inside one split range) and the target
heatmap for the last frame only, so the model is causal and can run live. Samples whose
target frame is unlabelled are skipped; a frame labelled "no ball" gives an all-zero
heatmap. Split ranges come from configs/splits.yaml; the test split is refused unless
allow_test=True (don't touch it until final evaluation).
"""

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from pipeline import config
from pipeline.ball.frames import frame_path

Label = tuple[bool | None, float | None, float | None]  # visible, x, y
Ranges = dict[str, list[list[int]]]  # match -> inclusive [start, end] ranges


def read_labels(path: Path) -> dict[int, Label]:
    out: dict[int, Label] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vis = None if row["visible"] == "" else row["visible"] == "1"
            x = float(row["x"]) if row["x"] else None
            y = float(row["y"]) if row["y"] else None
            out[int(row["frame"])] = (vis, x, y)
    return out


def split_ranges(splits: list[str] | tuple[str, ...], scheme: str = "time_block") -> Ranges:
    """{match: [[start, end], ...]} for the given splits of configs/splits.yaml.

    scheme: "time_block" (every match, its own blocks) or "cross_match/<name>".
    """
    cfg = config.load_config("splits")
    out: Ranges = {}
    if scheme == "time_block":
        for match, blocks in cfg["time_block"].items():
            for s in splits:
                if s in blocks:
                    out.setdefault(match, []).append(list(blocks[s]))
    elif scheme.startswith("cross_match/"):
        blocks = cfg["cross_match"][scheme.split("/", 1)[1]]
        for s in splits:
            for match, r in blocks.get(s, {}).items():
                out.setdefault(match, []).append(list(r))
    else:
        raise ValueError(f"unknown split scheme {scheme!r}")
    return out


def gaussian_heatmap(w: int, h: int, x: float, y: float, sigma: float) -> np.ndarray:
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)[:, None]
    return np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma**2)).astype(np.float32)


class BallDataset(Dataset):
    def __init__(
        self,
        frames_dir: str | Path,
        splits: list[str] | tuple[str, ...] = ("train", "train_extra"),
        scheme: str = "time_block",
        ranges: Ranges | None = None,
        sigma: float = 2.5,
        in_frames: int = 3,
        augment: bool = False,
        allow_test: bool = False,
    ) -> None:
        if ranges is None:
            if "test" in splits and not allow_test:
                raise ValueError("the test split is for final evaluation only (allow_test=True)")
            ranges = split_ranges(splits, scheme)
        self.dir = Path(frames_dir)
        self.sigma, self.n, self.augment = sigma, in_frames, augment
        self.labels: dict[str, dict[int, Label]] = {}
        self.samples: list[tuple[str, int]] = []
        for match, rs in sorted(ranges.items()):
            mdir = self.dir / match
            if not (mdir / "labels.csv").exists():
                continue  # match not extracted
            labels = self.labels[match] = read_labels(mdir / "labels.csv")
            on_disk = {int(p.stem.split("_")[1]) for p in mdir.glob("frame_*.jpg")}
            for start, end in rs:
                for t in range(start + self.n - 1, end + 1):
                    window = range(t - self.n + 1, t + 1)
                    if labels.get(t, (None,))[0] is None or not all(f in on_disk for f in window):
                        continue
                    self.samples.append((match, t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        match, t = self.samples[i]
        imgs = [
            cv2.imread(str(frame_path(self.dir / match, f)))[:, :, ::-1]  # BGR -> RGB
            for f in range(t - self.n + 1, t + 1)
        ]
        x = np.concatenate(imgs, axis=2).astype(np.float32) / 255.0  # H, W, 3n
        h, w = x.shape[:2]
        visible, bx, by = self.labels[match][t]
        if self.augment:  # torch's RNG: DataLoader seeds it differently in every worker
            r = torch.rand(3).tolist()
            if r[0] < 0.5:
                x = x[:, ::-1]
                if visible:
                    bx = w - 1 - bx
            contrast = 0.8 + 0.4 * r[1]
            brightness = -0.1 + 0.2 * r[2]
            x = np.clip((x - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
        if visible:
            heat = gaussian_heatmap(w, h, bx, by, self.sigma)
        else:
            heat = np.zeros((h, w), np.float32)
        meta = {
            "match": match,
            "frame": t,
            "visible": bool(visible),
            "x": float(bx) if visible else -1.0,
            "y": float(by) if visible else -1.0,
        }
        return (
            torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            torch.from_numpy(heat)[None],
            meta,
        )
