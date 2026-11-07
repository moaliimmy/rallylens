"""Ball detectors for BallStage. Each returns candidates [(x, y, conf), ...] in full-frame
pixels for one frame, or None when it has no answer (a GT frame that isn't labelled).

- GTDetector: replays a ball.json (e.g. converted PadelTracker100 ground truth).
- YoloDetector: the fine-tuned yolo11n ball model; the frame is resized to `size` with
  INTER_AREA exactly as for training (scripts/make_yolo_ball_dataset.py), every box above
  conf is a candidate.
- TrackNetDetector: our heatmap model on the last 3 frames (resized to the extracted frame
  size, RGB, as in pipeline/ball/data.py); nothing until 3 frames are buffered, and the
  buffer restarts at a scene cut. fp16 on CUDA only.
"""

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.schemas import BallFile

Candidate = tuple[float, float, float]


class GTDetector:
    def __init__(self, ball: BallFile) -> None:
        self.by_frame = {f.frame: f for f in ball.frames}

    def __call__(self, frame_idx: int, img: np.ndarray | None, cut: bool = False):
        f = self.by_frame.get(frame_idx)
        if f is None or f.visible is None:
            return None
        if not f.visible:
            return []
        return [(f.x, f.y, f.conf if f.conf is not None else 1.0)]


def ultralytics_boxes(weights: str | Path, imgsz: int, device: Any, min_conf: float):
    """A function img -> [(x, y, conf), ...] (box centres, in img pixels)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def boxes(img: np.ndarray) -> list[Candidate]:
        r = model.predict(img, imgsz=imgsz, conf=min_conf, device=device, verbose=False)[0]
        if not len(r.boxes):
            return []
        return [
            ((x1 + x2) / 2, (y1 + y2) / 2, float(c))
            for (x1, y1, x2, y2), c in zip(
                r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), strict=True
            )
        ]

    return boxes


class YoloDetector:
    def __init__(
        self,
        weights: str | Path,
        imgsz: int = 1280,
        conf: float = 0.25,
        device: Any = "cpu",
        size: tuple[int, int] = (1280, 720),
        boxes=None,
    ) -> None:
        """boxes: optional img -> candidates function (tests); default loads Ultralytics."""
        self.size = tuple(size)
        self.boxes = boxes or ultralytics_boxes(weights, imgsz, device, conf)

    def __call__(self, frame_idx: int, img: np.ndarray, cut: bool = False) -> list[Candidate]:
        h, w = img.shape[:2]
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        sx, sy = w / self.size[0], h / self.size[1]
        return [(x * sx, y * sy, c) for x, y, c in self.boxes(small)]


class TrackNetDetector:
    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        fp16: bool = False,
        threshold: float | None = None,
    ) -> None:
        import torch

        from pipeline.ball.evaluate import load_checkpoint

        self.torch = torch
        self.model, ckpt = load_checkpoint(checkpoint, device)
        self.model.eval()
        cfg = ckpt["cfg"]
        self.size = tuple(cfg["size"])  # (w, h) of the training frames
        self.n = cfg["model"]["in_frames"]
        self.threshold = threshold if threshold is not None else cfg["eval"]["threshold"]
        self.device = device
        self.half = fp16 and device.startswith("cuda")
        if self.half:
            self.model.half()
        self.buffer: deque[np.ndarray] = deque(maxlen=self.n)

    def __call__(self, frame_idx: int, img: np.ndarray, cut: bool = False) -> list[Candidate]:
        from pipeline.ball.tracknet import decode_heatmap

        torch = self.torch
        if cut:
            self.buffer.clear()
        h, w = img.shape[:2]
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)[:, :, ::-1]  # RGB
        self.buffer.append(small.astype(np.float32) / 255.0)
        if len(self.buffer) < self.n:
            return []
        x = np.concatenate(list(self.buffer), axis=2).transpose(2, 0, 1)
        t = torch.from_numpy(np.ascontiguousarray(x))[None].to(self.device)
        if self.half:
            t = t.half()
        with torch.no_grad():
            heat = torch.sigmoid(self.model(t)).float().cpu().numpy()[0, 0]
        d = decode_heatmap(heat, self.threshold)
        if d is None:
            return []
        bx, by, conf = d
        return [(bx * w / self.size[0], by * h / self.size[1], float(conf))]
