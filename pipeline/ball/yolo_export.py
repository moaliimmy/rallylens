"""Export a YOLO-format ball dataset (the simple baseline before TrackNet).

<out>/images/{train,val}/<match>_XXXXXX.jpg and <out>/labels/{train,val}/<match>_XXXXXX.txt
with one line "0 cx cy w h" (normalised) for the ground-truth ball (converter rules), or an
empty file for a labelled frame with no ball (a negative). Frames are resized to `size`
(1280x720 keeps full detail at imgsz 1280). Only labelled frames, every `every`-th one;
negatives are kept with probability neg_ratio. <out>/dataset.yaml points Ultralytics at it.
The test split is never exported.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml

from pipeline.data.padeltracker import BallLabel, read_ball_labels
from pipeline.sources import VideoFileSource
from pipeline.video import read_video_meta

Ranges = dict[str, list[list[int]]]  # set name (train / val) -> [[start, end], ...]


def yolo_line(b: BallLabel, src: tuple[int, int], min_box_px: float, size: tuple[int, int]):
    """'0 cx cy w h' normalised; the box is at least min_box_px (in the output frame)."""
    x, y, w, h = b.bbox
    sx, sy = size[0] / src[0], size[1] / src[1]
    bw, bh = max(w * sx, min_box_px), max(h * sy, min_box_px)
    cx, cy = (x + w / 2) * sx, (y + h / 2) * sy
    return f"0 {cx / size[0]:.6f} {cy / size[1]:.6f} {bw / size[0]:.6f} {bh / size[1]:.6f}"


def export(
    video: str | Path,
    match: str,
    labels_dir: Path,
    out: str | Path,
    sets: Ranges,
    every: int = 2,
    size: tuple[int, int] = (1280, 720),
    min_box_px: float = 8.0,
    neg_ratio: float = 0.3,
    seed: int = 0,
) -> dict[str, int]:
    if "test" in sets:
        raise ValueError("the test split is never exported")
    out = Path(out)
    rng = np.random.default_rng(seed)
    meta = read_video_meta(video)
    src = (meta.width, meta.height)
    plan: dict[int, tuple[str, str | None]] = {}  # frame -> (set, label line or None)
    counts = {"positives": 0, "negatives": 0}
    for name, ranges in sets.items():
        for start, end in ranges:
            end = min(end, meta.n_frames - 1)
            for b in read_ball_labels(match, start, end, labels_dir):
                if b.visible is None or (b.frame - start) % every:
                    continue
                if b.visible:
                    plan[b.frame] = (name, yolo_line(b, src, min_box_px, size))
                    counts["positives"] += 1
                elif rng.random() < neg_ratio:
                    plan[b.frame] = (name, None)
                    counts["negatives"] += 1
    for name in sets:
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
    if plan:
        source = VideoFileSource(video, min(plan), max(plan), only=set(plan))
        for f, _, img in source:
            name, line = plan[f]
            stem = f"{match}_{f:06d}"
            small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / "images" / name / f"{stem}.jpg"), small)
            (out / "labels" / name / f"{stem}.txt").write_text(
                line + "\n" if line else "", encoding="utf-8"
            )
    dataset = {"path": str(out.resolve()), "names": {0: "ball"}}
    dataset.update({name: f"images/{name}" for name in sets})
    (out / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    return counts
