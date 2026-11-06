"""Extract training frames for the ball model: resized JPEGs + a labels CSV per match.

Layout: <out>/<match>/frame_XXXXXX.jpg and <out>/<match>/labels.csv with columns
frame, visible, x, y. visible is 1 / 0, or empty for an unlabelled frame; x, y are the ball
centre in the resized frame (ground truth from pipeline.data.padeltracker, same rules as the
GT converter). Decoding streams one frame at a time. Resumable: decoding starts at the first
missing frame and existing JPEGs are never rewritten.
"""

import csv
import os
from pathlib import Path

import cv2

from pipeline.data.padeltracker import read_ball_labels
from pipeline.sources import VideoFileSource
from pipeline.video import read_video_meta


def frame_path(match_dir: Path, frame: int) -> Path:
    return match_dir / f"frame_{frame:06d}.jpg"


def write_labels(
    match: str,
    start: int,
    end: int,
    labels_dir: Path,
    src_size: tuple[int, int],
    size: tuple[int, int],
    path: Path,
) -> dict[str, int]:
    """labels.csv for frames start..end, ball centres scaled from src_size to size."""
    sx, sy = size[0] / src_size[0], size[1] / src_size[1]
    counts = {"visible": 0, "not_visible": 0, "unlabelled": 0}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "visible", "x", "y"])
        for b in read_ball_labels(match, start, end, labels_dir):
            if b.visible is None:
                counts["unlabelled"] += 1
                w.writerow([b.frame, "", "", ""])
            elif not b.visible:
                counts["not_visible"] += 1
                w.writerow([b.frame, 0, "", ""])
            else:
                counts["visible"] += 1
                x, y = b.centre
                w.writerow([b.frame, 1, f"{x * sx:.2f}", f"{y * sy:.2f}"])
    return counts


def extract(
    video: str | Path,
    match: str,
    start: int,
    end: int,
    out: str | Path,
    labels_dir: Path,
    size: tuple[int, int] = (512, 288),
    quality: int = 90,
) -> dict[str, int]:
    """Write frames start..end (inclusive) of a video and their labels. Returns counts."""
    match_dir = Path(out) / match
    match_dir.mkdir(parents=True, exist_ok=True)
    meta = read_video_meta(video, start, end)
    end = start + meta.n_frames - 1  # clipped to the video
    counts = write_labels(
        match, start, end, labels_dir, (meta.width, meta.height), size, match_dir / "labels.csv"
    )
    todo = {f for f in range(start, end + 1) if not frame_path(match_dir, f).exists()}
    counts["frames_skipped"] = end - start + 1 - len(todo)
    counts["frames_written"] = 0
    if todo:
        for f, _, img in VideoFileSource(video, min(todo), end):
            if f in todo:
                small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                final = frame_path(match_dir, f)
                tmp = final.with_suffix(".tmp.jpg")  # a killed run never leaves a half file
                cv2.imwrite(str(tmp), small, [cv2.IMWRITE_JPEG_QUALITY, quality])
                os.replace(tmp, final)
                counts["frames_written"] += 1
    return counts
