"""Build the committed test fixture in tests/data from the PadelTracker100 dataset.

- sample_5s.mp4: frames 0..N-1 of 2022_BCN_FinalF_1_sample.mp4, re-encoded with ffmpeg
  (1080p kept, about 3 MB).
- labels/2022_BCN_FinalF_1_{ball,pose}.json and _shots.csv: the same files trimmed to
  frames 0..N-1, in the original format, so the GT converter can be tested without the
  full dataset.

Usage: python scripts/make_test_data.py [--frames 150] [--dataset-root PATH]
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import ijson

from pipeline import config
from pipeline.config import REPO_ROOT

MATCH = "2022_BCN_FinalF_1"


def frame_number(file_name: str) -> int:
    return int(re.search(r"(\d+)", file_name).group(1))


def make_clip(source: Path, out: Path, n_frames: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH (winget install Gyan.FFmpeg)")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), "-frames:v", str(n_frames)]
    cmd += ["-an", "-c:v", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p"]
    subprocess.run([*cmd, str(out)], check=True)
    cap = cv2.VideoCapture(str(out))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    mb = out.stat().st_size / 1e6
    print(f"{out}: {frames} frames, {size[0]}x{size[1]}, {mb:.2f} MB")
    if frames != n_frames:
        raise SystemExit(f"expected {n_frames} frames, got {frames}")


def trim_coco(source: Path, out: Path, n_frames: int) -> None:
    """Copy a COCO file keeping only images (and their annotations) for frames < n_frames."""
    head = {}
    for key in ("licenses", "info", "categories"):
        with source.open("rb") as f:
            head[key] = next(ijson.items(f, key, use_float=True))
    with source.open("rb") as f:
        images = [
            img
            for img in ijson.items(f, "images.item", use_float=True)
            if frame_number(img["file_name"]) < n_frames
        ]
    keep = {img["id"] for img in images}
    last_id = max(keep)
    annotations = []
    with source.open("rb") as f:
        for ann in ijson.items(f, "annotations.item", use_float=True):
            if ann["image_id"] > last_id:  # annotations are sorted by image_id
                break
            if ann["image_id"] in keep:
                annotations.append(ann)
    out.write_text(
        json.dumps({**head, "images": images, "annotations": annotations}), encoding="utf-8"
    )
    kb = out.stat().st_size / 1e3
    print(f"{out}: {len(images)} images, {len(annotations)} annotations, {kb:.0f} kB")


def trim_csv(source: Path, out: Path, n_frames: int) -> None:
    with source.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    kept = [rows[0]] + [r for r in rows[1:] if frame_number(r[0]) < n_frames]
    with out.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter=";", lineterminator="\n").writerows(kept)
    print(f"{out}: {len(kept) - 1} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--dataset-root", type=Path, default=None)
    args = parser.parse_args()
    root = args.dataset_root or config.dataset_root()
    out = REPO_ROOT / "tests" / "data"
    (out / "labels").mkdir(parents=True, exist_ok=True)

    make_clip(root / f"{MATCH}_sample.mp4", out / "sample_5s.mp4", args.frames)
    for kind in ("ball", "pose"):
        name = f"{MATCH}_{kind}.json"
        trim_coco(root / "labels" / name, out / "labels" / name, args.frames)
    name = f"{MATCH}_shots.csv"
    trim_csv(root / "labels" / name, out / "labels" / name, args.frames)


if __name__ == "__main__":
    main()
