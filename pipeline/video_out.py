"""Browser-playable video output: H.264 (yuv420p, faststart) through the ffmpeg binary.

Frames (BGR, as from OpenCV) are piped to `ffmpeg -c:v libx264`, so no extra Python package
is needed; ffmpeg must be on PATH (it is on Kaggle/Colab; the Docker image needs it
installed). Without ffmpeg the writer falls back to OpenCV's mp4v, which browsers don't
play, and logs a warning. Width and height are padded to even numbers (yuv420p needs it).
"""

import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], crf: int = 23):
        """size: (width, height) of the frames that will be written."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (int(size[0]), int(size[1]))
        w, h = self.size
        self.out_size = (w + w % 2, h + h % 2)
        ffmpeg = ffmpeg_path()
        self.proc = self.cv = None
        if ffmpeg:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
                "-i", "-",
                "-vf", f"pad={self.out_size[0]}:{self.out_size[1]}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-crf", str(crf), "-movflags", "+faststart",
                str(self.path),
            ]  # fmt: skip
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            self.codec = "h264"
        else:
            log.warning("ffmpeg not found: writing %s as mp4v (not browser-playable)", self.path)
            self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.codec = "mp4v"

    def write(self, img: np.ndarray) -> None:
        if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
            raise ValueError(f"frame size {img.shape[1]}x{img.shape[0]} != {self.size}")
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        else:
            self.cv.write(img)

    def release(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode(errors="replace")
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}: {err.strip()}")
            self.proc = None
        elif self.cv is not None:
            self.cv.release()
            self.cv = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
