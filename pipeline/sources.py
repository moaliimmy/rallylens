"""Frame sources: iterate (frame_idx, timestamp_s, frame) from a video file or a live stream.

- VideoFileSource: frames start..end of a file, every stride-th one. Decodes exactly as the
  stages used to (seek to start, read() processed frames, grab() skipped ones), so the same
  pixels come out.
- LiveSource: an RTSP/HTTP URL, a webcam index or a local file played as a stream. A reader
  thread keeps only the newest frame, so processing never falls behind real time; frames it
  overwrites are dropped but still counted in frame_idx.
"""

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from pipeline.schemas import VideoMeta
from pipeline.video import read_video_meta

Frame = tuple[int, float, np.ndarray]  # (frame_idx, timestamp in seconds, BGR image)


class VideoFileSource:
    def __init__(
        self,
        path: str | Path,
        start: int = 0,
        end: int | None = None,
        stride: int = 1,
        only: set[int] | None = None,
    ) -> None:
        """only: if given, yield just these frames (others are skipped like stride skips)."""
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self.path = Path(path)
        self.stride = stride
        self.only = only
        self.video: VideoMeta = read_video_meta(path, start, end)
        self.dropped = 0  # never drops; same attribute as LiveSource

    def __iter__(self) -> Iterator[Frame]:
        meta = self.video
        cap = cv2.VideoCapture(str(self.path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta.start_frame)
        try:
            for frame in range(meta.start_frame, meta.start_frame + meta.n_frames):
                skip = (frame - meta.start_frame) % self.stride or (
                    self.only is not None and frame not in self.only
                )
                if skip:
                    cap.grab()  # skip without decoding
                    continue
                ok, img = cap.read()
                if not ok:
                    raise ValueError(f"video ended at frame {frame}")
                yield frame, frame / meta.fps, img
        finally:
            cap.release()


def _open_target(url: str) -> str | int:
    """Webcam index ("0") as int, anything else (URL or path) as is."""
    return int(url) if url.isdigit() else url


class LiveSource:
    """Latest-frame reader for a live stream.

    pace: read at the stream's fps instead of as fast as possible. Defaults to True for a
    local file (so a video file behaves like a live stream) and False for URLs/webcams,
    which deliver frames in real time anyway.
    """

    def __init__(
        self,
        url: str,
        pace: bool | None = None,
        max_seconds: float | None = None,
        max_frames: int | None = None,
        default_fps: float = 30.0,
    ) -> None:
        self.url = url
        self.cap = cv2.VideoCapture(_open_target(url))
        if not self.cap.isOpened():
            raise ConnectionError(f"cannot open stream {url}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else default_fps
        self.pace = Path(url).is_file() if pace is None else pace
        self.max_seconds = max_seconds
        self.max_frames = max_frames
        self.video = VideoMeta(
            path=url,
            fps=self.fps,
            width=int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            n_frames=0,  # unknown for a stream; frames counted as they arrive
        )
        self.dropped = 0
        self.read = 0  # frames read from the stream
        self._latest: Frame | None = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._stop = threading.Event()
        self._ended = threading.Event()

    def _reader(self) -> None:
        t0 = time.perf_counter()
        idx = 0
        while not self._stop.is_set():
            if self.pace:
                wait = t0 + idx / self.fps - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            ok, img = self.cap.read()
            if not ok:
                break
            with self._lock:
                if self._latest is not None:
                    self.dropped += 1  # the consumer never took the previous frame
                self._latest = (idx, time.perf_counter() - t0, img)
                self.read = idx + 1
            self._new.set()
            idx += 1
        self._ended.set()
        self._new.set()

    def __iter__(self) -> Iterator[Frame]:
        reader = threading.Thread(target=self._reader, daemon=True)
        reader.start()
        start = time.perf_counter()
        yielded = 0
        try:
            while True:
                if self.max_seconds is not None and time.perf_counter() - start > self.max_seconds:
                    break
                if self.max_frames is not None and yielded >= self.max_frames:
                    break
                self._new.wait()
                with self._lock:
                    item, self._latest = self._latest, None
                    self._new.clear()
                if item is None:
                    if self._ended.is_set():
                        break
                    continue
                yielded += 1
                yield item
        finally:
            self._stop.set()
            reader.join(timeout=2)
            self.cap.release()
