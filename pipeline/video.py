"""Video helpers shared by the stages."""

from pathlib import Path

import cv2

from pipeline.schemas import VideoMeta


def read_video_meta(path: str | Path, start: int = 0, end: int | None = None) -> VideoMeta:
    """Header for frames start..end (inclusive) of a video; end defaults to the last frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = total - 1 if end is None else end
    meta = VideoMeta(
        path=Path(path).as_posix(),
        fps=cap.get(cv2.CAP_PROP_FPS),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        start_frame=start,
        n_frames=end - start + 1,
    )
    cap.release()
    if not 0 <= start <= end < total:
        raise ValueError(f"frame range {start}..{end} is outside the video's {total} frames")
    return meta


def read_frame(path: str | Path, index: int):
    """One frame as a BGR image."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame {index} of {path}")
    return img
