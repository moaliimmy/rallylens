"""The Stage interface: one pipeline stage processing one frame at a time.

A stage is created, then:
- init(config, video): load models and set up state for this video (or stream).
- process(frame_idx, frame, context): handle one frame. context["timestamp"] is the frame's
  time in seconds (from the source); the rest of context holds this frame's results of the
  stages that ran before it, keyed by stage name (e.g. context["players"]). Stages measure
  time in seconds from these timestamps, never in frame counts, so they work at any frame
  rate, stride or live processing rate.
  Returns this stage's per-frame result.
- finalize(): end of the run; returns whole-run stats (and anything else the stage produced).

Each stage keeps its own state between frames (tracker state, history buffers). Stages that
produce a contract file also say how to fill frames that weren't processed (null_result)
and how to assemble the file from the per-frame results (make_file).
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from pipeline.schemas import StageFile, VideoMeta


class Stage(ABC):
    name: str = ""  # key of this stage's result in the per-frame context
    file_name: str | None = None  # contract file this stage produces, if any

    def init(self, config: dict[str, Any], video: VideoMeta) -> None:  # noqa: B027
        """Set up for a run; the default does nothing."""

    @abstractmethod
    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> Any:
        """Handle one frame and return this stage's result for it."""

    def process_batch(
        self, frame_idxs: list[int], frames: list[np.ndarray], contexts: list[dict[str, Any]]
    ) -> list[Any]:
        """Several consecutive frames at once (offline throughput, e.g. on a GPU). The
        default processes them one by one; stages with models override it to batch."""
        return [self.process(i, f, c) for i, f, c in zip(frame_idxs, frames, contexts, strict=True)]

    def finalize(self) -> dict[str, Any]:
        """Whole-run stats; the default has none."""
        return {}

    def rewrite(self, name: str, frame_idx: int, result: Any) -> Any:
        """Called at the end of an offline run on every stage's per-frame results (name =
        that stage) before the contract files are built, so a stage that only knows the
        answer at the end (e.g. identity) can correct earlier results. Default: unchanged."""
        return result

    def null_result(self, frame_idx: int) -> Any:
        """Result for a frame that wasn't processed (skipped by stride, or dropped live)."""
        return None

    def make_file(self, video: VideoMeta, results: list[Any]) -> StageFile | None:
        """The contract file from per-frame results (one per frame of `video`, in order)."""
        return None


class ReplayStage(Stage):
    """Puts an existing per-frame file's entries into the context under `name`, e.g. a
    ground-truth ball.json as "ball", or a saved players.json as "players"."""

    def __init__(self, name: str, file: StageFile) -> None:
        self.name = name
        self.by_frame = {f.frame: f for f in file.frames}

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> Any:
        return self.by_frame.get(frame_idx)
