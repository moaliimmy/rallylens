"""Runner: pulls frames from a source, passes each through the stages in order, and sends
the per-frame results to sinks.

Sinks:
- JsonFileSink: collects per-frame results and, at the end, builds our contract files
  (filling frames that weren't processed with each stage's null_result), optionally saving
  them to a directory.
- CallbackSink: calls a function for every frame (for live use, e.g. a WebSocket later).

The runner times the source (decode / waiting for a frame) and every stage per frame, and
reports ms/frame per stage.
"""

import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pipeline.schemas import StageFile, VideoMeta
from pipeline.stage import Stage


class Sink:
    def on_start(self, video: VideoMeta, stages: list[Stage]) -> None:  # noqa: B027
        pass

    def on_frame(self, frame_idx: int, timestamp: float, context: dict[str, Any]) -> None:  # noqa: B027
        pass

    def finalize(self, report: dict[str, Any]) -> None:  # noqa: B027
        pass


class JsonFileSink(Sink):
    """Builds the contract files of all stages that have one; saves them if out_dir is set."""

    def __init__(self, out_dir: str | Path | None = None, video: VideoMeta | None = None) -> None:
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.video = video  # header for the files; defaults to the source's
        self.files: dict[str, StageFile] = {}

    def on_start(self, video: VideoMeta, stages: list[Stage]) -> None:
        self.video = self.video or video
        self.all_stages = stages
        self.stages = [s for s in stages if s.file_name]
        self.results: dict[str, dict[int, Any]] = {s.name: {} for s in self.stages}

    def on_frame(self, frame_idx: int, timestamp: float, context: dict[str, Any]) -> None:
        for s in self.stages:
            self.results[s.name][frame_idx] = context[s.name]

    def finalize(self, report: dict[str, Any]) -> None:
        video = self.video
        frames = range(video.start_frame, video.start_frame + video.n_frames)
        for s in self.stages:
            got = self.results[s.name]
            per_frame = [got[f] if f in got else s.null_result(f) for f in frames]
            for r in self.all_stages:  # let stages correct results (e.g. identity relabels)
                if type(r).rewrite is not Stage.rewrite:
                    per_frame = [
                        r.rewrite(s.name, f, x) for f, x in zip(frames, per_frame, strict=True)
                    ]
            file = s.make_file(video, per_frame)
            if file is None:
                continue
            self.files[s.file_name] = file
            if self.out_dir is not None:
                file.save(self.out_dir / s.file_name)


class CallbackSink(Sink):
    def __init__(self, fn: Callable[[int, float, dict[str, Any]], None]) -> None:
        self.fn = fn

    def on_frame(self, frame_idx: int, timestamp: float, context: dict[str, Any]) -> None:
        self.fn(frame_idx, timestamp, context)


class Runner:
    def __init__(
        self,
        source: Iterable,
        stages: list[Stage],
        sinks: list[Sink] | None = None,
        configs: dict[str, dict[str, Any]] | None = None,
        batch: int = 1,
    ) -> None:
        """batch > 1 passes that many consecutive frames to each stage's process_batch at
        once (offline throughput, e.g. on a GPU); batch 1 calls process frame by frame."""
        if batch < 1:
            raise ValueError("batch must be >= 1")
        self.source = source
        self.stages = stages
        self.sinks = sinks or []
        self.configs = configs or {}
        self.batch = batch

    def _batches(self):
        items = []
        for item in self.source:
            items.append(item)
            if len(items) == self.batch:
                yield items
                items = []
        if items:
            yield items

    def run(self) -> dict[str, Any]:
        """Process the whole source; returns the run report (timings and stage stats)."""
        video = self.source.video
        for s in self.stages:
            s.init(self.configs.get(s.name, {}), video)
        for sink in self.sinks:
            sink.on_start(video, self.stages)

        stage_s = {s.name: 0.0 for s in self.stages}
        first_ms = {s.name: 0.0 for s in self.stages}
        source_s = 0.0
        n = 0
        first = 0  # frames in the first batch, which includes model warm-up
        t0 = time.perf_counter()
        t_first = t0  # after the first batch
        t_prev = t0
        for items in self._batches():
            source_s += time.perf_counter() - t_prev
            idxs = [i for i, _, _ in items]
            frames = [f for _, _, f in items]
            # Each frame's context: its time in seconds (from the source), then stage results.
            contexts: list[dict[str, Any]] = [{"timestamp": ts} for _, ts, _ in items]
            for s in self.stages:
                ts = time.perf_counter()
                if self.batch == 1:
                    contexts[0][s.name] = s.process(idxs[0], frames[0], contexts[0])
                else:
                    for c, r in zip(contexts, s.process_batch(idxs, frames, contexts), strict=True):
                        c[s.name] = r
                dt = time.perf_counter() - ts
                if n == 0:
                    first_ms[s.name] = dt * 1000 / len(items)
                else:
                    stage_s[s.name] += dt
            for (frame_idx, timestamp, _), context in zip(items, contexts, strict=True):
                for sink in self.sinks:
                    sink.on_frame(frame_idx, timestamp, context)
            if n == 0:
                first = len(items)
            n += len(items)
            t_prev = time.perf_counter()
            if n == first:
                t_first = t_prev
        end = time.perf_counter()

        later = max(n - first, 1)
        report: dict[str, Any] = {
            "frames": n,
            "batch": self.batch,
            "seconds": round(end - t0, 1),
            # Processed frames per second after the first batch (source + stages + sinks).
            "fps": round((n - first) / (end - t_first), 2) if n > first else 0.0,
            "dropped": getattr(self.source, "dropped", 0),
            "source_ms_per_frame": round(1000 * source_s / max(n, 1), 1),
            "stages": {
                s.name: {
                    "ms_per_frame": round(1000 * stage_s[s.name] / later, 1),
                    "first_frame_ms": round(first_ms[s.name], 1),
                    **s.finalize(),
                }
                for s in self.stages
            },
        }
        for sink in self.sinks:
            sink.finalize(report)
        return report
