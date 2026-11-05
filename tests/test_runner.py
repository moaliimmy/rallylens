import json

import numpy as np

from pipeline.runner import CallbackSink, JsonFileSink, Runner
from pipeline.schemas import PlayerBox, PlayersFile, PlayersFrame, VideoMeta
from pipeline.stage import ReplayStage, Stage

VIDEO = VideoMeta(path="x.mp4", fps=30, width=64, height=48, start_frame=10, n_frames=5)


class FakeSource:
    """Frames 10, 12, 14 of a 5-frame range (like --stride 2)."""

    video = VIDEO
    dropped = 0

    def __iter__(self):
        for i in (10, 12, 14):
            yield i, i / 30, np.full((48, 64, 3), i, dtype=np.uint8)


class Boxes(Stage):
    """One fixed box per frame; records init and finalize."""

    name = "players"
    file_name = "players.json"

    def init(self, config, video):
        self.config, self.video, self.seen = config, video, []

    def process(self, frame_idx, frame, context):
        self.seen.append(int(frame[0, 0, 0]))
        box = PlayerBox(player_id=1, bbox=(1, 2, 3, 4), conf=0.9, side="near")
        return PlayersFrame(frame=frame_idx, players=[box])

    def finalize(self):
        return {"frames_seen": len(self.seen)}

    def null_result(self, frame_idx):
        return PlayersFrame(frame=frame_idx, players=None)

    def make_file(self, video, results):
        return PlayersFile(video=video, frames=results)


class CountBoxes(Stage):
    """Reads the previous stage's result from the context."""

    name = "count"

    def process(self, frame_idx, frame, context):
        return len(context["players"].players)


def test_runner_order_context_sinks_and_report(tmp_path) -> None:
    calls = []
    boxes = Boxes()
    sink = JsonFileSink(tmp_path)
    report = Runner(
        FakeSource(),
        [boxes, CountBoxes()],
        [sink, CallbackSink(lambda i, t, ctx: calls.append((i, ctx["count"])))],
        configs={"players": {"x": 1}},
    ).run()

    assert boxes.config == {"x": 1} and boxes.video == VIDEO
    assert boxes.seen == [10, 12, 14]  # the source's frames, in order
    assert calls == [(10, 1), (12, 1), (14, 1)]

    data = json.loads((tmp_path / "players.json").read_text(encoding="utf-8"))
    assert [f["frame"] for f in data["frames"]] == [10, 11, 12, 13, 14]
    assert [f["players"] is None for f in data["frames"]] == [False, True, False, True, False]
    assert set(sink.files) == {"players.json"}  # CountBoxes has no file

    assert report["frames"] == 3 and report["dropped"] == 0
    assert report["stages"]["players"]["frames_seen"] == 3
    for name in ("players", "count"):
        assert {"ms_per_frame", "first_frame_ms"} <= set(report["stages"][name])


def test_replay_stage_returns_file_entries() -> None:
    file = PlayersFile(
        video=VIDEO, frames=[PlayersFrame(frame=f, players=[]) for f in range(10, 15)]
    )
    stage = ReplayStage("players", file)
    assert stage.process(12, None, {}).frame == 12
    assert stage.process(99, None, {}) is None


class Batching(Stage):
    """Records how the runner calls it; batches fall back to process() by default."""

    name = "b"

    def init(self, config, video):
        self.calls = []

    def process(self, frame_idx, frame, context):
        self.calls.append(("process", frame_idx))
        return frame_idx


def test_runner_batches_frames() -> None:
    stage = Batching()
    seen = []
    report = Runner(
        FakeSource(), [stage], [CallbackSink(lambda i, t, c: seen.append((i, c["b"], t)))], batch=2
    ).run()
    # Frames 10, 12, 14 in batches [10, 12] and [14]; default process_batch calls process.
    assert stage.calls == [("process", 10), ("process", 12), ("process", 14)]
    assert seen == [(10, 10, 10 / 30), (12, 12, 12 / 30), (14, 14, 14 / 30)]
    assert report["frames"] == 3 and report["batch"] == 2
