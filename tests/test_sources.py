import time
from pathlib import Path

import numpy as np
import pytest

from pipeline.sources import LiveSource, VideoFileSource, _open_target
from pipeline.video import read_frame

CLIP = Path(__file__).parent / "data" / "sample_5s.mp4"  # 150 frames, 30 fps


def test_file_source_range_and_stride() -> None:
    source = VideoFileSource(CLIP, start=10, end=19, stride=3)
    items = list(source)
    assert [i for i, _, _ in items] == [10, 13, 16, 19]
    assert [t for _, t, _ in items] == pytest.approx([10 / 30, 13 / 30, 16 / 30, 19 / 30])
    assert (source.video.start_frame, source.video.n_frames) == (10, 10)


def test_file_source_frames_match_direct_reads() -> None:
    (idx, _, frame), *_ = VideoFileSource(CLIP, start=0, end=0)
    assert idx == 0 and np.array_equal(frame, read_frame(CLIP, 0))


def test_file_source_only_filter() -> None:
    assert [i for i, _, _ in VideoFileSource(CLIP, 0, 20, only={2, 5, 17})] == [2, 5, 17]


def test_open_target_webcam_index_or_url() -> None:
    assert _open_target("0") == 0
    assert _open_target("rtsp://cam/stream") == "rtsp://cam/stream"


def test_live_source_yields_increasing_frames() -> None:
    source = LiveSource(str(CLIP), pace=False, max_frames=5)
    indices = [i for i, _, _ in source]
    assert len(indices) == 5 and indices == sorted(set(indices))
    assert source.video.n_frames == 0 and source.fps == pytest.approx(30)


def test_live_source_drops_frames_for_a_slow_consumer() -> None:
    source = LiveSource(str(CLIP), pace=True, max_frames=4)  # file paced at 30 fps
    indices = []
    for i, _, _ in source:
        indices.append(i)
        time.sleep(0.2)  # ~6 frames arrive while we "process" one
    assert source.dropped > 0
    assert indices[-1] - indices[0] > len(indices)  # frames were skipped, not queued


def test_live_source_bad_url() -> None:
    with pytest.raises(ConnectionError):
        LiveSource("does_not_exist.mp4")
