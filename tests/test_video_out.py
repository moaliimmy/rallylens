"""H.264 video output (pipeline/video_out.py). Needs ffmpeg/ffprobe on PATH."""

import shutil
import subprocess

import numpy as np
import pytest

from pipeline.video_out import VideoWriter

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg not installed"
)


def probe(path) -> str:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_read_frames",
           "-of", "csv=p=0", str(path)]  # fmt: skip
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def test_h264_browser_playable_with_odd_size(tmp_path) -> None:
    out = tmp_path / "v.mp4"
    with VideoWriter(out, 30, (65, 37)) as w:
        assert w.codec == "h264"
        for i in range(10):
            w.write(np.full((37, 65, 3), 20 * i, np.uint8))
    assert probe(out) == "h264,66,38,yuv420p,10"  # padded to even size for yuv420p


def test_wrong_frame_size_rejected(tmp_path) -> None:
    w = VideoWriter(tmp_path / "v.mp4", 30, (64, 36))
    with pytest.raises(ValueError):
        w.write(np.zeros((40, 64, 3), np.uint8))
    w.write(np.zeros((36, 64, 3), np.uint8))
    w.release()
