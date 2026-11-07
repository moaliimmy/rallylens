"""Ball stage: Kalman tracker, events, detectors, BallStage and the v1.2 contract.
Synthetic trajectories and the sample clip; CPU-only, no ball weights needed."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pipeline.ball.detectors import GTDetector, TrackNetDetector, YoloDetector
from pipeline.ball.events import EventConfig, detect_events, match_events
from pipeline.ball.kalman import KalmanConfig, raw_points, track
from pipeline.ball.stage import BallStage
from pipeline.ball.tracknet import TrackNet
from pipeline.data.padeltracker import convert
from pipeline.run import parse_args
from pipeline.runner import JsonFileSink, Runner
from pipeline.schemas import BallEvent, BallFile, BallFrame, VideoMeta
from pipeline.sources import VideoFileSource

DATA = Path(__file__).parent / "data"
SAMPLE = DATA / "sample_5s.mp4"
CORNERS = Path(__file__).parents[1] / "configs/court/2022_BCN_FinalF_1_sample.yaml"
FPS = 30.0


def line(n: int, start=(100.0, 500.0), v=(600.0, -150.0), fps: float = FPS):
    """(frames, times, true positions) of a ball moving at constant velocity (px/s)."""
    frames = list(range(n))
    times = [f / fps for f in frames]
    pos = [(start[0] + v[0] * t, start[1] + v[1] * t) for t in times]
    return frames, times, pos


def cands_of(pos, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [[(x + rng.normal(0, noise), y + rng.normal(0, noise), 0.9)] for x, y in pos]


# --- Kalman ----------------------------------------------------------------------------


def test_smoothing_reduces_noise() -> None:
    frames, times, pos = line(60)
    cands = cands_of(pos, noise=3.0)
    out = track(frames, times, cands)
    raw_err = np.mean([math.dist(c[0][:2], p) for c, p in zip(cands, pos, strict=True)])
    kal_err = np.mean([math.dist((o.x, o.y), p) for o, p in zip(out, pos, strict=True)])
    assert all(o.detected for o in out)
    assert kal_err < raw_err  # tuned to trust detections (balls turn hard): mild smoothing


def test_short_gap_filled_long_gap_not() -> None:
    frames, times, pos = line(60)
    cands = cands_of(pos)
    for f in range(20, 25):  # 5 frames = 0.17 s
        cands[f] = []
    for f in range(35, 50):  # 15 frames = 0.5 s > max_gap_s
        cands[f] = []
    out = track(frames, times, cands)
    for f in range(20, 25):
        assert out[f].filled and not out[f].detected
        assert math.dist((out[f].x, out[f].y), pos[f]) < 2.0
    assert all(out[f].x is None for f in range(35, 50))
    assert out[50].detected  # a new track


def test_outlier_rejected_and_extra_candidate_ignored() -> None:
    frames, times, pos = line(40)
    cands = cands_of(pos)
    cands[20] = [(pos[20][0] + 300, pos[20][1], 0.99)]  # a false detection far away
    cands[25] = [(900.0, 100.0, 0.95), (*pos[25], 0.4)]  # a stronger wrong box + the ball
    out = track(frames, times, cands)
    assert out[20].filled and math.dist((out[20].x, out[20].y), pos[20]) < 3.0
    assert out[25].detected and math.dist((out[25].x, out[25].y), pos[25]) < 3.0


@pytest.mark.parametrize("speed", [900.0, 3000.0])
def test_sharp_turn_loses_no_points(speed) -> None:
    """A hit: the ball reverses. Within the gate (900 px/s) or through a re-init of the
    track (3000 px/s: both sides gated out), every detection is kept."""
    _, _, pos_a = line(20, start=(100, 500), v=(speed, 0))
    _, _, pos_b = line(20, start=pos_a[-1], v=(-speed, -speed / 3))
    pos = pos_a + pos_b[1:]
    frames = list(range(len(pos)))
    out = track(frames, [f / FPS for f in frames], cands_of(pos))
    assert sum(not o.detected for o in out) <= 1  # at most the turning frame
    assert max(math.dist((o.x, o.y), p) for o, p in zip(out, pos, strict=True) if o.detected) < 10


def test_time_based_same_positions_at_stride_2() -> None:
    frames, times, pos = line(40)
    cands = cands_of(pos)
    for f in (20, 21, 22, 23):  # a 0.13 s gap: filled at both frame rates
        cands[f] = []
    full = {o.frame: o for o in track(frames, times, cands)}
    half = track(frames[::2], times[::2], cands[::2])
    assert [o.frame for o in half if o.filled] == [20, 22]
    assert all(math.dist((o.x, o.y), pos[o.frame]) < 0.5 for o in half)
    assert all(math.dist((o.x, o.y), (full[o.frame].x, full[o.frame].y)) < 0.5 for o in half)


def test_cut_ends_track_and_lone_detection_has_no_tail() -> None:
    frames, times, pos = line(30)
    cands = cands_of(pos)
    for f in range(11, 30):
        cands[f] = []
    cands[20] = [(50.0, 50.0, 0.9)]  # one false detection, alone
    out = track(frames, times, cands, cuts={5})
    assert out[4].track != out[5].track
    assert out[20].detected and all(out[f].x is None for f in range(21, 30))
    assert all(out[f].x is None for f in range(11, 20))  # unclosed gap: not filled


def test_unlabelled_frames_and_raw_points() -> None:
    raw = raw_points([0, 1, 2], [0, 0.03, 0.07], [None, [], [(1, 2, 0.3), (5, 6, 0.8)]])
    assert not raw[0].labelled and raw[1].x is None and (raw[2].x, raw[2].conf) == (5, 0.8)


# --- events ----------------------------------------------------------------------------


def v_path(n_each=10, apex=(500.0, 400.0)):
    _, _, a = line(n_each, start=(apex[0] - 900 * (n_each - 1) / FPS, apex[1]), v=(900, 0))
    _, _, b = line(n_each, start=apex, v=(-700, -500))
    pos = a + b[1:]
    return [(f, f / FPS, x, y) for f, (x, y) in enumerate(pos)], n_each - 1


def test_hit_at_wrist_and_no_event_on_a_straight_line() -> None:
    points, apex_i = v_path()
    times = {p[0]: p[1] for p in points}
    wrists = {f: [(500.0, 410.0, 60.0)] for f in times}  # a wrist next to the apex
    events = detect_events(points, wrists, times)
    assert [e["type"] for e in events] == ["hit"]
    assert abs(events[0]["frame"] - apex_i) <= 1 and 0 < events[0]["conf"] <= 1
    frames, ts, pos = line(30)
    straight = [(f, t, x, y) for f, t, (x, y) in zip(frames, ts, pos, strict=True)]
    assert detect_events(straight, {}, {}) == []


def test_bounce_inside_court_only() -> None:
    pts = []
    for f in range(20):  # down until frame 10, then up
        t = f / FPS
        y = 500 + 600 * t if f <= 10 else 500 + 600 * 10 / FPS - 500 * (t - 10 / FPS)
        pts.append((f, t, 5.0 + 60 * t, y))
    times = {p[0]: p[1] for p in pts}
    events = detect_events(pts, {}, times)
    assert [e["type"] for e in events] == ["bounce"] and abs(events[0]["frame"] - 10) <= 1
    h_far = np.array([[1.0, 0, 1000], [0, 1.0, 0], [0, 0, 1]])  # projects far outside
    assert detect_events(pts, {}, times, h_far) == []


def test_match_events_within_tolerance() -> None:
    m = match_events([10, 30, 52, 80], [11, 33, 50, 60], 3)
    assert (m["tp"], m["misses"], m["false_alarms"]) == (3, [60], [80])
    assert m["precision"] == 0.75 and m["recall"] == 0.75


def test_event_config_from_dict_ignores_unknown() -> None:
    assert EventConfig.from_dict({"window_s": 0.2, "nope": 1}).window_s == 0.2
    assert KalmanConfig.from_dict({"max_gap_s": 0.5}).max_gap_s == 0.5


# --- detectors -------------------------------------------------------------------------

VIDEO = VideoMeta(path="v.mp4", fps=30, width=1920, height=1080, start_frame=0, n_frames=3)


def test_gt_detector_states() -> None:
    frames = [
        BallFrame(frame=0, x=10, y=20, visible=True, conf=1.0, interpolated=False),
        BallFrame(frame=1, x=None, y=None, visible=False, conf=None, interpolated=False),
        BallFrame(frame=2, x=None, y=None, visible=None, conf=None, interpolated=False),
    ]
    d = GTDetector(BallFile(video=VIDEO, frames=frames))
    assert d(0, None) == [(10, 20, 1.0)] and d(1, None) == [] and d(2, None) is None


def test_yolo_detector_scales_back_to_the_frame() -> None:
    seen = []

    def boxes(img):
        seen.append(img.shape)
        return [(640.0, 360.0, 0.9)]

    d = YoloDetector("unused.pt", boxes=boxes)
    assert d(0, np.zeros((1080, 1920, 3), np.uint8)) == [(960.0, 540.0, 0.9)]
    assert seen == [(720, 1280, 3)]


def test_tracknet_detector_buffers_three_frames(tmp_path) -> None:
    from pipeline.ball.train import load_cfg

    cfg = load_cfg()
    cfg["model"]["base"] = 4
    cfg["size"] = [64, 32]
    torch.manual_seed(0)
    model = TrackNet(3, 4)
    torch.save({"model": model.state_dict(), "cfg": cfg}, tmp_path / "t.pt")
    d = TrackNetDetector(tmp_path / "t.pt", threshold=0.0)  # always detects
    img = np.zeros((360, 640, 3), np.uint8)
    assert d(0, img) == [] and d(1, img) == []
    ((x, y, conf),) = d(2, img)
    assert 0 <= x < 640 and 0 <= y < 360 and 0 <= conf <= 1
    assert d(3, img, cut=True) == []  # the buffer restarts at a cut


# --- stage, contract, run args ---------------------------------------------------------


def test_ball_file_events_validated() -> None:
    frames = [
        BallFrame(frame=f, x=None, y=None, visible=False, conf=None, interpolated=False)
        for f in range(3)
    ]
    ev = BallEvent(frame=1, type="hit", conf=0.8, x=1.0, y=2.0)
    assert BallFile(video=VIDEO, frames=frames, events=[ev]).schema_version == "1.2"
    with pytest.raises(ValueError):
        BallFile(video=VIDEO, frames=frames, events=[ev.model_copy(update={"frame": 5})])
    with pytest.raises(ValueError):
        BallFile(video=VIDEO, frames=frames, events=[ev, ev.model_copy(update={"frame": 0})])


def run_stage(cfg: dict, end: int = 29, stride: int = 1) -> tuple[BallFile, BallStage]:
    stage = BallStage()
    sink = JsonFileSink()
    Runner(VideoFileSource(SAMPLE, 0, end, stride), [stage], [sink], {"ball": cfg}).run()
    return sink.files["ball.json"], stage


def gt_ball(tmp_path, end: int = 29) -> BallFile:
    return convert("FinalF_1", 0, end, tmp_path / "gt", DATA, SAMPLE).files["ball.json"]


def test_stage_gt_replays_ground_truth(tmp_path) -> None:
    gt = gt_ball(tmp_path)
    ball, stage = run_stage({"detector": "gt", "ball_file": gt, "corners": CORNERS})
    assert ball.frames == gt.frames and ball.schema_version == "1.2"
    assert stage.finalize()["kalman"] is False
    assert len(stage.detections()["frames"]) == 30


def test_stage_gt_with_kalman_and_stride(tmp_path) -> None:
    gt = gt_ball(tmp_path)
    cfg = {"detector": "gt", "ball_file": gt, "kalman": True, "corners": CORNERS}
    ball, _ = run_stage(cfg, stride=2)
    by = {f.frame: f for f in gt.frames}
    for f in ball.frames:
        if f.frame % 2:  # skipped by the stride: GT is known anyway
            assert f == by[f.frame]
        elif by[f.frame].visible:
            assert f.x is not None and math.dist((f.x, f.y), (by[f.frame].x, by[f.frame].y)) < 15


def test_stage_yolo_with_fake_boxes_fills_a_gap(tmp_path) -> None:
    gt = {f.frame: f for f in gt_ball(tmp_path).frames}

    calls = [0]

    def boxes(img):  # the GT ball, scaled to 1280x720, except frames 10-12
        f = calls[0]
        calls[0] += 1
        g = gt[f]
        if not g.visible or 10 <= f <= 12:
            return []
        return [(g.x * 1280 / 1920, g.y * 720 / 1080, 0.9)]

    ball, stage = run_stage({"detector": "yolo", "boxes": boxes, "corners": CORNERS})
    assert all(gt[f].visible for f in (9, 10, 11, 12, 13))
    filled = [f.frame for f in ball.frames if f.interpolated]
    assert filled == [10, 11, 12]
    assert stage.finalize()["kalman"] is True


def test_run_args_ball() -> None:
    base = ["--video", "v.mp4", "--out", "o"]
    assert parse_args(base + ["--use-gt-ball"]).ball == "gt"
    a = parse_args(base + ["--ball", "yolo", "--no-kalman"])
    assert a.ball == "yolo" and a.no_kalman and not a.use_gt_ball
    with pytest.raises(SystemExit):
        parse_args(base + ["--ball", "tracknet"])  # needs --ball-checkpoint
    with pytest.raises(SystemExit):
        parse_args(base + ["--ball", "yolo", "--use-gt-ball"])
