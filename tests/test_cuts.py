import numpy as np

from pipeline.cuts import CutDetector, match_cuts

H, W = 180, 320


def scene(seed: int) -> np.ndarray:
    """A 'court' scene: coloured blocks, different per seed (a new shot / new adverts)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = rng.integers(0, 255, 3)
    for _ in range(12):
        x, y = rng.integers(0, W - 40), rng.integers(0, H - 30)
        img[y : y + 30, x : x + 40] = rng.integers(0, 255, 3)
    return img


def frame(base: np.ndarray, blob_x: int, seed: int) -> np.ndarray:
    """The scene with a moving 'player' blob and a little sensor noise."""
    img = base.copy()
    x = blob_x % (W - 20)
    img[80:120, x : x + 20] = (20, 20, 200)
    noise = np.random.default_rng(seed).integers(-3, 4, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def run(det: CutDetector, frames, dt: float) -> list[int]:
    return [i for i, img in enumerate(frames) if det.update(i * dt, img).is_cut]


def test_motion_alone_is_not_a_cut() -> None:
    base = scene(1)
    frames = [frame(base, 3 * i, i) for i in range(90)]
    assert run(CutDetector(), frames, 1 / 30) == []


def test_hard_change_is_one_cut_at_that_frame() -> None:
    a, b = scene(1), scene(2)
    frames = [frame(a, 3 * i, i) for i in range(40)] + [frame(b, 3 * i, i) for i in range(40, 80)]
    assert run(CutDetector(), frames, 1 / 30) == [40]


def test_low_frame_rate_still_one_cut() -> None:
    """Stride 6 / a slow live stream: frames 0.2 s apart, more motion between them."""
    a, b = scene(3), scene(4)
    frames = [frame(a, 18 * i, i) for i in range(20)] + [frame(b, 18 * i, i) for i in range(20, 40)]
    assert run(CutDetector(), frames, 0.2) == [20]


def test_cuts_closer_than_min_gap_count_once() -> None:
    a, b, c = scene(5), scene(6), scene(7)
    frames = (
        [frame(a, i, i) for i in range(30)]
        + [frame(b, i, i) for i in range(30, 33)]  # 0.1 s later another cut
        + [frame(c, i, i) for i in range(33, 60)]
    )
    assert run(CutDetector(min_gap_s=0.5), frames, 1 / 30) == [30]


def test_no_cut_before_a_baseline_exists() -> None:
    a, b = scene(8), scene(9)
    det = CutDetector(min_history=3)
    results = [det.update(i / 30, img) for i, img in enumerate([frame(a, 0, 0), frame(b, 0, 1)])]
    assert not any(r.is_cut for r in results)  # first frame and frame 2 have no baseline


def test_baseline_window_is_in_seconds() -> None:
    det = CutDetector(window_s=1.0)
    base = scene(10)
    for i in range(60):
        det.update(i / 30, frame(base, i, i))
    assert all(t >= 59 / 30 - 1.0 for t, _ in det.history)
    assert len(det.history) <= 31


def test_match_cuts_allows_stride_lag_and_one_frame_early() -> None:
    m = match_cuts([99, 205, 300, 301], [100, 200, 300, 400], stride=3)
    assert m["misses"] == [200, 400]  # 205 is more than 3 frames late
    assert m["false_alarms"] == [205, 301]  # each true cut matches one detection
    assert m["precision"] == 0.5 and m["recall"] == 0.5
