import pytest

from pipeline.court.homography import (
    COURT_CORNERS_M,
    compute_homography,
    corners_path,
    foot_point,
    inside_court,
    load_corners,
    save_corners,
    to_court,
    to_image,
)

# Top-down image: 100 px per metre, court corner (0, 0) at pixel (100, 100).
RECT = [(100, 100), (1100, 100), (1100, 2100), (100, 2100)]
# A perspective view like the broadcast camera: the far baseline is shorter.
TRAPEZOID = [(700, 250), (1220, 250), (1500, 850), (420, 850)]


def test_rectangle_maps_to_metres() -> None:
    h = compute_homography(RECT)
    ((x, y),) = to_court(h, [(600, 1100)])
    assert (x, y) == pytest.approx((5, 10))


def test_perspective_corners_and_round_trip() -> None:
    h = compute_homography(TRAPEZOID)
    for got, want in zip(to_court(h, TRAPEZOID), COURT_CORNERS_M, strict=True):
        assert got == pytest.approx(tuple(want), abs=1e-6)
    back = to_image(h, to_court(h, [(960, 500)]))
    assert back[0] == pytest.approx((960, 500), abs=1e-6)


def test_inside_court_margin() -> None:
    assert inside_court((5, 10))
    assert inside_court((-0.9, 20.9), side_margin_m=1.0)
    assert not inside_court((-1.1, 10), side_margin_m=1.0)
    assert not inside_court((5, 21.5), side_margin_m=1.0)
    assert not inside_court((-0.5, 10), side_margin_m=0.0)


def test_inside_court_separate_side_and_end_margins() -> None:
    # A side-glass reflection ~0.5 m outside the side line is dropped...
    assert not inside_court((-0.5, 15), side_margin_m=0.3, end_margin_m=1.5)
    # ...while a player 1.2 m behind the baseline is kept.
    assert inside_court((5, 21.2), side_margin_m=0.3, end_margin_m=1.5)
    assert inside_court((10.2, -1.4), side_margin_m=0.3, end_margin_m=1.5)


def test_foot_point_is_bottom_centre() -> None:
    assert foot_point((10, 20, 30, 80)) == (20, 80)


def test_corners_round_trip(tmp_path) -> None:
    path = corners_path("videos/match.mp4", court_dir=tmp_path)
    assert path == tmp_path / "match.yaml"
    save_corners(path, TRAPEZOID, "videos/match.mp4", frame=0)
    assert load_corners(path) == [tuple(map(float, c)) for c in TRAPEZOID]


def test_degenerate_or_misordered_corners_rejected() -> None:
    with pytest.raises(ValueError):
        compute_homography([(0, 0), (1, 1), (2, 2), (3, 3)])
    near_swapped = [TRAPEZOID[0], TRAPEZOID[1], TRAPEZOID[3], TRAPEZOID[2]]
    with pytest.raises(ValueError):
        compute_homography(near_swapped)
