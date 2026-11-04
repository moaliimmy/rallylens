from pipeline.court.homography import compute_homography
from pipeline.players.track import Detection, IdMapper, in_court, players_frame

# Top-down image, 100 px per metre, court origin at pixel (100, 100).
H = compute_homography([(100, 100), (1100, 100), (1100, 2100), (100, 2100)])


def det(x_m: float, y_m: float, conf: float = 0.9, track_id: int | None = None) -> Detection:
    """A 40x150 px box whose foot point is at court (x_m, y_m)."""
    fx, fy = 100 + 100 * x_m, 100 + 100 * y_m
    return Detection(bbox=(fx - 20, fy - 150, fx + 20, fy), conf=conf, track_id=track_id)


def test_in_court_drops_outside_and_sorts_by_conf() -> None:
    dets = [det(5, 15, 0.5), det(-3, 10, 0.99), det(2, 20.5, 0.8), det(9, 4, 0.7)]
    people = in_court(dets, H, margin_m=1.0)
    assert [p.detection.conf for p in people] == [0.8, 0.7, 0.5]  # (-3, 10) is outside


def test_ids_follow_slots_then_stick_to_tracks() -> None:
    mapper = IdMapper()
    first = in_court(
        [det(2, 17, track_id=10), det(8, 16, track_id=11), det(3, 3, track_id=12),
         det(7, 4, track_id=13)],
        H,
        1.0,
    )  # fmt: skip
    frame0 = players_frame(0, first, mapper)
    by_track = {p.detection.track_id: b.player_id for p, b in zip(
        sorted(first, key=lambda p: mapper.pid_of[p.detection.track_id]), frame0.players,
        strict=True)}  # fmt: skip
    assert by_track == {10: 1, 11: 2, 12: 3, 13: 4}
    assert [b.side for b in frame0.players] == ["near", "near", "far", "far"]

    # Near partners swap sides: tracks keep their IDs.
    swapped = in_court(
        [det(8, 17, track_id=10), det(2, 16, track_id=11), det(3, 3, track_id=12),
         det(7, 4, track_id=13)],
        H,
        1.0,
    )  # fmt: skip
    assert mapper.assign(swapped) == [1, 2, 3, 4]


def test_new_track_takes_free_slot() -> None:
    mapper = IdMapper()
    mapper.assign(in_court([det(2, 17, track_id=1), det(7, 4, track_id=2)], H, 1.0))
    # Track 1 is lost; a new track appears near-left: ID 1 is free again.
    assert mapper.assign(in_court([det(2.5, 17, track_id=5), det(7, 4, track_id=2)], H, 1.0)) == [
        1,
        4,
    ]


def test_slot_taken_falls_back_to_same_side() -> None:
    mapper = IdMapper()
    pids = mapper.assign(in_court([det(2, 17, track_id=1), det(3, 16, track_id=2)], H, 1.0))
    assert sorted(pids) == [1, 2]
