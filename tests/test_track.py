from pipeline.court.homography import compute_homography
from pipeline.players.track import Detection, IdKeeper, in_court

# Top-down image, 100 px per metre, court origin at pixel (100, 100).
H = compute_homography([(100, 100), (1100, 100), (1100, 2100), (100, 2100)])
FPS = 30


def det(x_m: float, y_m: float, track_id: int | None, conf: float = 0.9) -> Detection:
    """A 40x150 px box whose foot point is at court (x_m, y_m)."""
    fx, fy = 100 + 100 * x_m, 100 + 100 * y_m
    return Detection(bbox=(fx - 20, fy - 150, fx + 20, fy), conf=conf, track_id=track_id)


# Start positions: near-left, near-right, far-left, far-right.
START = {10: (2, 17), 11: (8, 16), 12: (3, 3), 13: (7, 4)}


def step(keeper: IdKeeper, frame: int, tracks: dict[int | None, tuple[float, float]]):
    """Run one frame; returns {player_id: (track position, held)}."""
    people = in_court([det(x, y, tid) for tid, (x, y) in tracks.items()], H, 0.3, 1.5)
    boxes = keeper.update(frame, people)
    return {b.player_id: (b.bbox[3], b.held) for b in boxes}


def ids_by_track(keeper: IdKeeper) -> dict[int, int]:
    return {s.track_id: pid for pid, s in keeper.slots.items() if s.track_id is not None}


def started() -> IdKeeper:
    keeper = IdKeeper(fps=FPS)
    step(keeper, 0, START)
    return keeper


def test_in_court_side_and_end_margins() -> None:
    dets = [det(5, 15, 1, 0.5), det(-0.6, 16, 2, 0.99), det(2, 21.2, 3, 0.8), det(9, 4, 4, 0.7)]
    people = in_court(dets, H, side_margin_m=0.3, end_margin_m=1.5)
    # The side-glass "reflection" at x = -0.6 is dropped; the deep player at y = 21.2 is kept.
    assert [p.detection.track_id for p in people] == [3, 4, 1]


def test_initial_ids_by_slot() -> None:
    keeper = started()
    assert ids_by_track(keeper) == {10: 1, 11: 2, 12: 3, 13: 4}
    assert [e["reason"] for e in keeper.events] == ["initial"] * 4


def test_ids_stay_with_tracks_when_partners_cross() -> None:
    keeper = started()
    crossed = {10: (8, 17), 11: (2, 16), 12: (3, 3), 13: (7, 4)}
    step(keeper, 2, crossed)
    assert ids_by_track(keeper) == {10: 1, 11: 2, 12: 3, 13: 4}
    assert keeper.stats()["reassociations"] == 0


def test_lost_player_is_held_for_one_second() -> None:
    keeper = started()
    without_1 = {k: v for k, v in START.items() if k != 10}
    out = step(keeper, 2, without_1)
    assert out[1][1] is True  # held
    assert all(not held for pid, (_, held) in out.items() if pid != 1)
    assert 1 in step(keeper, 30, without_1)  # 30 frames after the last sighting: still held
    assert 1 not in step(keeper, 32, without_1)  # 32 frames: dropped
    assert keeper.stats()["held_boxes"] == 2


def test_new_track_near_missing_player_takes_their_id() -> None:
    keeper = started()
    step(keeper, 2, {k: v for k, v in START.items() if k != 11})  # player 2 lost
    out = step(keeper, 4, {**{k: v for k, v in START.items() if k != 11}, 21: (8.5, 16.5)})
    assert ids_by_track(keeper)[21] == 2 and out[2][1] is False
    (event,) = [e for e in keeper.events if e["reason"] != "initial"]
    assert event == {
        "frame": 4,
        "player_id": 2,
        "old_track": 11,
        "new_track": 21,
        "reason": "nearest",
        "distance_m": 0.71,
    }


def test_new_track_ignored_when_nobody_missing_and_stays_ignored() -> None:
    keeper = started()
    reflection = (0.1, 17)  # inside the side margin, next to player 1
    step(keeper, 2, {**START, 30: reflection})
    assert 30 in keeper.ignored and 30 not in ids_by_track(keeper)
    # Player 1 is lost later: the ignored track still can't take their ID.
    out = step(keeper, 4, {**{k: v for k, v in START.items() if k != 10}, 30: reflection})
    assert out[1][1] is True and 30 not in ids_by_track(keeper)


def test_frame_2992_scenario_reflection_and_lost_player() -> None:
    """A reflection appears while all 4 are tracked, then a near player's track is lost and
    comes back as a new track: the near player gets their ID back, the reflection nothing."""
    keeper = started()
    step(keeper, 2, {**START, 40: (0.2, 16.8)})  # reflection: ignored
    lost = {k: v for k, v in START.items() if k != 11}
    step(keeper, 4, {**lost, 40: (0.2, 16.8)})  # player 2 (track 11) lost, held
    step(keeper, 6, {**lost, 40: (0.2, 16.8), 41: (7.8, 16.2)})  # player 2 back as track 41
    assert ids_by_track(keeper) == {10: 1, 41: 2, 12: 3, 13: 4}


def test_far_or_other_side_track_waits_for_release() -> None:
    keeper = started()
    lost = {k: v for k, v in START.items() if k != 12}  # far-left player (3) lost
    step(keeper, 2, lost)
    # A new track on the near side, or 3 m away on the far side: not player 3 yet.
    step(keeper, 4, {**lost, 50: (3, 12)})
    step(keeper, 6, {**lost, 51: (6, 3)})
    assert ids_by_track(keeper)[12] == 3  # still the old (lost) track; 50 and 51 not linked
    assert 50 not in ids_by_track(keeper) and 51 not in ids_by_track(keeper)
    # After release_s (3 s = 90 frames) without player 3, a new far-side track takes the ID.
    step(keeper, 100, {**lost, 52: (6, 2)})
    assert ids_by_track(keeper)[52] == 3
    assert keeper.events[-1]["reason"] == "released"


def test_unconfirmed_detection_fills_for_one_frame_only() -> None:
    keeper = started()
    lost = {k: v for k, v in START.items() if k != 10}
    out = step(keeper, 2, {**lost, None: (2.2, 17)})
    assert out[1][1] is False  # filled by the unconfirmed detection, not held
    assert ids_by_track(keeper)[10] == 1  # still linked to the old track


def test_scene_cut_reassigns_all_ids_by_slot() -> None:
    """The broadcast cuts between points: every player jumps and gets a new track."""
    keeper = started()
    step(keeper, 2, {})  # the cut frame: tracker returns nothing, all held
    after = {20: (6.7, 18.2), 21: (1.7, 18.9), 22: (5.4, 2.8), 23: (6.3, 6.9)}
    out = step(keeper, 4, after)
    assert keeper.cuts == [4]
    assert ids_by_track(keeper) == {21: 1, 20: 2, 22: 3, 23: 4}  # by slot again
    assert all(not held for _, held in out.values())
    cut_events = [e for e in keeper.events if e["reason"] == "cut"]
    assert sorted((e["player_id"], e["old_track"]) for e in cut_events) == [
        (1, 10),
        (2, 11),
        (3, 12),
        (4, 13),
    ]


def test_one_new_track_is_not_a_cut() -> None:
    keeper = started()
    out = step(keeper, 2, {30: (5, 12)})  # all 4 lost, one stray new track
    assert keeper.cuts == [] and all(held for _, held in out.values())


def test_duplicate_track_takes_over_when_original_dies() -> None:
    """The tracker starts a second track on the far-left player (frame 900 in FinalF);
    then the original track dies and the duplicate carries on."""
    keeper = started()
    step(keeper, 2, {**START, 46: (3.05, 3.0)})  # duplicate, 0.05 m from track 12
    assert 46 not in keeper.ignored
    without_12 = {k: v for k, v in START.items() if k != 12}
    out = step(keeper, 4, {**without_12, 46: (3.1, 3.1)})
    assert ids_by_track(keeper)[46] == 3 and out[3][1] is False


def test_release_never_crosses_the_net() -> None:
    keeper = started()
    lost = {k: v for k, v in START.items() if k != 12}  # far-left player (3) lost
    step(keeper, 2, lost)
    step(keeper, 100, {**lost, 60: (3, 12)})  # long after: a new track, but near side
    assert 60 not in ids_by_track(keeper)


def test_partial_cut_keeps_surviving_track() -> None:
    """Cut at FinalF frame 1824: a far player stood still and kept her track; the near
    players jumped and got new tracks."""
    keeper = started()
    after = {20: (6.0, 18.5), 21: (2.5, 18.0), 12: (3.1, 3.0), 23: (7.5, 4.5)}
    step(keeper, 2, after)
    assert keeper.cuts == [2]
    assert ids_by_track(keeper) == {21: 1, 20: 2, 12: 3, 23: 4}
    assert not [e for e in keeper.events if e["reason"] == "cut" and e["player_id"] == 3]


def test_partner_crossing_with_one_new_track_is_not_a_cut() -> None:
    keeper = started()
    # Only player 2's track breaks: a normal re-association, not a cut.
    step(keeper, 2, {10: (2, 17), 31: (7.8, 16.3), 12: (3, 3), 13: (7, 4)})
    assert keeper.cuts == [] and keeper.events[-1]["reason"] == "nearest"
