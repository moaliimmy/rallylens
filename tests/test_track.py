from pipeline.court.homography import compute_homography
from pipeline.players.track import Detection, IdKeeper, buffer_updates, in_court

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
    boxes = keeper.update(frame, frame / FPS, people)  # time = frame / fps, as offline
    return {b.player_id: (b.bbox[3], b.held) for b in boxes}


def ids_by_track(keeper: IdKeeper) -> dict[int, int]:
    return {s.track_id: pid for pid, s in keeper.slots.items() if s.track_id is not None}


def started() -> IdKeeper:
    keeper = IdKeeper()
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
    # 3.3 s missing: reach 8 m/s x 3.3 s covers the court, so it's a nearest re-link.
    assert keeper.events[-1]["reason"] == "nearest"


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
    after = {20: (5.0, 19.5), 21: (4.5, 12.5), 22: (5.0, 0.5), 23: (5.5, 7.0)}  # all > 3 m away
    out = step(keeper, 4, after)
    assert keeper.cuts == [4]
    assert ids_by_track(keeper) == {21: 1, 20: 2, 22: 3, 23: 4}  # by slot again (relative x)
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
    step(keeper, 2, START)
    after = {20: (4.0, 12.5), 21: (5.0, 19.5), 12: (3.1, 3.0), 23: (5.5, 7.5)}  # 3 jump > 3 m
    step(keeper, 4, after)
    assert keeper.cuts == [4]
    assert ids_by_track(keeper) == {20: 1, 21: 2, 12: 3, 23: 4}
    assert not [e for e in keeper.events if e["reason"] == "cut" and e["player_id"] == 3]


def test_partner_crossing_with_one_new_track_is_not_a_cut() -> None:
    keeper = started()
    # Only player 2's track breaks: a normal re-association, not a cut.
    step(keeper, 2, {10: (2, 17), 31: (7.8, 16.3), 12: (3, 3), 13: (7, 4)})
    assert keeper.cuts == [] and keeper.events[-1]["reason"] == "nearest"


def test_cut_needs_jumps_beyond_reach_at_low_frame_rate() -> None:
    """Stride 6 (0.2 s between processed frames): ByteTrack loses all 4 fast-moving players
    and starts new tracks within 1.5 m of them. That's motion, not a cut."""
    keeper = started()
    step(keeper, 6, START)
    moved = {30: (3.2, 16.0), 31: (6.8, 15.5), 32: (4.4, 3.5), 33: (6.0, 5.0)}  # all <= 1.5 m
    step(keeper, 12, moved)
    assert keeper.cuts == []
    assert ids_by_track(keeper) == {30: 1, 31: 2, 32: 3, 33: 4}
    assert [e["reason"] for e in keeper.events[4:]] == ["nearest"] * 4


def test_first_frame_after_warmup_is_never_a_cut() -> None:
    """Live: the first frame takes ~3 s (model warm-up); by the next one all tracks are new
    and players moved a few metres. Reach (8 m/s x 3 s) covers it: re-linked, no cut."""
    keeper = started()
    moved = {40: (4.5, 18.0), 41: (6.0, 14.0), 42: (5.5, 4.0), 43: (8.5, 7.0)}  # ~2.5-3.2 m
    step(keeper, 90, moved)
    assert keeper.cuts == []
    assert ids_by_track(keeper) == {40: 1, 41: 2, 42: 3, 43: 4}


def test_reach_grows_with_time_between_frames() -> None:
    for distance, linked in ((3.5, True), (4.5, False)):
        keeper = started()
        step(keeper, 1, START)
        lost = {k: v for k, v in START.items() if k != 11}  # player 2 at (8, 16) lost
        # Next processed frame 0.5 s later (e.g. a slow live stream): reach = 8 x 0.5 = 4 m.
        step(keeper, 16, {**lost, 60: (8 - distance, 16)})
        assert (60 in ids_by_track(keeper)) is linked


def test_reach_does_not_grow_while_a_player_is_held() -> None:
    """Around a cut the tracker often returns nothing for a frame. Players are then missing
    for two frame gaps, but reach only covers one: a 2.5 m jump at stride 6 is a cut."""
    keeper = started()
    step(keeper, 6, START)
    step(keeper, 12, {})  # the cut frame: nothing tracked, all held
    after = {20: (4.5, 18.5), 21: (8.5, 13.6), 22: (5.4, 2.0), 23: (7.0, 6.5)}  # 2.4-2.6 m
    step(keeper, 18, after)
    assert keeper.cuts == [18]


def test_hold_is_in_seconds_at_any_stride() -> None:
    keeper = started()
    without_1 = {k: v for k, v in START.items() if k != 10}
    step(keeper, 6, START)  # stride 6: player 1 last seen at frame 6 (0.2 s)
    out = step(keeper, 36, without_1)  # 1.0 s later: still held
    assert out[1][1] is True
    assert 1 not in step(keeper, 42, without_1)  # 1.2 s later: dropped


def test_bytetrack_buffer_in_seconds() -> None:
    assert [buffer_updates(2.0, s / 30) for s in (1, 2, 6)] == [60, 30, 10]
    assert buffer_updates(2.0, 0) == 1


def test_image_cut_resets_all_players_even_if_tracks_survive() -> None:
    """FinalF 12888: a broadcast cut where 3 of 4 tracks carried on across it."""
    keeper = started()
    step(keeper, 2, START)
    after = {10: (8, 17), 11: (2, 16), 12: (7, 3), 30: (3, 4)}  # tracks 10-12 survived
    people = in_court([det(x, y, tid) for tid, (x, y) in after.items()], H, 0.3, 1.5)
    keeper.update(4, 4 / FPS, people, image_cut=True)
    assert keeper.cuts == [4] and keeper.cut_sources == ["image"]
    assert ids_by_track(keeper) == {11: 1, 10: 2, 30: 3, 12: 4}  # by slot, not by old track


def test_tracker_cut_needs_suspicious_image_when_detector_runs() -> None:
    jump = {20: (5.0, 19.5), 21: (4.5, 12.5), 22: (5.0, 0.5), 23: (5.5, 7.0)}  # a "cut"
    for suspicious, expected in ((False, []), (True, [4])):
        keeper = started()
        step(keeper, 2, START)
        people = in_court([det(x, y, tid) for tid, (x, y) in jump.items()], H, 0.3, 1.5)
        keeper.update(4, 4 / FPS, people, image_cut=False, suspicious=suspicious)
        assert keeper.cuts == expected


# --- bystanders --------------------------------------------------------------------------

PHOTOGRAPHER = (9.97, -0.83)  # FinalF: behind the far baseline, inside the 1.5 m end margin


def run_frames(keeper: IdKeeper, frames, tracks_at, dt: float = 1 / FPS) -> None:
    for f in frames:
        people = in_court([det(x, y, tid) for tid, (x, y) in tracks_at(f).items()], H, 0.3, 1.5)
        keeper.update(f, f * dt, people)


def test_still_bystander_outside_the_lines_gives_its_id_to_the_real_player() -> None:
    keeper = IdKeeper()
    three = {k: v for k, v in START.items() if k != 13}  # far-right player not detected yet

    def tracks(f):
        return {**three, 50: PHOTOGRAPHER} if f < 5 else {**three, 50: PHOTOGRAPHER, 13: (7, 4)}

    run_frames(keeper, range(5), tracks)
    assert 50 in ids_by_track(keeper)  # nothing to tell it apart yet: it takes a slot
    run_frames(keeper, range(5, 100), tracks)  # 3 s of standing still
    ids = ids_by_track(keeper)
    assert 50 not in ids and 50 in keeper.bystanders
    assert ids[13] in (3, 4)  # the real player, who was ignored as a 5th person, takes it
    assert any(e["reason"] == "bystander" and e["old_track"] == 50 for e in keeper.events)
    assert keeper.stats()["bystander_tracks"] == 1


def test_still_players_inside_or_at_the_wall_are_kept() -> None:
    """At a serve players stand still for seconds: inside the lines, or against the back
    wall where the foot point can land a little outside the line."""
    keeper = IdKeeper()
    still = {10: (2, 17), 11: (8, 20.1), 12: (3, 3), 13: (7, 0.0)}
    run_frames(keeper, range(150), lambda f: still)  # 5 s
    assert set(ids_by_track(keeper)) == set(still) and not keeper.bystanders


def test_moving_person_outside_the_lines_is_not_a_bystander() -> None:
    keeper = IdKeeper()
    three = {k: v for k, v in START.items() if k != 13}
    run_frames(keeper, range(150), lambda f: {**three, 50: (8.5 + (f % 60) / 40, -0.8)})
    assert 50 in ids_by_track(keeper) and not keeper.bystanders


def test_bystander_window_is_in_seconds() -> None:
    """Stride 6 (0.2 s per frame): not a bystander before 3 s, a bystander after."""
    keeper = IdKeeper()
    three = {k: v for k, v in START.items() if k != 13}
    run_frames(keeper, range(15), lambda f: {**three, 50: PHOTOGRAPHER}, dt=0.2)  # 2.8 s
    assert 50 in ids_by_track(keeper)
    run_frames(keeper, range(15, 17), lambda f: {**three, 50: PHOTOGRAPHER}, dt=0.2)  # 3.2 s
    assert 50 not in ids_by_track(keeper) and 50 in keeper.bystanders
