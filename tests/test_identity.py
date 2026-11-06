import sys

import numpy as np
import pytest

from pipeline.players.identity import IdentityStage, palette, palette_distance, torso_polygon
from pipeline.runner import JsonFileSink, Runner
from pipeline.schemas import PlayerBox, PlayersFile, PlayersFrame, VideoMeta
from pipeline.stage import Stage

RED = (40, 40, 200)  # BGR
DARK = (60, 20, 40)  # dark maroon
PX_PER_M = 40  # synthetic top-down court image: 10 x 20 m -> 400 x 800 px, origin at (0, 0)
CORNERS = [(0, 0), (400, 0), (400, 800), (0, 800)]
FPS = 30


def shirt(colour, h: int, w: int, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(-12, 13, (h, w, 3))
    return np.clip(np.array(colour) + noise, 0, 255).astype(np.uint8)


def test_palette_is_size_independent() -> None:
    small = palette(shirt(RED, 12, 8).reshape(-1, 3))
    large = palette(shirt(RED, 300, 200, seed=1).reshape(-1, 3))
    other = palette(shirt(DARK, 300, 200).reshape(-1, 3))
    assert palette_distance(small, large) < 5
    assert palette_distance(small, other) > 4 * palette_distance(small, large)


def test_saturation_weighting_favours_kit_colour() -> None:
    grey = np.full((500, 3), 128, np.uint8)  # e.g. a white line or background
    red = shirt(RED, 25, 20).reshape(-1, 3)  # same number of red pixels
    centres, weights = palette(np.concatenate([grey, red]), k=2)
    red_lab = palette(red, k=1)[0][0]
    top = centres[int(np.argmax(weights))]
    assert np.linalg.norm(top - red_lab) < 10  # the saturated red dominates


def test_torso_polygon_from_keypoints_or_box() -> None:
    kps = [None] * 17
    for i, xy in ((5, (10, 20)), (6, (30, 20)), (12, (28, 50)), (11, (12, 50))):
        kps[i] = (*xy, 0.9)
    assert torso_polygon((0, 0, 40, 100), kps, 0.3).tolist() == [
        [10, 20],
        [30, 20],
        [28, 50],
        [12, 50],
    ]
    box = torso_polygon((0, 0, 40, 100), None, 0.3)
    assert box.min(axis=0).tolist() == [10, 20] and box.max(axis=0).tolist() == [30, 50]


# --- end to end through the runner -----------------------------------------------------


def box_at(x_m: float, y_m: float) -> tuple[float, float, float, float]:
    """A 40x80 px player box with its feet at court (x_m, y_m)."""
    fx, fy = x_m * PX_PER_M, y_m * PX_PER_M
    return (fx - 20, fy - 80, fx + 20, fy)


# Two segments; the teams swap ends at the cut (frame 10). Slots are the tracker's IDs.
# Segment 1: red near (slot 1 right x=7 -> drive, slot 2 left), dark far (slot 3 at x=3 is
# the far team's right -> drive, slot 4). Segment 2: dark near (slot 1 x=6 drive, slot 2),
# red far (slot 3 at x=2 -> drive, slot 4).
SEG1 = {1: (7, 17, RED), 2: (3, 17, RED), 3: (3, 3, DARK), 4: (7, 3, DARK)}
SEG2 = {1: (6, 16, DARK), 2: (4, 17, DARK), 3: (2, 4, RED), 4: (8, 3, RED)}
N = 20
VIDEO = VideoMeta(path="x.mp4", fps=FPS, width=400, height=800, n_frames=N)


def layout(i: int) -> dict:
    return SEG1 if i < N // 2 else SEG2


class Source:
    video = VIDEO
    dropped = 0

    def __iter__(self):
        for i in range(N):
            img = np.full((800, 400, 3), (180, 120, 40), np.uint8)  # blue court
            for x, y, colour in layout(i).values():
                x1, y1, x2, y2 = (int(v) for v in box_at(x, y))
                img[y1:y2, x1:x2] = shirt(colour, y2 - y1, x2 - x1, seed=i)
            yield i, i / FPS, img


class FakePlayers(Stage):
    name, file_name = "players", "players.json"

    def process(self, frame_idx, frame, context):
        if frame_idx == N // 2:
            context["segment_start"] = True
        boxes = [
            PlayerBox(player_id=s, bbox=box_at(x, y), conf=0.9, side="near" if y > 10 else "far")
            for s, (x, y, _) in layout(frame_idx).items()
        ]
        return PlayersFrame(frame=frame_idx, players=boxes)

    def make_file(self, video, results):
        return PlayersFile(video=video, frames=results)


def run_identity():
    sink = JsonFileSink()
    identity = IdentityStage()
    configs = {"identity": {"corners": CORNERS, "template_min_s": 0.1}}
    report = Runner(Source(), [FakePlayers(), identity], [sink], configs).run()
    return sink.files["players.json"], report["stages"]["identity"]["segments"]


def ids_at(players: PlayersFile, frame: int) -> dict[tuple, int]:
    return {
        tuple(round(v) for v in b.bbox): (b.player_id, b.side)
        for b in players.frames[frame].players
    }


def test_teams_keep_ids_across_change_of_ends() -> None:
    players, segments = run_identity()
    expect = {  # (x, y) -> (final id, side)
        0: {(7, 17): (1, "near"), (3, 17): (2, "near"), (3, 3): (3, "far"), (7, 3): (4, "far")},
        N - 1: {(2, 4): (1, "far"), (8, 3): (2, "far"), (6, 16): (3, "near"), (4, 17): (4, "near")},
    }
    for f, want in expect.items():
        got = ids_at(players, f)
        assert {k: got[tuple(round(v) for v in box_at(*k))] for k in want} == want
    assert [s["team_sides"] for s in segments] == [
        {"A": "near", "B": "far"},
        {"A": "far", "B": "near"},
    ]
    assert all(not s["flags"] for s in segments)
    assert segments[0]["margin"] > 20  # red and dark are far apart
    # Templates per (team, side): the second segment has the teams the other way round.
    assert [s["templates_learned"] for s in segments] == [["A_near", "B_far"], ["A_far", "B_near"]]


def test_close_role_split_is_flagged() -> None:
    global SEG2
    saved = SEG2
    SEG2 = {1: (5.2, 16, DARK), 2: (5.1, 17, DARK), 3: (2, 4, RED), 4: (8, 3, RED)}  # both right
    try:
        _, segments = run_identity()
    finally:
        SEG2 = saved
    assert "close_role_B" in segments[1]["flags"]
    assert segments[1]["role_split"]["B"] == pytest.approx(0.5)


def test_colour_split_across_the_net_is_flagged_and_sides_win() -> None:
    global SEG2
    saved = SEG2
    # One red player near with a dark partner: impossible in padel, so a colour error.
    SEG2 = {1: (6, 16, RED), 2: (4, 17, DARK), 3: (2, 4, DARK), 4: (8, 3, RED)}
    try:
        players, segments = run_identity()
    finally:
        SEG2 = saved
    assert "split_crosses_net" in segments[1]["flags"]
    teams = {s: v["team"] for s, v in segments[1]["players"].items()}
    assert teams[1] == teams[2] and teams[3] == teams[4]  # teammates share a side
    assert segments[1]["templates_learned"] == []  # a flagged segment teaches nothing


def test_far_templates_come_from_the_swapped_segment(monkeypatch) -> None:
    """A kit looks different from the far end (here: blended with the court). Once a swapped
    segment teaches A-far and B-near, each player is compared with their own side's look."""
    court = np.array((180, 120, 40))

    def blended(colour, h, w, seed=0):
        return shirt(tuple((np.array(colour) + court) // 2), h, w, seed)

    far = {1: (7, 17, RED), 2: (3, 17, RED), 3: (3, 3, "far_dark"), 4: (7, 3, "far_dark")}
    swap = {1: (6, 16, DARK), 2: (4, 17, DARK), 3: (2, 4, "far_red"), 4: (8, 3, "far_red")}
    monkeypatch.setattr(sys.modules[__name__], "SEG1", far)
    monkeypatch.setattr(sys.modules[__name__], "SEG2", swap)
    real_shirt = shirt

    def fake_shirt(colour, h, w, seed=0):
        if colour == "far_dark":
            return blended(DARK, h, w, seed)
        if colour == "far_red":
            return blended(RED, h, w, seed)
        return real_shirt(colour, h, w, seed)

    monkeypatch.setattr(sys.modules[__name__], "shirt", fake_shirt)
    _, segments = run_identity()
    assert [s["team_sides"]["A"] for s in segments] == ["near", "far"]
    assert segments[1]["templates_learned"] == ["A_far", "B_near"]
    assert segments[1]["colour_cost"] < 5  # each player matched with their own side's look
