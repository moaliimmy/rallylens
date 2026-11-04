from pathlib import Path

import cv2
import pytest

from pipeline.court.draw import canvas_size, write_court_video, write_heatmaps
from pipeline.court.project import project
from pipeline.data.padeltracker import convert
from pipeline.schemas import (
    BallFile,
    BallFrame,
    PlayerBox,
    PlayersFile,
    PlayersFrame,
    VideoMeta,
    validate_match,
)
from pipeline.viz import write_overlay

DATA = Path(__file__).parent / "data"
# Top-down image: 100 px per metre, court corner (0, 0) at pixel (100, 100).
RECT = [(100, 100), (1100, 100), (1100, 2100), (100, 2100)]
VIDEO = VideoMeta(path="x.mp4", fps=30, width=1200, height=2200, start_frame=10, n_frames=2)


def test_project_feet_ball_and_unprocessed_frames() -> None:
    box = PlayerBox(player_id=2, bbox=(780, 1500, 820, 1800), conf=0.9, side="near")
    players = PlayersFile(
        video=VIDEO,
        frames=[PlayersFrame(frame=10, players=[box]), PlayersFrame(frame=11, players=None)],
    )
    ball = BallFile(
        video=VIDEO,
        frames=[
            BallFrame(frame=10, x=600, y=1100, visible=True, conf=1.0, interpolated=False),
            BallFrame(frame=11, x=None, y=None, visible=False, conf=None, interpolated=False),
        ],
    )
    court = project(players, RECT, ball)
    f0, f1 = court.frames
    assert (f0.players[0].player_id, f0.players[0].x, f0.players[0].y) == (2, 7.0, 17.0)
    assert (f0.ball.x, f0.ball.y) == pytest.approx((5, 10))
    assert f1.players is None and f1.ball is None
    assert court.image_corners == tuple(tuple(map(float, c)) for c in RECT)


def test_court_video_and_heatmaps_from_sample(tmp_path) -> None:
    gt = convert(
        "FinalF_1", 0, 149, tmp_path / "gt", dataset_root=DATA, video=DATA / "sample_5s.mp4"
    )
    corners = [(596.9, 318.8), (1328.1, 312.5), (1714.1, 945.3), (210.9, 948.4)]
    # Every other frame processed, like --stride 2.
    players = gt.files["players.json"].model_copy(deep=True)
    for f in players.frames[1::2]:
        f.players = None
    court = project(players, corners, gt.files["ball.json"])
    court.save(tmp_path / "out" / "court_coords.json")
    players.save(tmp_path / "out" / "players.json")
    validate_match(tmp_path / "out")

    assert write_court_video(court, tmp_path / "court.mp4") == 75
    cap = cv2.VideoCapture(str(tmp_path / "court.mp4"))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 75 and size == canvas_size()
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(15)
    cap.release()
    assert [p.name for p in write_heatmaps(court, tmp_path)] == [
        f"heatmap_P{i}.png" for i in (1, 2, 3, 4)
    ]

    n = write_overlay(
        DATA / "sample_5s.mp4", tmp_path / "overlay.mp4", players, None, gt.files["ball.json"]
    )
    assert n == 75
