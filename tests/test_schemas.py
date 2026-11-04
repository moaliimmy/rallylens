import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline import schemas as s

VIDEO = s.VideoMeta(path="clip.mp4", fps=30.0, width=1920, height=1080, n_frames=2)
POINT = (100.0, 200.0, 0.9)

# Frame 0 has data, frame 1 has missing values.
EXAMPLES: list[s.StageFile] = [
    s.PlayersFile(
        video=VIDEO,
        frames=[
            s.PlayersFrame(
                frame=0,
                players=[s.PlayerBox(player_id=1, bbox=(10, 20, 60, 180), conf=0.9, side="near")],
            ),
            s.PlayersFrame(frame=1, players=[]),
        ],
    ),
    s.BallFile(
        video=VIDEO,
        frames=[
            s.BallFrame(frame=0, x=500, y=300, visible=True, conf=0.8, interpolated=False),
            s.BallFrame(frame=1, x=None, y=None, visible=False, conf=None, interpolated=False),
        ],
    ),
    s.PoseFile(
        video=VIDEO,
        frames=[
            s.PoseFrame(
                frame=0, poses=[s.PlayerPose(player_id=1, keypoints=[POINT] * 16 + [None])]
            ),
            s.PoseFrame(frame=1, poses=[]),
        ],
    ),
    s.CourtFile(
        video=VIDEO,
        homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        image_corners=((400, 200), (1500, 200), (1800, 1000), (100, 1000)),
        frames=[
            s.CourtFrame(
                frame=0,
                players=[s.CourtPlayer(player_id=1, x=3.5, y=18.0)],
                ball=s.CourtPoint(x=5.0, y=12.0),
            ),
            s.CourtFrame(frame=1, players=[], ball=None),
        ],
    ),
    s.ShotsFile(
        video=VIDEO,
        shots=[
            s.Shot(
                shot_id=0,
                player_id=1,
                hit_frame=1,
                start_frame=0,
                end_frame=1,
                shot_type="forehand",
                conf=0.7,
                original_label=None,
            )
        ],
    ),
    s.RalliesFile(
        video=VIDEO,
        rallies=[
            s.Rally(
                rally_id=0,
                start_frame=0,
                end_frame=1,
                server_id=None,
                shot_ids=[0],
                end_reason="double_bounce",
                winning_side="near",
            )
        ],
    ),
    s.ReportFile(
        video=VIDEO,
        players=[
            s.PlayerStats(
                player_id=1,
                shot_counts={"forehand": 1},
                distance_m=None,
                mean_position=s.CourtPoint(x=3.5, y=18.0),
                net_time_pct=12.5,
            )
        ],
        insights=[
            s.Insight(
                text="Player 1 only hits forehands.",
                metric="forehand_rate",
                value=1.0,
                evidence_rally_ids=[0],
            )
        ],
    ),
]


@pytest.mark.parametrize("model", EXAMPLES, ids=lambda m: type(m).__name__)
def test_round_trip(model: s.StageFile, tmp_path) -> None:
    path = tmp_path / "out.json"
    model.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data)[:2] == ["schema_version", "video"]
    assert type(model).load(path) == model


def test_missing_values_are_null() -> None:
    data = json.loads(EXAMPLES[1].model_dump_json())
    assert data["frames"][1]["x"] is None


def test_frames_must_cover_video() -> None:
    with pytest.raises(ValidationError):
        s.BallFile(video=VIDEO, frames=[EXAMPLES[1].frames[0]])


def test_inconsistent_ball_state_rejected() -> None:
    with pytest.raises(ValidationError):
        s.BallFrame(frame=0, x=0, y=0, visible=False, conf=None, interpolated=False)


def test_unlabelled_ball_frame() -> None:
    s.BallFrame(frame=0, x=None, y=None, visible=None, conf=None, interpolated=False)
    with pytest.raises(ValidationError):
        s.BallFrame(frame=0, x=1, y=1, visible=None, conf=None, interpolated=False)


def test_frames_start_at_start_frame() -> None:
    video = VIDEO.model_copy(update={"start_frame": 100})
    frames = [s.PlayersFrame(frame=100, players=None), s.PlayersFrame(frame=101, players=[])]
    s.PlayersFile(video=video, frames=frames)
    with pytest.raises(ValidationError):
        s.PlayersFile(video=VIDEO, frames=frames)


def test_shot_without_hitter() -> None:
    s.Shot(
        shot_id=0,
        player_id=None,
        hit_frame=None,
        start_frame=5,
        end_frame=9,
        shot_type="other",
        conf=1.0,
        original_label="Dropshot",
    )


def save_examples(directory: Path) -> None:
    names = {model: name for name, model in s.STAGE_FILES.items()}
    for example in EXAMPLES:
        example.save(directory / names[type(example)])


def test_validate_match_accepts_consistent_files(tmp_path) -> None:
    save_examples(tmp_path)
    assert set(s.validate_match(tmp_path)) == set(s.STAGE_FILES)


def test_validate_match_rejects_unknown_shot_id(tmp_path) -> None:
    save_examples(tmp_path)
    rallies = EXAMPLES[5].model_copy(deep=True)
    rallies.rallies[0].shot_ids.append(99)
    rallies.save(tmp_path / "rallies.json")
    with pytest.raises(ValueError, match=r"rally 0 has shot_ids \[99\]"):
        s.validate_match(tmp_path)


def test_validate_match_rejects_bad_player_id(tmp_path) -> None:
    save_examples(tmp_path)
    path = tmp_path / "shots.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["shots"][0]["player_id"] = 5
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"(?s)shots.json: .*player_id"):
        s.validate_match(tmp_path)


def test_validate_match_rejects_unknown_evidence_rally_id(tmp_path) -> None:
    save_examples(tmp_path)
    report = EXAMPLES[6].model_copy(deep=True)
    report.insights[0].evidence_rally_ids.append(99)
    report.save(tmp_path / "report.json")
    with pytest.raises(ValueError, match=r"insight 0 has evidence_rally_ids \[99\]"):
        s.validate_match(tmp_path)


def test_validate_match_rejects_different_video_header(tmp_path) -> None:
    save_examples(tmp_path)
    ball = EXAMPLES[1].model_copy(deep=True)
    ball.video.fps = 25.0
    ball.save(tmp_path / "ball.json")
    with pytest.raises(ValueError, match=r"ball\.json: video header .* differs from players\.json"):
        s.validate_match(tmp_path)
