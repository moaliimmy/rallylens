import argparse

import pytest

from pipeline.run import RUNNABLE, STAGES, infer_match, parse_args, parse_stages


def test_pipeline_has_seven_stages() -> None:
    assert [name for name, _ in STAGES] == [
        "players",
        "ball",
        "pose",
        "court",
        "shots",
        "rallies",
        "tactics",
    ]


def test_parse_args_defaults() -> None:
    args = parse_args(["--video", "match.mp4", "--out", "out"])
    assert (args.start, args.end, args.stride) == (0, None, 1)
    assert args.stages == list(RUNNABLE)
    assert not args.use_gt_ball and not args.use_gt_shots


def test_parse_stages() -> None:
    assert parse_stages("players, court") == ["players", "court"]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_stages("players,ball")  # ball isn't implemented
    with pytest.raises(argparse.ArgumentTypeError):
        parse_stages("pose,court")  # players is required


def test_infer_match() -> None:
    assert infer_match("E:/data/2022_BCN_FinalF_1_sample.mp4") == "FinalF_1"
    assert infer_match("2022_BCN_FinalM_1.mp4") == "FinalM_1"
    assert infer_match("tests/data/sample_5s.mp4") is None
