from pipeline.run import STAGES, main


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


def test_run_prints_stages(capsys) -> None:
    main(["--video", "match.mp4", "--out", "out"])
    assert "tactics" in capsys.readouterr().out
