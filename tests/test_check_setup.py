"""scripts/check_setup.py (used by setup.ps1): reports exactly what is missing."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "check_setup.py"
spec = importlib.util.spec_from_file_location("check_setup", SCRIPT)
check_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_setup)


def test_empty_machine_lists_every_missing_file(tmp_path, capsys) -> None:
    code = check_setup.main(
        ["--no-load", "--repo", str(tmp_path), "--dataset-root", str(tmp_path / "ds")]
    )
    out = capsys.readouterr().out
    assert code == 1
    expected = 7 + 2 * len(check_setup.RUN_FILES) + len(check_setup.DATASET_FILES)
    assert out.count("MISSING") == expected
    assert "models" in out and "yolo11n_ball_best.pt" in out and "model_xgb.joblib" in out
    assert "Google Drive folder RallyLens/data/run/finalm_0_17021" in out
    assert "Zenodo record 14653706" in out


def test_complete_machine_without_loading(tmp_path, capsys) -> None:
    for it in check_setup.model_items(tmp_path / "models") + check_setup.run_items(
        tmp_path / "data" / "run"
    ):
        it.path.parent.mkdir(parents=True, exist_ok=True)
        it.path.write_text("{}", encoding="utf-8")
    ds = tmp_path / "ds"
    for it in check_setup.dataset_items(ds):
        it.path.parent.mkdir(parents=True, exist_ok=True)
        it.path.write_text("x", encoding="utf-8")
    code = check_setup.main(["--no-load", "--repo", str(tmp_path), "--dataset-root", str(ds)])
    assert code == 0
    assert "MISSING" not in capsys.readouterr().out


def test_broken_model_is_reported(tmp_path) -> None:
    bad = tmp_path / "metrics.json"
    bad.write_text("not json", encoding="utf-8")
    item = check_setup.Item(bad, "metrics", "Drive", check_setup._json)
    problems = check_setup.check([item], load=True, repo=tmp_path)
    assert len(problems) == 1 and "does not load" in problems[0]
