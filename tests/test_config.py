from pathlib import Path

import pytest

from pipeline.config import (
    DATASET_ROOT_ENV,
    REPO_ROOT,
    dataset_root,
    is_absolute,
    load_paths,
    path,
)


@pytest.fixture(autouse=True)
def no_env(monkeypatch) -> None:
    monkeypatch.delenv(DATASET_ROOT_ENV, raising=False)


def test_base_paths_only(tmp_path) -> None:
    (tmp_path / "paths.yaml").write_text("dataset_root: E:/data\nother: 1\n", encoding="utf-8")
    assert load_paths(tmp_path) == {"dataset_root": "E:/data", "other": 1}


def test_local_file_overrides(tmp_path) -> None:
    (tmp_path / "paths.yaml").write_text("dataset_root: E:/data\nother: 1\n", encoding="utf-8")
    (tmp_path / "paths.local.yaml").write_text("dataset_root: D:/mine\n", encoding="utf-8")
    assert load_paths(tmp_path) == {"dataset_root": "D:/mine", "other": 1}
    assert dataset_root(tmp_path) == Path("D:/mine")


def test_env_var_overrides_dataset_root(tmp_path, monkeypatch) -> None:
    (tmp_path / "paths.yaml").write_text("dataset_root: E:/data\nother: 1\n", encoding="utf-8")
    (tmp_path / "paths.local.yaml").write_text("dataset_root: D:/mine\n", encoding="utf-8")
    kaggle = "/kaggle/input/notebooks/aliujtfrh/pt100-data/pt100"
    monkeypatch.setenv(DATASET_ROOT_ENV, kaggle)
    assert load_paths(tmp_path) == {"dataset_root": kaggle, "other": 1}
    local = tmp_path / "pt100"  # absolute on any OS ("/kaggle/..." has no drive on Windows)
    monkeypatch.setenv(DATASET_ROOT_ENV, str(local))
    assert dataset_root(tmp_path) == local


@pytest.mark.parametrize("value", ["D:/mine", r"E:\datasets\pt100", "C:/x/y"])
def test_drive_paths_are_absolute_on_any_os(tmp_path, value) -> None:
    """A Windows drive path is never joined to the repo root, also on Linux (CI, Kaggle),
    where pathlib alone would call it relative."""
    (tmp_path / "paths.yaml").write_text(f"dataset_root: '{value}'\n", encoding="utf-8")
    assert is_absolute(value) and is_absolute(Path(value))  # str and Path (as path() uses)
    assert dataset_root(tmp_path) == Path(value)
    assert not str(dataset_root(tmp_path)).startswith(str(REPO_ROOT))


def test_relative_paths_resolve_against_the_repo(tmp_path) -> None:
    (tmp_path / "paths.yaml").write_text("weights_dir: models\n", encoding="utf-8")
    assert not is_absolute("models")
    assert path("weights_dir", tmp_path) == REPO_ROOT / "models"
