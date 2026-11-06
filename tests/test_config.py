from pathlib import Path

import pytest

from pipeline.config import DATASET_ROOT_ENV, dataset_root, load_paths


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
