from pathlib import Path

from pipeline.config import dataset_root, load_paths


def test_base_paths_only(tmp_path) -> None:
    (tmp_path / "paths.yaml").write_text("dataset_root: E:/data\nother: 1\n", encoding="utf-8")
    assert load_paths(tmp_path) == {"dataset_root": "E:/data", "other": 1}


def test_local_file_overrides(tmp_path) -> None:
    (tmp_path / "paths.yaml").write_text("dataset_root: E:/data\nother: 1\n", encoding="utf-8")
    (tmp_path / "paths.local.yaml").write_text("dataset_root: D:/mine\n", encoding="utf-8")
    assert load_paths(tmp_path) == {"dataset_root": "D:/mine", "other": 1}
    assert dataset_root(tmp_path) == Path("D:/mine")
