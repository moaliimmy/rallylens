"""Load settings from configs/: paths.yaml (overridden by paths.local.yaml) and per-stage YAMLs.

The environment variable RALLYLENS_DATASET_ROOT, if set, overrides dataset_root from both
files (e.g. on Kaggle, where the dataset is mounted under /kaggle/input/...).
"""

import os
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT_ENV = "RALLYLENS_DATASET_ROOT"
CONFIG_DIR = REPO_ROOT / "configs"


def load_paths(config_dir: str | Path = CONFIG_DIR) -> dict[str, Any]:
    """Read paths.yaml, then let keys in paths.local.yaml (if it exists) replace them, then
    RALLYLENS_DATASET_ROOT (if set) replace dataset_root."""
    config_dir = Path(config_dir)
    paths = yaml.safe_load((config_dir / "paths.yaml").read_text(encoding="utf-8")) or {}
    local = config_dir / "paths.local.yaml"
    if local.exists():
        paths.update(yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    if os.environ.get(DATASET_ROOT_ENV):
        paths["dataset_root"] = os.environ[DATASET_ROOT_ENV]
    return paths


def is_absolute(p: str | Path) -> bool:
    """Absolute on this OS, or a Windows drive path (E:/data, D:\\x) on any OS: paths.yaml
    is shared between Windows laptops and Linux (Kaggle, CI), and a drive path is never
    meant relative to the repo. Uses str(p): on Linux with Python 3.11,
    PureWindowsPath(PosixPath("D:/x")) loses the drive (3.13 keeps it)."""
    return Path(p).is_absolute() or PureWindowsPath(str(p)).is_absolute()


def path(key: str, config_dir: str | Path = CONFIG_DIR) -> Path:
    """A path from paths.yaml; relative paths are resolved against the repo root."""
    p = Path(load_paths(config_dir)[key])
    return p if is_absolute(p) else REPO_ROOT / p


def dataset_root(config_dir: str | Path = CONFIG_DIR) -> Path:
    return path("dataset_root", config_dir)


def load_config(name: str, config_dir: str | Path = CONFIG_DIR) -> dict[str, Any]:
    """Read configs/<name>.yaml, e.g. load_config("players")."""
    return yaml.safe_load((Path(config_dir) / f"{name}.yaml").read_text(encoding="utf-8"))
