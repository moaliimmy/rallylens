"""Load path settings from configs/paths.yaml, overridden by configs/paths.local.yaml."""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def load_paths(config_dir: str | Path = CONFIG_DIR) -> dict[str, Any]:
    """Read paths.yaml, then let keys in paths.local.yaml (if it exists) replace them."""
    config_dir = Path(config_dir)
    paths = yaml.safe_load((config_dir / "paths.yaml").read_text(encoding="utf-8")) or {}
    local = config_dir / "paths.local.yaml"
    if local.exists():
        paths.update(yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    return paths


def dataset_root(config_dir: str | Path = CONFIG_DIR) -> Path:
    return Path(load_paths(config_dir)["dataset_root"])
