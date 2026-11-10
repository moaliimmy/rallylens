"""Check that a machine has everything RallyLens needs (used by setup.ps1).

    python scripts/check_setup.py [--no-load] [--dataset-root DIR]

Checks, and prints one line per item (OK / MISSING / BROKEN) with where a missing file
comes from:
- models/: the weights and trained models (shared Google Drive folder RallyLens/models);
  each one is also loaded (YOLO, ShotModel, JSON) unless --no-load.
- data/run/finalf_0_17021 and data/run/finalm_0_17021: the pipeline runs the shot
  classifier is trained on (Drive RallyLens/data/run); their JSON files are validated
  against the data contract unless --no-load.
- the PadelTracker100 dataset folder (dataset_root from configs/paths*.yaml or
  RALLYLENS_DATASET_ROOT, or --dataset-root): videos and label files.
Exit code 0 when everything is there, 1 otherwise.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pipeline import config

DRIVE = "Google Drive folder RallyLens"
RUNS = ("finalf_0_17021", "finalm_0_17021")
RUN_FILES = ("players.json", "pose.json", "ball.json", "court_coords.json", "ball_detections.json")
DATASET_FILES = (
    "2022_BCN_FinalF_1.mp4",
    "2022_BCN_FinalM_1.mp4",
    "2022_BCN_FinalF_1_sample.mp4",
    "labels/2022_BCN_FinalF_1_ball.json",
    "labels/2022_BCN_FinalM_1_ball.json",
    "labels/2022_BCN_FinalF_1_pose.json",
    "labels/2022_BCN_FinalM_1_pose.json",
    "labels/2022_BCN_FinalF_1_shots.csv",
    "labels/2022_BCN_FinalM_1_shots.csv",
)


@dataclass
class Item:
    path: Path  # where it must be
    what: str
    source: str  # where to get it
    load: Callable[[Path], str] | None = None  # returns a short description, raises if broken


def _yolo(expect: str | None = None) -> Callable[[Path], str]:
    def load(p: Path) -> str:
        from ultralytics import YOLO

        names = YOLO(str(p)).names
        if expect is not None and expect not in names.values():
            raise ValueError(f"class {expect!r} not in {names}")
        return f"{len(names)} classes"

    return load


def _shot_model(p: Path) -> str:
    from pipeline.shots.models import ShotModel

    return f"{ShotModel.load(p).kind} shot classifier"


def _json(p: Path) -> str:
    json.loads(p.read_text(encoding="utf-8"))
    return "valid JSON"


def model_items(models: Path) -> list[Item]:
    shots = models / "shots" / "shots_v2"
    src = f"{DRIVE}/models"
    return [
        Item(models / "yolo11n.pt", "player detector (YOLO11n)", src, _yolo("person")),
        Item(models / "yolo11n-pose.pt", "pose model (YOLO11n-pose)", src, _yolo("person")),
        Item(models / "yolo11n_ball_best.pt", "ball detector (our YOLO)", src, _yolo("ball")),
        Item(
            shots / "model_xgb.joblib",
            "shot classifier used by --shots model",
            f"{src}/shots/shots_v2",
            _shot_model,
        ),  # noqa: E501
        Item(
            shots / "model_rf.joblib",
            "shot classifier (random forest)",
            f"{src}/shots/shots_v2",
            _shot_model,
        ),  # noqa: E501
        Item(
            shots / "model_gru.joblib",
            "shot classifier (GRU)",
            f"{src}/shots/shots_v2",
            _shot_model,
        ),  # noqa: E501
        Item(shots / "metrics.json", "shots_v2 val metrics", f"{src}/shots/shots_v2", _json),
    ]


def run_items(run_root: Path) -> list[Item]:
    return [
        Item(run_root / run / name, f"pipeline run {run}", f"{DRIVE}/data/run/{run}")
        for run in RUNS
        for name in RUN_FILES
    ]


def dataset_items(root: Path) -> list[Item]:
    src = "Zenodo record 14653706 (padel-data-labels.zip)"
    return [Item(root / f, "PadelTracker100", src) for f in DATASET_FILES]


def check(items: list[Item], load: bool, repo: Path) -> list[str]:
    """Print a line per item; return the problems."""
    problems = []
    for it in items:
        try:
            shown = it.path.relative_to(repo)
        except ValueError:
            shown = it.path
        if not it.path.exists():
            print(f"  MISSING  {shown}  ({it.what}; from {it.source})")
            problems.append(f"{shown} is missing ({it.what}) - copy it from {it.source}")
            continue
        note = ""
        if load and it.load is not None:
            try:
                note = it.load(it.path)
            except Exception as e:  # noqa: BLE001 - report any load failure
                print(f"  BROKEN   {shown}  ({type(e).__name__}: {e})")
                problems.append(f"{shown} does not load ({type(e).__name__}: {e})")
                continue
        print(f"  OK       {shown}" + (f"  ({note})" if note else ""))
    return problems


def check_runs_load(run_root: Path) -> list[str]:
    """Validate each complete run folder against the data contract."""
    from pipeline.schemas import validate_match

    problems = []
    for run in RUNS:
        d = run_root / run
        if all((d / f).exists() for f in RUN_FILES):
            try:
                files = validate_match(d)
                json.loads((d / "ball_detections.json").read_text(encoding="utf-8"))
                n = files["players.json"].video.n_frames
                print(f"  OK       data/run/{run}: contract files valid, {n} frames")
            except Exception as e:  # noqa: BLE001
                print(f"  BROKEN   data/run/{run} ({type(e).__name__}: {str(e)[:200]})")
                problems.append(f"data/run/{run} fails validation - copy it again from {DRIVE}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-load", action="store_true", help="Only check that files exist.")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--repo", type=Path, default=config.REPO_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    repo = args.repo
    load = not args.no_load
    models = config.path("weights_dir") if repo == config.REPO_ROOT else repo / "models"
    problems: list[str] = []

    print("Models (models/)")
    problems += check(model_items(models), load, repo)
    print("Pipeline runs (data/run/)")
    run_root = repo / "data" / "run"
    problems += check(run_items(run_root), False, repo)
    if load:
        problems += check_runs_load(run_root)
    root = args.dataset_root or config.dataset_root()
    print(f"Dataset ({root})")
    problems += check(dataset_items(root), False, repo)

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nAll files present" + (" and loading." if load else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
