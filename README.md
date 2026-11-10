# RallyLens

AI padel tactical assistant (FYP, Bahria University, BSCS).

You give it one fixed-camera video of a padel doubles match. It tracks the players and the ball, estimates poses, classifies shots, maps positions onto a top-down court, and produces per-player stats plus 3–5 tactical insights. The results are shown in a web dashboard.

Pipeline stages (in `pipeline/`): players → ball → pose → court → shots → rallies → tactics. Each stage reads the previous stage's JSON and writes its own.

**New to the project?** Start with [docs/HANDOVER.md](docs/HANDOVER.md): setup on a new Windows machine (`setup.ps1` installs everything and checks it), the repo and pipeline, current results, Kaggle notebooks, workflow rules and the end-of-week checklist. The current state and the ordered task list are in [docs/STATUS.md](docs/STATUS.md).

## Setup (Windows, PowerShell)

Requires Python 3.11–3.13 (we develop on 3.11; Kaggle notebooks run 3.13).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The default `torch` install runs on CPU only, which is fine because training runs on Kaggle/Colab.

### Dataset location

`dataset_root` (the PadelTracker100 folder) comes from `configs/paths.yaml`. To use your own path, copy it to `configs/paths.local.yaml` (gitignored) and edit it there. The environment variable `RALLYLENS_DATASET_ROOT` overrides both, which is the easiest way on Kaggle/Colab:

```bash
export RALLYLENS_DATASET_ROOT=/kaggle/input/notebooks/aliujtfrh/pt100-data/pt100   # shell
```

```python
# in a notebook, before importing pipeline code
import os

os.environ["RALLYLENS_DATASET_ROOT"] = "/kaggle/input/notebooks/aliujtfrh/pt100-data/pt100"
```

## Commands

CI (`.github/workflows/ci.yml`) runs ruff and pytest on Python 3.11 and 3.13 for every pull request; tests marked `weights` (model weights) or `data` (full dataset) are deselected there: `pytest -m "not weights and not data"`.


```powershell
ruff check . ; ruff format .                        # lint + format
pytest -q                                           # tests
python -m pipeline.run --video <path> --out <dir>   # run pipeline
```

`pipeline.run` currently runs players → pose → court and writes `overlay.mp4`, a top-down `court.mp4` and `heatmap_P<id>.png` per player. Useful options: `--start/--end` (frame range), `--stride N` (every Nth frame), `--stages players,pose,court,render`, `--ball gt|yolo|tracknet` for the ball stage (detector + Kalman filter + hit/bounce events in ball.json; `--use-gt-ball` = `--ball gt`; YOLO weights `models/yolo11n_ball_best.pt`, TrackNet via `--ball-checkpoint`), `--shots model` to classify shots with a trained model (needs `--ball` and pose; model from `configs/shots.yaml` `stage.model` or `--shots-model`), and `--use-gt-shots` for ground-truth shots. `python scripts/eval_ball.py --run <out> --match FinalF_1` scores a `--ball yolo` run against ground truth (ball F1 with/without the Kalman filter, hits within ±3 frames, bounce/wall counts); `python scripts/diag_ball.py --run <out> --match FinalF_1 --csv out.csv` lists every event candidate with its features. It needs court corners for the video first: `python scripts/pick_corners.py --video <path>`. Videos (`overlay.mp4`, `court.mp4`) are written as H.264 (browser-playable) through the `ffmpeg` binary, which must be on PATH (Kaggle/Colab have it; the Docker image must install it); without it they fall back to mp4v, which browsers don't play.

The pipeline is frame-by-frame (`pipeline/sources.py` → stages → `pipeline/runner.py` → sinks), so it also runs live: `python -m pipeline.run --live <rtsp/http URL | webcam index | video file> --corners <corners.yaml> [--max-seconds 20]` runs players + court on the stream and prints the processing fps and dropped frames once per second. A video file passed to `--live` is played at its own fps, like a stream.

## GPU benchmark (Kaggle/Colab)

In a Kaggle or Colab notebook with a GPU (Kaggle runs Python 3.13, which is supported), with the match video and its court corners file added as a dataset:

```bash
git clone https://github.com/moaliimmy/rallylens.git && cd rallylens
pip install -e . --no-deps   # torch, OpenCV etc. are already installed there
pip install ultralytics lap filterpy ijson pydantic pyyaml
python scripts/bench_gpu.py --video <video.mp4> --court <corners.yaml> --device cuda --strides 1,2,3 --batch 1,8
```

It runs players → pose → court through the pipeline runner (no dataset_root, ground truth or `configs/paths.local.yaml` needed; YOLO weights download by name) over the whole video, or `--start/--end`. It prints ms/frame per stage, total fps and peak GPU memory for each stride/batch, and saves `bench_results.json`. Results and full-match time estimates are in [docs/benchmarks/](docs/benchmarks/README.md).

## Ball model (Kaggle/Colab)

TrackNetV2-style heatmap model (`pipeline/ball/`): 3 consecutive frames in, a heatmap for the last frame out (causal, so it also runs live). Settings in `configs/ball.yaml`; splits from `configs/splits.yaml` (the test split is refused until final evaluation).

```bash
export RALLYLENS_DATASET_ROOT=/kaggle/input/notebooks/aliujtfrh/pt100-data/pt100
# 1. Frames (512x288 JPEGs) + labels.csv per match; resumable, rerun after an interruption
python scripts/extract_frames.py --match FinalF_1 --out /kaggle/working/ball_frames
python scripts/extract_frames.py --match FinalM_1 --out /kaggle/working/ball_frames
# 2. Train (W&B logging if WANDB_API_KEY is set). Epochs "auto": timed after 200 iterations
#    to fit --target-hours. Every epoch: <out>/last.pt + <out>/best.pt (best val F1@4px).
#    --time-limit-hours stops cleanly; --resume <previous out>/last.pt continues the run.
python -m pipeline.ball.train --frames-dir /kaggle/working/ball_frames --out /kaggle/working/tracknet --device cuda --target-hours 8 --time-limit-hours 11
# 3. Evaluate: P/R/F1 at 4 and 8 px (512x288), visible vs no-ball frames, ms/frame
python -m pipeline.ball.evaluate --checkpoint /kaggle/working/tracknet/best.pt --frames-dir /kaggle/working/ball_frames --device cuda
```

Baseline: `python scripts/make_yolo_ball_dataset.py --out /kaggle/working/yolo_ball`, then `yolo detect train data=/kaggle/working/yolo_ball/dataset.yaml model=yolo11n.pt imgsz=1280`. Score it on exactly TrackNet's val frames and metrics (centres scaled to 512x288): `python -m pipeline.ball.yolo_eval --weights <run>/weights/best.pt --frames-dir /kaggle/working/ball_frames --device 0`.

## Shot classifier

`pipeline/shots/` turns ball-hit candidates into `shots.json`. The ball-event detector runs in high-recall mode to propose candidates. Each one gets features: the hitter's 17 keypoints normalised to the body, with far players mirrored, plus the ball relative to the hitter and court/timing features, over -0.5 s..+0.3 s resampled by time. A classifier then labels it forehand / backhand / smash / serve / other / none.

Two rules run on top of the classifier (`configs/shots.yaml`):
- **Serve rule:** at each rally start, the most serve-like candidate whose hitter stands within 3.5 m of their back wall becomes the serve, and any other predicted serve is demoted. Servers stand behind the service line: train GT serves are 1.7–3.2 m from the wall and none within 1 m.
- **Dropshot rule:** a slow ball landing within 3 m of the net becomes a dropshot.

Training data comes from pipeline runs (`python -m pipeline.run --ball yolo --stages players,pose,court --start 0 --end 17021`, one per match). Labels come from PadelTracker100 shots within ±3 frames. Splits are the time blocks of `configs/splits.yaml`, and the test block is refused.

```
pip install -e ".[train]"   # pinned scikit-learn / xgboost, for reproducible numbers
python -m pipeline.shots.train --runs data/run/finalf_0_17021,data/run/finalm_0_17021 --models rf,xgb,gru
```

This writes `models/shots/<run>/model_<kind>.joblib`, `confusion_<kind>.png` and `metrics.json`. Every hit/shot metric is reported at ±3 and ±6 frames:
- candidate recall ceiling;
- per-candidate P/R/F1 and macro-F1;
- end-to-end hit P/R/F1 and per-type P/R/F1;
- type accuracy;
- serve P/R before and after the serve rule, on val and on train out-of-fold;
- dropshot rule.

Runs are logged to W&B when `WANDB_API_KEY` is set.

**Reproducibility.** Every model uses `train.seed`. XGBoost runs with a fixed thread count, since its trees change with it. The GRU runs on CPU with deterministic kernels and fixed threads. `metrics.json` records Python, library versions, the machine and a SHA-256 fingerprint of the dataset arrays. Two machines give the same numbers when the fingerprints match and the pinned versions (`train.pins`) are installed; the script warns otherwise. The tree models' seed spread (`seed_runs`) shows how much of any difference is just the seed: about ±0.01 macro-F1.

**Val results** (local run of `shots_v2`; 137 GT shots, 8 serves, so per-class numbers are noisy):

| model | macro-F1 ±3 / ±6 | hit P / R / F1 ±3 | hit P / R / F1 ±6 | type acc ±3 / ±6 | serve F1 ±3 / ±6 |
|---|---|---|---|---|---|
| rf | 0.526 / 0.533 | 0.644 / 0.766 / 0.700 | 0.736 / 0.876 / 0.800 | 0.800 / 0.783 | 0.500 / 0.625 |
| **xgb** | **0.582 / 0.590** | **0.764 / 0.708 / 0.735** | **0.835 / 0.774 / 0.803** | **0.866 / 0.868** | 0.533 / 0.667 |
| gru | 0.506 / 0.510 | 0.651 / 0.693 / 0.671 | 0.733 / 0.781 / 0.756 | 0.800 / 0.785 | 0.500 / 0.625 |

Candidate recall ceiling: 0.949 at ±3 and 0.985 at ±6 frames.
