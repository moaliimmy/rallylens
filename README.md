# RallyLens

AI padel tactical assistant (FYP, Bahria University, BSCS).

You give it one fixed-camera video of a padel doubles match. It tracks the players and the ball, estimates poses, classifies shots, maps positions onto a top-down court, and produces per-player stats plus 3–5 tactical insights. The results are shown in a web dashboard.

Pipeline stages (in `pipeline/`): players → ball → pose → court → shots → rallies → tactics. Each stage reads the previous stage's JSON and writes its own.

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

```powershell
ruff check . ; ruff format .                        # lint + format
pytest -q                                           # tests
python -m pipeline.run --video <path> --out <dir>   # run pipeline
```

`pipeline.run` currently runs players → pose → court and writes `overlay.mp4`, a top-down `court.mp4` and `heatmap_P<id>.png` per player. Useful options: `--start/--end` (frame range), `--stride N` (every Nth frame), `--stages players,pose,court,render`, `--ball gt|yolo|tracknet` for the ball stage (detector + Kalman filter + hit/bounce events in ball.json; `--use-gt-ball` = `--ball gt`; YOLO weights `models/yolo11n_ball_best.pt`, TrackNet via `--ball-checkpoint`), and `--use-gt-shots` for ground-truth shots while that stage is a stub. `python scripts/eval_ball.py --run <out> --match FinalF_1` scores a `--ball yolo` run against ground truth (ball F1 with/without the Kalman filter, hits within ±3 frames, bounce/wall counts); `python scripts/diag_ball.py --run <out> --match FinalF_1 --csv out.csv` lists every event candidate with its features. It needs court corners for the video first: `python scripts/pick_corners.py --video <path>`. Videos (`overlay.mp4`, `court.mp4`) are written as H.264 (browser-playable) through the `ffmpeg` binary, which must be on PATH (Kaggle/Colab have it; the Docker image must install it); without it they fall back to mp4v, which browsers don't play.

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
