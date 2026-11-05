# RallyLens

AI padel tactical assistant (FYP, Bahria University, BSCS).

You give it one fixed-camera video of a padel doubles match. It tracks the players and the ball, estimates poses, classifies shots, maps positions onto a top-down court, and produces per-player stats plus 3–5 tactical insights. The results are shown in a web dashboard.

Pipeline stages (in `pipeline/`): players → ball → pose → court → shots → rallies → tactics. Each stage reads the previous stage's JSON and writes its own.

## Setup (Windows, PowerShell)

Requires Python 3.11.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The default `torch` install runs on CPU only, which is fine because training runs on Kaggle/Colab.

## Commands

```powershell
ruff check . ; ruff format .                        # lint + format
pytest -q                                           # tests
python -m pipeline.run --video <path> --out <dir>   # run pipeline
```

`pipeline.run` currently runs players → pose → court and writes `overlay.mp4`, a top-down `court.mp4` and `heatmap_P<id>.png` per player. Useful options: `--start/--end` (frame range), `--stride N` (every Nth frame), `--stages players,pose,court,render`, and `--use-gt-ball` / `--use-gt-shots` to use PadelTracker100 ground truth while those stages are still stubs. It needs court corners for the video first: `python scripts/pick_corners.py --video <path>`.

The pipeline is frame-by-frame (`pipeline/sources.py` → stages → `pipeline/runner.py` → sinks), so it also runs live: `python -m pipeline.run --live <rtsp/http URL | webcam index | video file> --corners <corners.yaml> [--max-seconds 20]` runs players + court on the stream and prints the processing fps and dropped frames once per second. A video file passed to `--live` is played at its own fps, like a stream.

## GPU benchmark (Kaggle/Colab)

```bash
pip install -e . --no-deps
pip install ultralytics lap filterpy ijson pydantic pyyaml
python scripts/bench_gpu.py --video <video.mp4> --court <corners.yaml> --device cuda --strides 1,2,3 --batch 1,8
```

It runs players → pose → court through the pipeline runner (no dataset or ground truth needed; YOLO weights download by name), prints ms/frame per stage, total fps and peak GPU memory for each stride/batch, and saves `bench_results.json`.
