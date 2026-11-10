# RallyLens handover

For: Muhammad Zaviyar Choudhry, setting up RallyLens on a new Windows machine and taking over the backend / dashboard side. Written 2026-11 by Muhammad Ali.

## What RallyLens is

Our BSCS final-year project at Bahria University (supervisor: Dr. Asfia Bibi): an AI tactical assistant for padel.

- **Input:** one video of a padel doubles match from a fixed camera.
- **Output:**
  - who is where (player tracking with stable identities), their poses and the ball;
  - every shot (hit time, hitter, type);
  - positions on a top-down 20 m × 10 m court;
  - later: rallies, per-player stats and 3–5 tactical insights.
- **Where the results go:** a web dashboard.
- **Modes:** the same pipeline runs offline on a video file and live on a stream.

Data: PadelTracker100, two professional matches with ball, pose and shot labels (Zenodo record [14653706](https://zenodo.org/records/14653706), DOI 10.5281/zenodo.14653705 for all versions). Details are in [dataset.md](dataset.md).

## Setup

1. **Git:** `winget install --id Git.Git -e`. Then `git config --global user.name "..."` and `user.email`.
2. **Python 3.11:** `winget install --id Python.Python.3.11 -e`, or the 64-bit installer from python.org with "py launcher" ticked. `setup.ps1` checks this and explains it again if it's missing.
3. **VS Code:** `winget install --id Microsoft.VisualStudioCode -e`, with the Python and Ruff extensions.
4. **Claude Code:** install the VS Code extension "Claude Code" (or `npm install -g @anthropic-ai/claude-code`) and sign in. The repo's `CLAUDE.md` gives it the project rules.
5. **Clone:** you need collaborator access to `moaliimmy/rallylens` (Ali adds you).
   ```powershell
   git clone https://github.com/moaliimmy/rallylens.git
   cd rallylens
   ```
6. **Copy the Google Drive folders.** The shared folder **RallyLens** mirrors the repo. These files are never in Git; `models/` and `data/` are gitignored.

   | From Google Drive | To the repo |
   |---|---|
   | `RallyLens/models/yolo11n.pt` | `models/yolo11n.pt` (player detector) |
   | `RallyLens/models/yolo11n-pose.pt` | `models/yolo11n-pose.pt` (pose) |
   | `RallyLens/models/yolo11n_ball_best.pt` | `models/yolo11n_ball_best.pt` (our ball detector) |
   | `RallyLens/models/shots/shots_v2/` | `models/shots/shots_v2/`: `model_xgb.joblib`, `model_rf.joblib`, `model_gru.joblib`, `metrics.json` |
   | `RallyLens/data/run/finalf_0_17021/` | `data/run/finalf_0_17021/`: `players.json`, `pose.json`, `ball.json`, `court_coords.json`, `ball_detections.json` |
   | `RallyLens/data/run/finalm_0_17021/` | `data/run/finalm_0_17021/`: the same 5 files |

7. **Dataset:** download `padel-data-labels.zip` (6.8 GB) from Zenodo record 14653706 and unzip it anywhere outside the repo, e.g. `D:\datasets\PadelTracker100`. That folder must contain `2022_BCN_FinalF_1.mp4`, `2022_BCN_FinalM_1.mp4`, `2022_BCN_FinalF_1_sample.mp4` and `labels\` (6 label files).
8. **Run the setup script** from the repo root:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```
   It does the following:
   - checks Python 3.11;
   - creates `.venv` and installs the project with its dev tools (the first time takes 10–20 minutes and about 2 GB);
   - asks for your dataset folder and writes `configs/paths.local.yaml`;
   - checks and loads every model and run file from step 6;
   - runs the fast tests;
   - runs the sample clip through the whole pipeline.

   It ends with **ALL GOOD** or a list of exactly what is missing and where to get it. You can rerun it any time (`-SkipInstall` skips pip; `-SkipTests` skips the last two steps).

   After that, in each new terminal: `.venv\Scripts\Activate.ps1`.

**Optional:** install ffmpeg with `winget install --id Gyan.FFmpeg -e`. Without it, `overlay.mp4` and `court.mp4` are written in a codec browsers can't play, which matters for the dashboard.

## Repo layout

| Folder | What's in it |
|---|---|
| `pipeline/` | The Python package; every stage lives here (see below). |
| `configs/` | YAML per stage (`players`, `pose`, `ball`, `shots`, `cuts`, `identity`), `paths.yaml` (+ your gitignored `paths.local.yaml`), `splits.yaml` (train/val/test blocks), `court/` (court corners per video). |
| `scripts/` | Command-line tools: evaluation (`eval_*.py`), diagnostics, GT conversion, frame extraction, `pick_corners.py`, `bench_gpu.py`, `check_setup.py`. |
| `tests/` | pytest; `tests/data/` has a 5 s sample clip, its labels and golden outputs. |
| `docs/` | `data_contract.md` (the JSON format), `dataset.md`, `benchmarks/`, `polish_later.md` (known issues), this file. |
| `backend/`, `frontend/`, `docker/` | Empty, and yours: FastAPI, React + Vite + Recharts, Docker. |
| `notebooks/` | Kaggle/Colab notebooks (training only; all logic stays in `pipeline/`). Empty so far: the Kaggle notebooks below live on Kaggle. |
| `.github/workflows/ci.yml` | CI: ruff + pytest on Python 3.11 and 3.13 for every PR. |
| `models/`, `data/` (gitignored) | Weights, trained models, pipeline runs, caches. Shared through Google Drive. |

## Pipeline

`python -m pipeline.run --video <mp4> --out <dir> --ball yolo --shots model` runs everything that exists so far. Each stage implements the `Stage` interface in `pipeline/stage.py`: frame in, result out, with its own state. Time is always in seconds, so any frame rate or stride works. `pipeline/runner.py` feeds the frames through the stages, and a JSON sink writes the contract files. The same stages run live with `--live <stream>`.

| # | Stage | Code | Writes | Status |
|---|---|---|---|---|
| 0 | Scene cuts | `pipeline/cuts.py` | (in the run stats) | done |
| 1 | Players | `pipeline/players/` | `players.json` | done: YOLO11n + ByteTrack; exactly 4 stable identities (team + drive/revés role), bystanders rejected |
| 2 | Pose | `pipeline/pose/` | `pose.json` | done: YOLO11n-pose on player crops |
| 3 | Ball | `pipeline/ball/` | `ball.json` (+ `ball_detections.json`) | done: YOLO ball detector + time-based Kalman filter; hit / bounce / wall events. A TrackNet model is also implemented. |
| 4 | Court | `pipeline/court/` | `court_coords.json` | done: homography from 4 clicked corners (`scripts/pick_corners.py`); players and ball in metres; top-down `court.mp4`, heatmaps |
| 5 | Shots | `pipeline/shots/` | `shots.json` | done: high-recall hit candidates, then pose/ball features, then an XGBoost classifier (forehand, backhand, smash, serve, other); serve and dropshot rules |
| 6 | Rallies | `pipeline/rallies/` | `rallies.json` | **not started** |
| 7 | Tactics | `pipeline/tactics/` | `report.json` | **not started** |

Ground truth: `pipeline/data/padeltracker.py` converts the dataset labels into the same contract files, so the GT and our output can be compared (and the dashboard can show either).

### The data contract: the interface between us

[data_contract.md](data_contract.md) defines every JSON file: `players.json`, `ball.json`, `pose.json`, `court_coords.json`, `shots.json`, `rallies.json`, `report.json`. The pydantic models in `pipeline/schemas.py` are the source of truth (`Model.load(path)`, `model.save(path)`, `validate_match(dir)`), and the backend should import them rather than redefine them.

The key points:
- **Every file has a header:** `schema_version` (currently 1.3) and `video`.
- **Frame numbers** are absolute video frames.
- **Coordinates** are pixels, except `court_coords.json`, which uses metres (court 10 × 20).
- **Missing values** are `null`.
- **`player_id` 1–4 is a fixed identity:** 1 and 2 = team A drive and revés, 3 and 4 = team B.

Any contract change goes into the doc and `schemas.py` in the same PR, and we both agree to it first.

## Current results

Unless a row says otherwise, numbers are on the **validation** block (frames 14,034–17,021 of each match) of our own pipeline's output. Players and pose were measured on the sample clip (FinalF frames 0–406). The test block (17,112–20,099) is untouched.

| Part | Result | Notes |
|---|---|---|
| Speed (players + pose + court) | 25 fps on a Kaggle T4, 3.6 fps on a laptop CPU | [benchmarks](benchmarks/README.md) |
| Speed (full: + ball) | 14.3 fps on a T4: players 19.5, pose 16.0, ball 27.2 ms/frame | 17,022 frames in about 20 minutes per match |
| Scene cuts | precision 1.000, recall 1.000 | FinalF 0–15,000 |
| Ball detector (YOLO11n, 1280 px) | F1 0.965 within 4 px (at 512×288), false alarms 0.047 | 14 ms/frame on a T4 |
| Ball track (+ Kalman) | recall 0.989 / 0.991, false-alarm rate 0.053 / 0.046 | FinalF / FinalM |
| Hits from the ball track | F1 0.746 on both matches (FinalM: P 0.769, R 0.725) | within ±3 frames |
| Shots (XGBoost, `shots_v2`) | macro-F1 0.576 (±3) / 0.584 (±6); hits P 0.767, R 0.723, F1 0.744 (±3) and F1 0.812 (±6); shot-type accuracy on matched hits 0.828 | 137 val shots, so per-class numbers are noisy. Weak classes: `other` (F1 about 0.1) and serves (8 in val). RF 0.526, GRU 0.506 macro-F1 |
| Candidate recall ceiling | 0.949 (±3) / 0.985 (±6) | share of GT shots the classifier can possibly find |
| Dropshot rule | 1 of the 2 GT dropshots that have a candidate | only 5 dropshots in the labels |
| Players (yolo11n), sample clip | recall 0.999 at IoU 0.3; AP@0.5 0.80 (near 0.89, far 0.67); yolo11s AP@0.5 0.84; 4 players in 100% of frames | sample clip, FinalF frames 0–406, `scripts/eval_players.py`. GT boxes are about 20% tighter than YOLO's, which lowers the IoU-0.5 scores |
| Pose (yolo11n-pose), sample clip | PCK@0.2 0.90 (near 0.85, far 0.95) | sample clip, FinalF frames 0–406, `scripts/eval_pose.py`. Near players score lower because of the face keypoints |

Full shot metrics, per class and at both tolerances, are in `models/shots/shots_v2/metrics.json` and the README.

## Kaggle notebooks

Training and full-match runs happen on Kaggle GPUs (T4), never locally. Every notebook clones the repo with a GitHub token, uses code from `pipeline/` only, and logs to Weights & Biases.

| Notebook | What it does | Output used by |
|---|---|---|
| `pt100-data` | The full PadelTracker100 dataset (videos + labels) as a Kaggle input (`/kaggle/input/.../pt100-data/pt100`) | every notebook below |
| `pt100-frames` | Frame extraction for ball training: `scripts/extract_frames.py` (512×288 frames, `frames512`) and `scripts/make_yolo_ball_dataset.py` (YOLO ball dataset, `yolo_ball`) | `ball-tracknet`, `ball-yolo` |
| `rallylens-gpu-benchmark` | GPU speed test of players → pose → court per stride / batch (`scripts/bench_gpu.py`) | `docs/benchmarks/` |
| `ball-yolo` | Trains the YOLO11n ball detector (`yolo detect train`) and scores it with our metrics (`pipeline.ball.yolo_eval`) | `models/yolo11n_ball_best.pt` |
| `ball-tracknet` | Trains the TrackNet ball model (`pipeline.ball.train`, auto epochs, resumable) and evaluates it | comparison with YOLO |
| `ball-stage-eval` | Runs the ball stage (`pipeline.run --ball yolo`: detector + Kalman filter + events) and scores it against GT with `scripts/eval_ball.py` | ball-stage results |
| `ball-hits-runs` | `pipeline.run --ball yolo` on the val ranges of both matches | hit-detection tuning (`scripts/diag_ball.py`, `scripts/eval_ball.py`) |
| `shots-runs` | `pipeline.run --ball yolo --stages players,pose,court` on frames 0–17,021 of both matches | `data/run/finalf_0_17021`, `data/run/finalm_0_17021` |
| `shots-train` | `pipeline.shots.train`: builds the shot dataset and trains RF / XGBoost / GRU with pinned scikit-learn / xgboost | `models/shots/shots_v2/` |

The notebooks live on Ali's Kaggle account (`aliujtfrh`). Ask him to share them, together with the `pt100-data` input and the run outputs, then copy them into your account. Use **your own** secrets (Kaggle: Add-ons → Secrets):
- `GH_TOKEN`: a GitHub fine-grained token with read access to `moaliimmy/rallylens` contents. The notebooks clone with it and then strip it from the remote URL. Never print it.
- `WANDB_API_KEY`: your W&B key. Ask Ali to invite you to the `rallylens` W&B project so runs land in the same place.

## Workflow rules

- **Branches:** always branch from an up-to-date main: `git checkout main && git pull`, then `git switch -c feat/...` (or `fix/...`, `chore/...`).
- **No direct pushes to main:** everything goes through a pull request.
- **CI must be green** (ruff + pytest on 3.11 and 3.13) before merging. Locally: `ruff check . && ruff format .` and `pytest -q`.
- **We review each other's PRs.** The author doesn't merge without the other's review.
- **Never commit data, frames, videos or weights** (`.pt`, `.joblib`, `data/`, `models/`). Paths come from `configs/`, never hard-coded.
- **Never touch the test split** (frames 17,112–20,099) until the final evaluation. Splits are by time block / match, never random frames.
- **Every model gets a simple baseline** before the complex version. Training runs on Kaggle/Colab, logged to W&B.
- **Keep PRs small** and explain what changed and why. Ask before adding heavy dependencies.

## Who does what

| | Ali | Zaviyar |
|---|---|---|
| Area | ML pipeline: rallies, tactics, models, evaluation | FastAPI backend, React dashboard, Docker, deployment, live mode |
| Produces | the contract JSON files (`pipeline/`) | an API and a UI that read them (`backend/`, `frontend/`, `docker/`) |

**The JSON data contract is the interface between us.** The backend reads the files of one output folder through `pipeline/schemas.py` and serves them; the dashboard never depends on pipeline internals. You can build the whole UI now against the existing outputs: run `setup.ps1`, then use `data/setup_check/`, or GT files from `scripts/convert_gt.py`. `rallies.json` and `report.json` are already specified in the contract, so you can mock them before they exist.

## What's next

**Ali (pipeline):**
- **Rallies stage** (`rallies.json`): segment rallies from ball / shot / cut signals, with outcome and winner where possible.
- **Tactics stage** (`report.json`): per-player stats (shot mix, positions, distance, net time) and 3–5 rule-based + XGBoost/RF insights with evidence rallies.
- **Shot classifier:** the `other` class, serves, and fewer duplicate candidates.
- **Players / pose on more than the sample clip:** identity hand-labels for IDF1 / ID switches, PCK on body joints only; then work through [polish_later.md](polish_later.md).
- **Final evaluation on the test split, once,** at the end.

**Zaviyar (app):**
- **FastAPI:** upload or select a video, run or load a pipeline output, serve the contract files and videos.
- **React + Vite + Recharts dashboard:**
  - overlay video;
  - top-down court with player and ball positions;
  - shot timeline;
  - per-player stats;
  - insights.
- **Docker:** `docker/docker-compose.yml` with the backend, frontend and an ffmpeg-enabled pipeline image (CPU; GPU optional).
- **Live mode in the app,** using `pipeline.run --live` (players + court today), and deployment.
