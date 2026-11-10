# RallyLens

FYP (Bahria University, BSCS). AI padel tactical assistant: one fixed-camera padel doubles video in → player/ball tracking, pose, shot types, top-down court positions, per-player stats and 3–5 tactical insights out, shown in a web dashboard.

Team: Muhammad Ali, Muhammad Zaviyar Choudhry. Supervisor: Dr. Asfia Bibi.
Dataset: PadelTracker100 (Zenodo, doi:10.5281/zenodo.14653705).

## Status
At the start of every session, read docs/STATUS.md. Before ending a work week, update it.
We work in alternating weeks (Ali, then Zaviyar), each on the whole project: take the next task from STATUS.md. Setup and the end-of-week checklist: docs/HANDOVER.md.

## Pipeline (each stage reads the previous stage's JSON, writes its own)
1. players/  – YOLO (Ultralytics) + ByteTrack → players.json (exactly 4 stable IDs)
2. ball/     – TrackNet-style heatmap model (3 stacked frames) + Kalman filter → ball.json
3. pose/     – YOLO-Pose (default) or ViTPose → pose.json
4. court/    – homography (cv2.findHomography) from 4 manually clicked court corners → court_coords.json; court = 20 m × 10 m
5. shots/    – classifier on keypoint + ball-motion windows; classes: forehand, backhand, smash, serve, dropshot, other → shots.json
6. rallies/  – rally segmentation from ball/shot signals → rallies.json
7. tactics/  – per-player stats + XGBoost/RandomForest + rule-based insights → report.json
`pipeline/run.py` runs all stages on one video. The JSON format is defined in docs/data_contract.md — follow it exactly.

## Modes
RallyLens supports offline (video file) and live (stream) analysis with one pipeline. Every stage implements the Stage interface (frame in, result out, own state), uses time in seconds not frame counts, and must work at variable frame rates. Heavy models run only when needed. Report ms/frame per stage.

## Repo layout
pipeline/ (Python package) · notebooks/ (Kaggle/Colab training only, import from pipeline/) · backend/ (FastAPI) · frontend/ (React + Vite + Recharts) · tests/ (pytest, tiny sample clip in tests/data/) · docker/ · .github/workflows/ · configs/ (YAML per model) · docs/

## Rules
- Python 3.11 for development (3.13 supported for Kaggle/cloud), type hints, ruff for lint/format, pytest for tests.
- No logic only in notebooks. Notebooks call pipeline/ code.
- Never commit videos, frames or model weights (.pt). Paths come from configs/, not hard-coded.
- Training runs on Kaggle/Colab GPUs, not locally. Log every run to Weights & Biases.
- Every model gets a simple baseline before the complex version.
- Dataset split is by match/rally, never by random frame. Don't touch the test split until final evaluation.
- Keep changes small and explain what you changed. Ask before adding new heavy dependencies.
- Always create new branches from an up-to-date main (git checkout main && git pull first).

## Commands
- Lint: `ruff check . && ruff format .`
- Test: `pytest -q`
- Run pipeline: `python -m pipeline.run --video <path> --out <dir>`
- App: `docker compose -f docker/docker-compose.yml up`
