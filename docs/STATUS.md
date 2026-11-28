# RallyLens status

Read this at the start of every session. Update it before ending a work week (see the end-of-week checklist in [HANDOVER.md](HANDOVER.md)). We work in alternating weeks, each on the whole project: whoever's week it is takes the top task from **Next**.

Last updated: 2026-11-28 (main at PR #25; handover from Zaviyar to Ali).

## Done

Phases 1–6 are done. Numbers are in [HANDOVER.md](HANDOVER.md#current-results).

**Phase 1: data foundations**
- #1 Data contract and pydantic schemas (`docs/data_contract.md`, `pipeline/schemas.py`)
- #2 Dataset notes, shared paths config
- #3 GT loader: PadelTracker100 labels to contract files

**Phase 2: players, pipeline structure, speed**
- #4 Players baseline: YOLO11n + ByteTrack
- #5 Thin slice: players → pose → court, overlay and top-down court
- #7 Fixed player IDs: side/end margins, held boxes, re-association, cuts
- #8 Frame-by-frame pipeline (Stage interface, runner, sinks; offline and live)
- #9 Modes section in CLAUDE.md
- #10 Time-based tracker and ID rules (any frame rate or stride)
- #11 GPU benchmark script, batched stage processing
- #12 Benchmark results, Python 3.13 allowed
- #13 CLAUDE.md: Python 3.11 for development, 3.13 for Kaggle
- #14 Image-based scene cuts; team/role player identities
- #15 Still bystanders at the court edge rejected; `RALLYLENS_DATASET_ROOT`

**Phase 3: pose and court** (in #5, evaluated with `scripts/eval_pose.py` / `eval_players.py`)
- YOLO11n-pose on player crops; homography from 4 clicked corners, positions in metres

**Phase 4: ball**
- #16 Ball tracking part 1: frame extraction, dataset, TrackNet, training, evaluation, YOLO export
- #17 Ball training on Kaggle: epochs fitted to a time budget, time guard, resume, W&B
- #18 Ball stage: pluggable detector (GT / YOLO / TrackNet), time-based Kalman filter, hit/bounce events (contract 1.2)
- #19 Hits vs bounces vs wall rebounds; Kalman fills only between supported detections; H.264 videos (contract 1.3)

**Phase 5: shots**
- #20 Shot classification: high-recall hit candidates, pose/ball features, RF / XGBoost / GRU, `ShotsStage`, `--shots model`
- #21 Shots v2: reproducible training (seeds, pins, fingerprint), serve rule, ±3/±6 metrics, GitHub Actions CI

**Phase 6: rallies + tactics** (PR #25)
- `rallies` stage (`pipeline/rallies/`, `rallies.json`): rallies split by ball gaps (2 s) and scene cuts; server = the serve shot's hitter
- `tactics` stage (`pipeline/tactics/`, `report.json`): per-player shot mix, distance, mean position, net time (within 3 m of the net); 3–5 rule-based insights with `evidence_rally_ids`
- Wired into `pipeline/run.py`; tests in `tests/test_phase6.py` (4 pass)
- Real run on FinalF 14034–17021: 18 rallies, 4 player stats, 5 insights
- Open: XGBoost/RF insight model, rally-winner labelling sheet, PR #25 CI check (showed "0 of 2 checks passed" at merge), net-time values (~6% for every player, suspected court calibration)

**Infrastructure**
- #22 CI fix: Windows drive paths in `paths.yaml` are absolute on any OS (Linux + Python 3.11/3.13)
- #23 Teammate setup: `setup.ps1`, `scripts/check_setup.py`, `docs/HANDOVER.md`

## In progress

- `handover-nov28` (Zaviyar, 2026-11-28): shot labelling with `RallyLens_Label.ipynb`.
  - Done: hit labels for frames 20100–21100 (add count).
  - Left: more unlabelled ranges until 500+ labelled shots, then retrain (see Next 1).

## Next

In this order:

1. **Shot data and retrain.**
   - Finish hand-labelling shots (target 500+). Labels come from the labelling notebook as `new_labels/` CSVs on Drive, in the `;` format of the PadelTracker100 shot labels.
   - Merge them into the shot training data, retrain XGBoost on Kaggle, and compare macro-F1 against 0.58.
   - Quick win to try in the same run: `configs/shots.yaml` gru `mirror_p` from 0.0 to 0.5; ensemble XGB + GRU.
2. **Phase 6 leftovers.**
   - Check PR #25 CI (0 of 2 checks passed at merge).
   - Check court calibration (net time ~6% for every player).
   - **Rally-winner labelling sheet.** The dataset has no rallies or outcomes, so we label start/end frame, winner team and end reason per rally (a CSV/sheet in `data/`, schema documented). It is used to evaluate the rallies stage and to train the outcome model.
   - Tactics insight model: XGBoost/RandomForest alongside the rule-based insights, with evidence rally ids.
   - **Baseline first.** Contract changes go into `data_contract.md` and `schemas.py` together.
3. **Cross-match evaluation of the ball models on Kaggle.** YOLO and TrackNet trained on one match and tested on the other (`cross_match` splits in `configs/splits.yaml`): ball F1@4/8 px, false alarms, hit P/R through the ball stage.
4. **Phase 7: FastAPI backend + React dashboard** (`backend/`, `frontend/`).
   - **Backend:** upload or select a video, run or load a pipeline output, serve the contract files (through `pipeline/schemas.py`) and the videos.
   - **Dashboard** (React + Vite + Recharts): overlay video, top-down court, shot timeline, per-player stats, insights.
5. **Docker + deployment:** `docker/docker-compose.yml` with backend, frontend and an ffmpeg-enabled pipeline image (CPU; GPU optional), plus deployment.
6. **Live streaming mode:** `pipeline.run --live` (players + court today) extended with ball and shots where fast enough, shown in the app. Speed work: pose only around ball contact, FP16/TensorRT (see polish_later).
7. **Self-recorded clips + CVAT identity labels.**
   - **Record our own clips** to test generalisation.
   - **Hand-label 2–3 minutes of player identities in CVAT,** with partner crossings, to measure IDF1 and ID switches properly.
8. **[polish_later.md](polish_later.md) items:**
   - bystander id;
   - stride-6 re-associations;
   - YOLO players fine-tune;
   - pose on body joints;
   - speed.
9. **Thesis results tables.**
   - **Final evaluation on the test split, once.**
   - **One table per stage:** players, pose, ball, hits, shots, rallies, tactics, speed (CPU vs T4).

## Notes / decisions

**Data and evaluation**
- **Splits** are time blocks per match (`configs/splits.yaml`): train 0–13,943, val 14,034–17,021, test 17,112–20,099. The **test block is untouched** until the final evaluation; the shot code refuses it.
- **Shot labels exist only up to frame 20,099,** and there are only 5 dropshots. Dropshot is a rule, not a class.
- **Dataset:** Zenodo record 14653706 (`padel-data-labels.zip`); DOI 10.5281/zenodo.14653705 covers all versions.

**Pipeline**
- **Stages are time-based** (seconds, not frames) and work at any frame rate or stride. Contract version 1.3 (ball events: hit / bounce / wall).
- **Ball detector:** the YOLO11n detector (val F1 0.965 within 4 px) is the default. TrackNet is implemented; the cross-match comparison is task 3.
- **Shots:** XGBoost (`shots_v2`) is the deployed model; RF and GRU are kept for comparison.
  - The shot decision (P(shot) ≥ 0.5, 0.4 s non-max suppression) was fixed in advance, not tuned on val.
  - Serve-rule thresholds were chosen on train out-of-fold predictions. "First hit after rally start from behind 1 m" catches no serves: servers stand 1.7–3.2 m from the back wall.
- **Labelling tool** (`RallyLens_Label.ipynb`): runs the pipeline on an unlabelled range, crops each detected hit to a photo with the hitter boxed, and writes `labels.csv`. Labels: forehand, backhand, smash, serve, other, none. Use `other` when unsure.

**Reproducibility**
- **Setup:** fixed seeds; XGBoost at 4 threads; GRU on CPU; scikit-learn 1.9.1 / xgboost 3.2.0 pinned (`pip install -e ".[train]"`).
- **`metrics.json`** records the versions and a dataset fingerprint.
- **Kaggle vs local `shots_v2`:** the fingerprints differ (`dc7ec784…` vs `d6a56d43…`, likely numpy 2.1 vs 2.4 float noise in the features). RF and GRU are identical; XGBoost is 0.576 on Kaggle vs 0.582 locally. The Kaggle numbers are the official ones.

**Working setup**
- **CI** runs ruff + pytest on Python 3.11 and 3.13. Tests marked `weights` / `data` are deselected there. Paths in `paths.yaml` may be Windows drive paths; they work on Linux too (#22).
- **Ali's laptop has little RAM.** Run heavy jobs one at a time, and full-match runs and training on Kaggle.

## Models & data changed (Google Drive folder RallyLens)

The Drive folder mirrors the repo. Copy files to the same path in your clone; `setup.ps1` checks them. Add a dated line here whenever you upload something.

| Path (Drive = repo) | Contents | Made by | Updated |
|---|---|---|---|
| `models/yolo11n.pt` | player detector (pretrained) | Ultralytics | 2026-11-07 |
| `models/yolo11n-pose.pt` | pose model (pretrained) | Ultralytics | 2026-11-07 |
| `models/yolo11n_ball_best.pt` | our ball detector | Kaggle `ball-yolo` | 2026-11-07 |
| `models/shots/shots_v2/` | `model_xgb.joblib` (used by `--shots model`), `model_rf.joblib`, `model_gru.joblib`, `metrics.json` | Kaggle `shots-train` | 2026-11-10 |
| `data/run/finalf_0_17021/` | pipeline run, FinalF frames 0–17,021 (`players`, `pose`, `ball`, `court_coords`, `ball_detections` JSON) | Kaggle `shots-runs` | 2026-11-07 |
| `data/run/finalm_0_17021/` | same for FinalM | Kaggle `shots-runs` | 2026-11-07 |
| `new_labels/` (labelling tool output, `;` CSV) | hand-labelled shots, frames 20100–21100 | Zaviyar, labelling notebook | 2026-11-28 |

Not on Drive (local or Kaggle only, can be regenerated):
- `models/shots/shots_v1`, `*_local`, `smoke`;
- older `data/run/*` folders;
- `data/shots/*.npz` dataset caches (rebuilt by `pipeline.shots.train`);
- Kaggle outputs `frames512` / `yolo_ball`.
