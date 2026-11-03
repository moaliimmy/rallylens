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
python -m pipeline.run --video <path> --out <dir>   # run pipeline (stub)
```
