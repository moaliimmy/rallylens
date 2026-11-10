<#
.SYNOPSIS
  One-time setup of RallyLens on a Windows machine, then a full self-check.

.DESCRIPTION
  Run from the repo root:
      powershell -ExecutionPolicy Bypass -File .\setup.ps1
  Steps:
    1. Python 3.11 (explains how to install it if missing)
    2. .venv with the project and its dev tools (pip install -e ".[dev]")
    3. configs/paths.local.yaml with your PadelTracker100 folder (asks for it)
    4. models/ and data/run/ from the shared Google Drive folder "RallyLens"
       (each file is checked and each model is loaded)
    5. fast tests (pytest -m "not weights and not data")
    6. the sample clip end to end (players, pose, ball, court, shots)
  Prints "ALL GOOD" at the end, or exactly what is missing.
  Safe to run again: it reuses .venv and asks before replacing paths.local.yaml.

.PARAMETER DatasetRoot
  The PadelTracker100 folder (skips the question).
.PARAMETER SkipInstall
  Don't (re)install packages into .venv.
.PARAMETER SkipTests
  Skip the tests and the sample run (steps 5 and 6).
#>
param(
    [string]$DatasetRoot = "",
    [switch]$SkipInstall,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$problems = New-Object System.Collections.Generic.List[string]

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Ok($text) { Write-Host "  OK   $text" -ForegroundColor Green }
function Bad($text) { Write-Host "  FAIL $text" -ForegroundColor Red; $script:problems.Add($text) }
function Info($text) { Write-Host "  $text" }

# --- 0. repo root ---------------------------------------------------------------
if (-not (Test-Path "pyproject.toml") -or -not (Test-Path "pipeline")) {
    Write-Host "Run this from the RallyLens repo root (the folder with pyproject.toml):" -ForegroundColor Red
    Write-Host "  cd <path>\rallylens ; powershell -ExecutionPolicy Bypass -File .\setup.ps1"
    exit 1
}
$repo = (Get-Location).Path

# --- 1. Python 3.11 -------------------------------------------------------------
Step "1. Python 3.11"
$pyVersion = $null
try { $pyVersion = (& py -3.11 --version) 2>$null } catch { $pyVersion = $null }
if (-not $pyVersion) {
    Write-Host "  Python 3.11 was not found (checked with: py -3.11 --version)." -ForegroundColor Red
    Write-Host "  Install it, then open a NEW PowerShell window and run this script again:"
    Write-Host "    winget install --id Python.Python.3.11 -e"
    Write-Host "  or download the Windows installer (64-bit) from"
    Write-Host "    https://www.python.org/downloads/release/python-3119/"
    Write-Host "  and keep 'py launcher' ticked. Other versions can stay installed."
    exit 1
}
Ok "$pyVersion"

# --- 2. .venv + packages --------------------------------------------------------
Step "2. Virtual environment (.venv) and packages"
$venvPy = Join-Path $repo ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    $venvVersion = (& $venvPy --version) 2>&1
    if ($venvVersion -notmatch "Python 3\.11\.") {
        Bad ".venv uses $venvVersion, not 3.11. Delete the .venv folder and run setup.ps1 again."
        $SkipInstall = $true
    } else {
        Ok ".venv exists ($venvVersion)"
    }
} else {
    Info "creating .venv with Python 3.11 ..."
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { Bad "could not create .venv (py -3.11 -m venv .venv failed)"; $SkipInstall = $true }
    else { Ok ".venv created" }
}
if (-not $SkipInstall -and (Test-Path $venvPy)) {
    Info "installing the project and dev tools (first time: 10-20 minutes, about 2 GB) ..."
    & $venvPy -m pip install --upgrade pip --quiet
    & $venvPy -m pip install -e ".[dev]" --quiet
    if ($LASTEXITCODE -ne 0) { Bad 'pip install -e ".[dev]" failed (see the messages above)' }
    else { Ok 'pip install -e ".[dev]"' }
}
if (-not (Test-Path $venvPy)) {
    Write-Host ""; Write-Host "Can't continue without .venv:" -ForegroundColor Red
    $problems | ForEach-Object { Write-Host "  - $_" }
    exit 1
}

# --- 3. dataset folder -> configs/paths.local.yaml ------------------------------
Step "3. Dataset folder (PadelTracker100) -> configs/paths.local.yaml"
$localYaml = Join-Path $repo "configs\paths.local.yaml"
$writeYaml = $true
if (Test-Path $localYaml) {
    Info "configs/paths.local.yaml already exists:"
    Get-Content $localYaml | ForEach-Object { Info "    $_" }
    if (-not $DatasetRoot) {
        $answer = Read-Host "  Replace it? [y/N]"
        if ($answer -notmatch "^[yY]") { $writeYaml = $false; Ok "kept the existing file" }
    }
}
if ($writeYaml) {
    if (-not $DatasetRoot) {
        Info "The folder that contains 2022_BCN_FinalF_1.mp4, 2022_BCN_FinalM_1.mp4 and labels\"
        Info "(unzipped padel-data-labels.zip from Zenodo record 14653706)."
        $DatasetRoot = Read-Host "  Dataset folder"
    }
    $DatasetRoot = $DatasetRoot.Trim().Trim('"')
    if (-not (Test-Path $DatasetRoot)) {
        Bad "dataset folder '$DatasetRoot' does not exist"
    } else {
        $full = (Resolve-Path $DatasetRoot).Path -replace "\\", "/"
        $text = "# Written by setup.ps1 (personal, gitignored). Overrides configs/paths.yaml.`n" +
                "dataset_root: `"$full`"`n"
        [System.IO.File]::WriteAllText($localYaml, $text, (New-Object System.Text.UTF8Encoding $false))
        Ok "configs/paths.local.yaml -> dataset_root: $full"
    }
}

# --- 4. models/, data/run/, dataset files ---------------------------------------
Step "4. Files from Google Drive (RallyLens) and the dataset"
Info "From the shared Google Drive folder 'RallyLens' (it mirrors the repo):"
Info "  RallyLens/models/yolo11n.pt                       -> models/yolo11n.pt"
Info "  RallyLens/models/yolo11n-pose.pt                  -> models/yolo11n-pose.pt"
Info "  RallyLens/models/yolo11n_ball_best.pt             -> models/yolo11n_ball_best.pt"
Info "  RallyLens/models/shots/shots_v2/ (4 files)        -> models/shots/shots_v2/"
Info "      model_xgb.joblib, model_rf.joblib, model_gru.joblib, metrics.json"
Info "  RallyLens/data/run/finalf_0_17021/ (5 JSON files) -> data/run/finalf_0_17021/"
Info "  RallyLens/data/run/finalm_0_17021/ (5 JSON files) -> data/run/finalm_0_17021/"
Info "      players.json, pose.json, ball.json, court_coords.json, ball_detections.json"
Info "Checking (each model is loaded, each run validated; about a minute) ..."
$checkArgs = @("-W", "ignore", "scripts\check_setup.py")
if ($DatasetRoot -and (Test-Path $DatasetRoot)) { $checkArgs += @("--dataset-root", $DatasetRoot) }
$env:YOLO_OFFLINE = "1"  # never download weights here: they must come from the Drive folder
& $venvPy @checkArgs
$filesOk = ($LASTEXITCODE -eq 0)
if ($filesOk) { Ok "all models, runs and dataset files present and loading" }
else { Bad "some files are missing or broken (listed just above, with where to get them)" }

# --- 5. fast tests --------------------------------------------------------------
if (-not $SkipTests) {
    Step "5. Fast tests (pytest -m `"not weights and not data`", 1-2 minutes)"
    & $venvPy -m pytest -q -m "not weights and not data" -p no:cacheprovider
    if ($LASTEXITCODE -eq 0) { Ok "tests passed" } else { Bad "some tests failed (see above)" }

    # --- 6. sample clip end to end ----------------------------------------------
    Step "6. Sample clip end to end (players, pose, ball, court, shots; 2-4 minutes on CPU)"
    $models = @("models\yolo11n.pt", "models\yolo11n-pose.pt", "models\yolo11n_ball_best.pt",
                "models\shots\shots_v2\model_xgb.joblib")
    $missing = $models | Where-Object { -not (Test-Path $_) }
    if ($missing) {
        Bad "sample run skipped: needs $($missing -join ', ') (step 4)"
    } else {
        $out = "data\setup_check"
        & $venvPy -W ignore -m pipeline.run --video tests\data\sample_5s.mp4 `
            --corners configs\court\2022_BCN_FinalF_1_sample.yaml --out $out `
            --ball yolo --shots model --stages players,pose,court
        if ($LASTEXITCODE -ne 0) {
            Bad "the sample run failed (see the messages above)"
        } else {
            $check = "from pipeline.schemas import validate_match; f = validate_match(r'$out'); " +
                     "s = f['shots.json'].shots; print(len(f), 'files valid,', len(s), 'shots:', " +
                     "[x.shot_type for x in s])"
            & $venvPy -c $check
            if ($LASTEXITCODE -eq 0) { Ok "sample run written to $out and valid" }
            else { Bad "the sample run's output does not validate" }
        }
    }
    $ff = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if (-not $ff) {
        Info "note: ffmpeg is not on PATH. Optional: without it overlay.mp4 / court.mp4 are not"
        Info "browser-playable (winget install --id Gyan.FFmpeg -e, then open a new window)."
    }
}

# --- result -----------------------------------------------------------------------
Write-Host ""
if ($problems.Count -eq 0) {
    Write-Host "ALL GOOD" -ForegroundColor Green
    Write-Host "Activate the environment in new windows with: .venv\Scripts\Activate.ps1"
    exit 0
}
Write-Host "NOT READY - $($problems.Count) problem(s):" -ForegroundColor Red
$problems | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
exit 1
