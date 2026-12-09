# One-click Windows setup: venv + dependencies + SatCLIP + tests + datasets.
# Requires uv (https://docs.astral.sh/uv/). Override the interpreter with $env:SATCLIP_PYTHON.
$ErrorActionPreference = "Stop"

Set-Location (Split-Path $PSScriptRoot -Parent)

if ($env:SATCLIP_PYTHON -and (Test-Path $env:SATCLIP_PYTHON)) {
    $SysPython = $env:SATCLIP_PYTHON
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $SysPython = (& py -3 -c "import sys; print(sys.executable)").Trim()
} else {
    $SysPython = (Get-Command python).Source
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/"
}

if (Test-Path ".venv") {
    Write-Host "[0/5] Removing previous .venv..." -ForegroundColor DarkGray
    Remove-Item -Recurse -Force ".venv"
}

Write-Host "[1/5] Creating virtual environment using $SysPython..." -ForegroundColor Cyan
& $SysPython -m venv .venv

$VenvPython = ".\.venv\Scripts\python.exe"
& $VenvPython --version

Write-Host "[2/5] Installing core ML, conformal, and map dependencies..." -ForegroundColor Cyan
uv pip install --python $VenvPython -r requirements.txt

Write-Host "[3/5] Installing official Microsoft SatCLIP location encoder..." -ForegroundColor Cyan
uv pip install --python $VenvPython --no-deps "git+https://github.com/microsoft/satclip.git"

Write-Host "[4/5] Running spatial leakage & conformal unit tests..." -ForegroundColor Cyan
& $VenvPython -m pytest -v

Write-Host "[5/5] Downloading datasets (California Housing + Turkey Climate) & SatCLIP checkpoints..." -ForegroundColor Cyan
& $VenvPython scripts\download_data.py

Write-Host "`nSetup complete! Run your first benchmark with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe scripts\run_benchmark.py --dataset turkey_climate --models ridge hist_gbdt catboost tabpfn_v2" -ForegroundColor Yellow
