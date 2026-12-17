<#
.SYNOPSIS
    Create the CricketVision AI Python environment on Windows.

.DESCRIPTION
    Builds a virtualenv and installs the dependencies. PyTorch is installed
    first, from the CUDA 12.1 index, because that is the one package where
    plain `pip install torch` gives you the CPU build on Windows — and a CPU
    build makes every stage of this project roughly ten times slower without
    ever announcing itself.

.PARAMETER Cpu
    Install the CPU build of PyTorch instead. Everything runs; nothing is fast.

.PARAMETER Frontend
    Also install the Next.js dashboard's dependencies.

.EXAMPLE
    .\scripts\setup_env.ps1
    .\scripts\setup_env.ps1 -Frontend
    .\scripts\setup_env.ps1 -Cpu
#>

[CmdletBinding()]
param(
    [switch]$Cpu,
    [switch]$Frontend
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Write-Step($message) {
    Write-Host ""
    Write-Host "==> $message" -ForegroundColor Cyan
}

# --- Python ----------------------------------------------------------------
Write-Step "Checking Python"
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    throw "Python not found on PATH. Install Python 3.10-3.12 from python.org."
}

$version = (& python -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
Write-Host "    python $version at $python"
if ([version]$version -lt [version]"3.10" -or [version]$version -ge [version]"3.13") {
    throw "Python $version is out of range. This project needs >=3.10,<3.13."
}

# --- Virtualenv ------------------------------------------------------------
Write-Step "Creating the virtual environment"
if (Test-Path ".venv") {
    Write-Host "    .venv already exists; reusing it"
} else {
    & python -m venv .venv
}

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtualenv creation failed: $venvPython not found."
}

& $venvPython -m pip install --upgrade pip setuptools wheel

# --- PyTorch ---------------------------------------------------------------
if ($Cpu) {
    Write-Step "Installing PyTorch (CPU build)"
    & $venvPython -m pip install torch torchvision
} else {
    Write-Step "Installing PyTorch (CUDA 12.1)"
    Write-Host "    ~2.5 GB download; this is the slow step"
    & $venvPython -m pip install torch torchvision `
        --index-url https://download.pytorch.org/whl/cu121
}

# --- The rest --------------------------------------------------------------
Write-Step "Installing project dependencies"
& $venvPython -m pip install -r requirements.txt

Write-Step "Installing cricketvision in editable mode"
& $venvPython -m pip install -e .

# --- Configuration ---------------------------------------------------------
Write-Step "Configuration"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "    created .env from .env.example"
    Write-Host "    add ROBOFLOW_API_KEY to it before downloading datasets" -ForegroundColor Yellow
} else {
    Write-Host "    .env already exists; left untouched"
}

foreach ($dir in @("data\uploads", "outputs", "models", "datasets")) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

# --- Frontend --------------------------------------------------------------
if ($Frontend) {
    Write-Step "Installing frontend dependencies"
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Host "    npm not found; skipping. Install Node 20+ from nodejs.org." -ForegroundColor Yellow
    } else {
        Push-Location frontend
        try {
            & npm install
            if (-not (Test-Path ".env.local")) {
                Copy-Item ".env.local.example" ".env.local"
            }
        } finally {
            Pop-Location
        }
    }
}

# --- Verify ----------------------------------------------------------------
Write-Step "Verifying the environment"
& $venvPython scripts\verify_env.py

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:"
Write-Host "  .venv\Scripts\activate"
Write-Host "  cricketvision info                        # what this install can do"
Write-Host "  cricketvision api --reload                # start the backend"
Write-Host "  cd frontend; npm run dev                  # start the dashboard"
Write-Host ""
Write-Host "It works before you have trained anything: with no custom weights the"
Write-Host "detector falls back to pretrained COCO weights remapped into the cricket"
Write-Host "ontology, so the whole pipeline is demonstrable immediately."
