<#
.SYNOPSIS
DualCam AI - Windows Environment Installation Script
Sets up Python virtual environment and installs Windows development dependencies.
#>

$ErrorActionPreference = "Stop"

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host " DualCam AI - Windows Setup" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 1. Verify Python
$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonCmd) {
    Write-Error "Python 3.10+ is required but was not found in PATH."
    exit 1
}

$PyVer = & python --version
Write-Host "Detected: $PyVer" -ForegroundColor Green

# 2. Virtual Environment
$VenvDir = Join-Path $PSScriptRoot "..\.venv"
if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating virtual environment at $VenvDir..." -ForegroundColor Yellow
    & python -m venv $VenvDir
} else {
    Write-Host "Virtual environment already exists at $VenvDir." -ForegroundColor Green
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

# 3. Upgrade Pip & Install Dependencies
Write-Host "Upgrading pip, setuptools, and wheel..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip setuptools wheel

$ReqFile = Join-Path $PSScriptRoot "..\backend\requirements\development.txt"
Write-Host "Installing dependencies from $ReqFile..." -ForegroundColor Yellow
& $VenvPip install -r $ReqFile

# 4. Verify Environment
$VerifyScript = Join-Path $PSScriptRoot "verify_environment.py"
Write-Host "`nRunning environment verification..." -ForegroundColor Yellow
& $VenvPython $VerifyScript

Write-Host "`nWindows Setup Completed Successfully!" -ForegroundColor Green
