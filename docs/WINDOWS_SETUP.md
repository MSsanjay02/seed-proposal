# Windows Development Setup Guide

## Requirements
- Windows 10/11 (64-bit)
- Python 3.10+ (Python 3.13 tested and verified)
- Node.js 20+ & npm
- Two connected USB cameras or one built-in webcam + one external USB webcam

## Quick Setup

### 1. Automated Setup (PowerShell)
Run the automated installation script:
```powershell
.\scripts\install_windows.ps1
```

### 2. Manual Step-by-Step Setup
Create and activate the virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Upgrade package tools:
```powershell
python -m pip install --upgrade pip setuptools wheel
```

Install development requirements:
```powershell
pip install -r backend\requirements\development.txt
```

### 3. Verify Environment & Dual Cameras
Run the environment verification:
```powershell
python scripts\verify_environment.py
```

Run the concurrent dual-camera verification test:
```powershell
python scripts\verify_cameras.py
```
This script scans for video devices, starts capture workers on both cameras simultaneously, streams for 5 seconds, measures real-time FPS on both, and saves sample output frames to `temp_test_captures/`.

### 4. Run Unit Tests
```powershell
pytest backend\tests -v
```
