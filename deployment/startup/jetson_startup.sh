#!/usr/bin/env bash
# DualCam AI - NVIDIA Jetson Production Startup Script

set -e

PROJECT_DIR="/opt/dualcam-ai"
cd "$PROJECT_DIR"

echo "=== DualCam AI Jetson Startup ==="

# 1. Activate Jetson Python environment
source "$PROJECT_DIR/.venv/bin/activate"

# 2. Check camera devices
echo "Checking video devices..."
v4l2-ctl --list-devices || true

# 3. Verify CUDA / TensorRT environment
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || true

# 4. Start backend
echo "Starting backend service on port 8000..."
exec uvicorn backend.app.api.main:app --host 0.0.0.0 --port 8000 --workers 1
