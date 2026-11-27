#!/usr/bin/env bash
# DualCam AI - NVIDIA Jetson Orin Nano Installation Script
# Configures Linux dependencies without modifying or breaking the installed JetPack/CUDA environment.

set -e

echo "=========================================="
echo " DualCam AI - Ubuntu Jetson Setup"
echo "=========================================="

# 1. Hardware & Platform Check
if [ ! -f /etc/nv_tegra_release ]; then
    echo "[WARNING] /etc/nv_tegra_release not detected. Make sure this is an NVIDIA Jetson device."
fi

# 2. System Packages (V4L2, GStreamer, Video tools)
echo "Ensuring required system libraries are installed..."
sudo apt-get update -y
sudo apt-get install -y \
    v4l-utils \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    python3-pip \
    python3-dev \
    python3-venv

# 3. Python Virtual Environment
VENV_DIR="$(dirname "$0")/../.venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment with system-site-packages (access to JetPack OpenCV/TensorRT)..."
    python3 -m venv --system-site-packages "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# 4. Install backend dependencies
echo "Installing backend requirements..."
pip install --upgrade pip setuptools wheel
pip install -r "$(dirname "$0")/../backend/requirements/jetson.txt"

# 5. Verify camera permissions
echo "Configuring video device permissions..."
sudo usermod -aG video $USER

echo "Environment verification..."
python3 "$(dirname "$0")/verify_environment.py"
python3 "$(dirname "$0")/verify_cameras.py"

echo "Jetson setup complete!"
