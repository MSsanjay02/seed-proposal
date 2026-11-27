# NVIDIA Jetson Orin Nano Super Deployment Guide

## Target Environment
- Device: NVIDIA Jetson Orin Nano Super
- OS: Ubuntu 22.04 LTS (JetPack 5.x / 6.x)
- Video: Dual USB/CSI cameras (`/dev/video0` and `/dev/video2`)
- Acceleration: NVIDIA CUDA, TensorRT

## Step-by-Step Deployment

### 1. Clone Repository
```bash
git clone https://github.com/your-org/dualcam-ai.git /opt/dualcam-ai
cd /opt/dualcam-ai
```

### 2. Run Setup Script
```bash
chmod +x scripts/install_jetson.sh scripts/verify_cameras.py
./scripts/install_jetson.sh
```

### 3. Verify Hardware & Dual Cameras on Jetson
```bash
source .venv/bin/activate
python3 scripts/verify_environment.py
python3 scripts/verify_cameras.py
```

### 4. Configure systemd Automatic Startup
Copy systemd service definitions:
```bash
sudo cp deployment/systemd/dualcam-backend.service /etc/systemd/system/
sudo cp deployment/systemd/dualcam-frontend.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable dualcam-backend
sudo systemctl enable dualcam-frontend
sudo systemctl start dualcam-backend
sudo systemctl start dualcam-frontend
```

Check status:
```bash
sudo systemctl status dualcam-backend
```
