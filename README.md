# DualCam AI – Facial Expression Analytics

DualCam AI is a cross-platform edge AI application that captures video from two simultaneous cameras, performs face detection and tracking, classifies facial expressions, aggregates temporal analytics, and visualizes live analytics in a React dashboard.

## Platform Strategy
- **Development**: Windows 10/11 using OpenCV DirectShow/MSMF and ONNX Runtime CPU.
- **Production**: NVIDIA Jetson Orin Nano Super running Ubuntu with V4L2/GStreamer and NVIDIA TensorRT acceleration.
- **Architecture**: A single codebase utilizing modular adapters for camera capture, AI inference, and system telemetry.

```text
dualcam-ai/
├── backend/            # FastAPI, camera adapters, AI engines, analytics
│   ├── app/
│   │   ├── core/       # Configuration & platform detection
│   │   ├── camera/     # Cross-platform camera abstraction & workers
│   │   ├── inference/  # ONNX & TensorRT model runners
│   │   ├── detection/  # Face detection
│   │   ├── tracking/   # Face tracking
│   │   ├── analytics/  # Emotion aggregation engine
│   │   └── api/        # REST & WebSocket endpoints
│   ├── requirements/   # Platform-specific dependency manifests
│   └── tests/          # Unit & integration tests
├── frontend/           # React + TypeScript + Vite + Tailwind CSS dashboard
├── config/             # YAML configurations (base, windows, jetson)
├── scripts/            # Setup and verification scripts
├── deployment/         # systemd services and startup scripts
├── models/             # Model documentation and weights instructions
└── docs/               # PRD, Architecture, Setup, and API guides
```

## Quick Start (Windows)
1. **Setup dependencies**:
   ```powershell
   .\scripts\install_windows.ps1
   ```
2. **Verify environment**:
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_environment.py
   ```
3. **Verify simultaneous dual cameras**:
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_cameras.py
   ```
4. **Run unit tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest backend\tests -v
   ```

## Production Deployment (NVIDIA Jetson)
See [JETSON_DEPLOYMENT.md](file:///e:/seed-proposal/docs/JETSON_DEPLOYMENT.md) for complete instructions.
