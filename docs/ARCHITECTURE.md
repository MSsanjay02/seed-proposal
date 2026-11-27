# DualCam AI – Cross-Platform Architecture

## 1. High-Level System Architecture

DualCam AI is designed from the ground up as a single cross-platform codebase supporting two distinct execution targets:
1. **Windows 10/11 Development Environment**: Functional prototyping, camera verification, ONNX CPU inference, and React dashboard development.
2. **NVIDIA Jetson Orin Nano Super Production Environment**: Edge AI hardware acceleration via V4L2/GStreamer and NVIDIA TensorRT FP16/INT8 engines.

```text
                  DUALCAM AI
                      |
              APPLICATION CORE
                      |
       --------------------------------
       |              |               |
    CAMERA         AI ENGINE       ANALYTICS
    MANAGER        MANAGER          ENGINE
       |              |               |
       --------------------------------
                      |
             PLATFORM ADAPTERS
                      |
             -----------------
             |               |
          WINDOWS           UBUNTU
             |               |
       DirectShow /      V4L2 /
       MSMF / OpenCV     GStreamer
             |               |
       CPU / Optional    CUDA / TensorRT
       Compatible GPU    / ONNX Runtime
             |               |
             -----------------
                      |
                 FASTAPI
                      |
                WEBSOCKET
                      |
                REACT UI
```

## 2. Core Abstractions & Platform Isolation

Business logic never invokes platform-specific APIs directly:
- **`CameraInterface`**: Abstract base class (`connect`, `read_frame`, `get_status`, `reconnect`, `release`, `get_metrics`).
  - `WindowsCameraAdapter`: DirectShow (`CAP_DSHOW`) / Media Foundation (`CAP_MSMF`). Runs dedicated capture threads per camera to prevent frame buffer latency and saturation.
  - `LinuxCameraAdapter`: V4L2 (`CAP_V4L2`) / GStreamer hardware pipelines.
- **`CameraManager`**: Orchestrates dual streams (`cam_0` and `cam_1`) concurrently, managing independent worker threads, frame ring buffers, and health diagnostics.
- **`PlatformDetector`**: Identifies whether running on Windows or Tegra/Jetson without hardcoded flags.
- **`AppConfig`**: Merges base configurations (`base.yaml`), platform layers (`windows.yaml`, `jetson.yaml`), and environment overlays (`development.yaml`, `production.yaml`).

## 3. Simultaneous Dual-Camera Processing

DualCam AI relies on independent, dedicated capture worker threads for each camera stream:
1. Each camera capture worker runs in its own thread, decoupling hardware I/O from AI inference.
2. The latest frame is atomically stored in a double-buffer to guarantee sub-millisecond retrieval by downstream consumers.
3. If camera connection drops, an asynchronous reconnection loop with exponential backoff attempts recovery without blocking the rest of the application.
