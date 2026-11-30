"""
DualCam AI - FastAPI Application Server V2
Serves REST endpoints, WebSocket live analytics, MJPEG dual-camera streams,
interactive dashboard with MediaPipe blendshapes, model benchmarks,
and dynamic hardware camera switching.
"""

import asyncio
import base64
import json
import logging
import sys
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
import psutil
import cv2
import numpy as np

# Suppress benign Windows asyncio Proactor disconnect reset errors (WinError 10054)
if sys.platform == "win32":
    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport
        _orig_call_conn_lost = _ProactorBasePipeTransport._call_connection_lost
        def _safe_call_connection_lost(self, exc=None):
            try:
                _orig_call_conn_lost(self, exc)
            except ConnectionResetError:
                pass
        _ProactorBasePipeTransport._call_connection_lost = _safe_call_connection_lost
    except Exception:
        pass

from backend.app.core.platform import PlatformDetector
from backend.app.core.config import get_config
from backend.app.camera.camera_manager import CameraManager
from backend.app.services.pipeline_service import PipelineService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DualCam.API")


class CameraSelectionRequest(BaseModel):
    cam_0: Optional[int] = None
    cam_1: Optional[int] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing DualCam AI V2 Pipeline Service...")
    pipeline = PipelineService.get_instance()
    results = pipeline.start()
    logger.info(f"Dual camera pipeline started: {results}")
    yield
    logger.info("Shutting down DualCam AI Pipeline Service...")
    pipeline.stop()


app = FastAPI(
    title="DualCam AI – Facial Expression Analytics V2",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    summary = PlatformDetector.get_system_summary()
    return {
        "status": "healthy",
        "version": "2.0.0",
        "platform": summary["platform"],
        "os": summary["os"],
        "python": summary["python_version"],
        "model": "EmotiEffLib EfficientNet-B0",
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
    }


_cached_cameras: Optional[List[Dict[str, Any]]] = None
_cached_cameras_time: float = 0.0


@app.get("/api/cameras/available")
def get_available_cameras(refresh: bool = False) -> Dict[str, Any]:
    """Scans and returns physical camera hardware devices detected on the machine with anti-lag caching."""
    global _cached_cameras, _cached_cameras_time
    import time
    now = time.time()
    pipeline = PipelineService.get_instance()
    current_sources = pipeline.camera_manager.get_current_sources()

    if not refresh and _cached_cameras is not None and (now - _cached_cameras_time) < 12.0:
        return {
            "available_cameras": _cached_cameras,
            "current_sources": current_sources,
        }

    active_indices = {
        int(s) for s in current_sources.values()
        if isinstance(s, (int, str)) and str(s).isdigit()
    }
    available = CameraManager.scan_hardware_cameras(max_devices=6, active_indices=active_indices)
    _cached_cameras = available
    _cached_cameras_time = now
    return {
        "available_cameras": available,
        "current_sources": current_sources,
    }


@app.post("/api/cameras/select")
async def select_cameras(req: CameraSelectionRequest) -> Dict[str, Any]:
    """Dynamically switches camera sources for cam_0 and/or cam_1 at runtime without blocking the event loop."""
    global _cached_cameras
    _cached_cameras = None  # Invalidate camera cache so next fetch reflects updated state immediately
    pipeline = PipelineService.get_instance()
    results = {}
    try:
        tasks = []
        if req.cam_0 is not None:
            tasks.append(("cam_0", req.cam_0))
        if req.cam_1 is not None:
            tasks.append(("cam_1", req.cam_1))

        loop = asyncio.get_running_loop()

        def do_switches():
            out = []
            for cid, src in tasks:
                out.append((cid, pipeline.switch_camera(cid, src)))
            return out

        switch_results = await loop.run_in_executor(None, do_switches)

        for cid, res in switch_results:
            results[cid] = res

        return {
            "status": "success",
            "results": results,
            "current_sources": pipeline.camera_manager.get_current_sources(),
        }
    except Exception as e:
        logger.error(f"Error during camera switch: {e}")
        return {
            "status": "error",
            "message": str(e),
            "current_sources": pipeline.camera_manager.get_current_sources(),
        }


class ClientFrameRequest(BaseModel):
    camera_id: str = "cam_0"
    image_base64: str


@app.post("/api/cameras/push_frame")
def push_client_frame(req: ClientFrameRequest) -> Dict[str, Any]:
    """Allows browser clients (e.g. deployed on Vercel) to push real webcam frames to the cloud backend."""
    try:
        import base64
        import numpy as np
        import cv2

        pipeline = PipelineService.get_instance()
        data = req.image_base64
        if "," in data:
            data = data.split(",", 1)[1]
        img_bytes = base64.b64decode(data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        cam_id = req.camera_id
        if cam_id not in pipeline.camera_manager.cameras:
            if cam_id == "c0":
                cam_id = "cam_0"
            elif cam_id == "c1":
                cam_id = "cam_1"

        if img_bgr is not None and cam_id in pipeline.camera_manager.cameras:
            adapter = pipeline.camera_manager.cameras[cam_id]
            if hasattr(adapter, "set_client_frame"):
                adapter.set_client_frame(img_bgr)
                return {"status": "success", "received": True}
        return {"status": "error", "message": f"Camera {req.camera_id} does not accept client push"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/cameras/status")
def get_cameras_status() -> Dict[str, Any]:
    pipeline = PipelineService.get_instance()
    statuses = pipeline.camera_manager.get_status()
    metrics = pipeline.camera_manager.get_metrics()
    return {
        "cameras": {
            cid: {
                "status": statuses.get(cid, "disconnected").value,
                "metrics": metrics.get(cid, {}),
            }
            for cid in pipeline.camera_manager.cameras.keys()
        }
    }


@app.get("/api/cameras/stream/{cam_id}")
async def stream_camera(cam_id: str, request: Request):
    pipeline = PipelineService.get_instance()

    async def mjpeg_generator():
        last_frame_id = -1
        while not await request.is_disconnected():
            fid, jpeg_bytes = pipeline.get_latest_jpeg_with_id(cam_id)
            if jpeg_bytes is not None and fid != last_frame_id:
                last_frame_id = fid
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            await asyncio.sleep(0.015)  # Low-latency polling (~66 Hz) without duplicate socket buffering

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/analytics/realtime")
def get_realtime_analytics() -> Dict[str, Any]:
    pipeline = PipelineService.get_instance()
    return {
        "analytics": pipeline.get_latest_analytics(),
        "telemetry": pipeline.get_telemetry(),
    }


@app.get("/api/analytics/history")
def get_analytics_history():
    pipeline = PipelineService.get_instance()
    return pipeline.analytics_engine.get_aggregated_history()


@app.get("/api/model/benchmark")
def get_model_benchmark() -> Dict[str, Any]:
    """Returns empirical benchmark metrics comparing FERPlus vs EmotiEffLib models (Task 3)."""
    return {
        "selected_model": "EmotiEffLib EfficientNet-B0 (enet_b0_8_best_afew)",
        "models": {
            "ONNX FERPlus": {
                "macro_f1": 0.323,
                "accuracy": 0.334,
                "neutral_bias_rate": 0.500,
                "latency_cpu_ms": 22.8,
                "model_size_mb": 33.4,
                "status": "Deprecated (High Neutral Bias)",
            },
            "EmotiEffLib EfficientNet-B0": {
                "macro_f1": 0.381,
                "accuracy": 0.389,
                "neutral_bias_rate": 0.113,
                "latency_cpu_ms": 22.0,
                "model_size_mb": 15.3,
                "status": "Active Production Classifier",
            },
            "EmotiEffLib Multi-Task (VA)": {
                "macro_f1": 0.364,
                "accuracy": 0.371,
                "neutral_bias_rate": 0.134,
                "latency_cpu_ms": 22.4,
                "model_size_mb": 15.5,
                "status": "Alternative Candidate",
            },
        },
        "per_class_f1": {
            "neutral": 0.387,
            "happy": 0.441,
            "sad": 0.352,
            "surprise": 0.408,
            "fear": 0.316,
            "disgust": 0.370,
            "anger": 0.395,
        },
    }


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    pipeline = PipelineService.get_instance()
    logger.info("WebSocket client connected to /ws/stream")
    try:
        while True:
            analytics = pipeline.get_latest_analytics()
            metrics = pipeline.camera_manager.get_metrics()
            telemetry = pipeline.get_telemetry()
            payload = {
                "analytics": analytics,
                "cameras": metrics,
                "telemetry": telemetry,
                "system": {
                    "cpu_percent": psutil.cpu_percent(),
                    "memory_percent": psutil.virtual_memory().percent,
                },
            }
            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.1)  # 10 Hz telemetry updates
    except (WebSocketDisconnect, ConnectionResetError):
        logger.info("WebSocket client disconnected.")
    except Exception as e:
        logger.warning(f"WebSocket error: {e}")


@app.get("/", response_class=HTMLResponse)
def index_dashboard():
    platform_summary = PlatformDetector.get_system_summary()
    plat_badge = (
        "Windows 11 (DirectShow / YuNet / EfficientNet-B0)"
        if platform_summary["is_windows"]
        else "NVIDIA Jetson (TensorRT / CUDA)"
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DualCam AI V2 – Facial Expression Analytics</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg-main: #0B0F19;
      --bg-card: #151D2F;
      --border: #232F48;
      --primary: #38BDF8;
      --accent: #10B981;
      --warning: #F59E0B;
      --text: #F1F5F9;
      --text-muted: #94A3B8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background: var(--bg-main);
      color: var(--text);
      min-height: 100vh;
      padding: 20px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 16px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .brand h1 {{
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.5px;
    }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 9999px;
      font-size: 11px;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.15);
      color: var(--primary);
      border: 1px solid rgba(56, 189, 248, 0.3);
    }}
    .badge-live {{
      background: rgba(16, 185, 129, 0.15);
      color: var(--accent);
      border-color: rgba(16, 185, 129, 0.3);
      animation: pulse 2s infinite;
    }}
    .badge-model {{
      background: rgba(168, 85, 247, 0.15);
      color: #C084FC;
      border-color: rgba(168, 85, 247, 0.3);
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; }}
      50% {{ opacity: 0.6; }}
    }}

    .config-bar {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
      margin-bottom: 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 14px;
    }}
    .config-group {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .config-label {{
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
    }}
    select {{
      background: #0D1322;
      border: 1px solid var(--border);
      color: var(--text);
      font-family: 'Inter', sans-serif;
      font-size: 12px;
      padding: 7px 10px;
      border-radius: 6px;
      outline: none;
      cursor: pointer;
      min-width: 200px;
    }}
    select:focus {{
      border-color: var(--primary);
    }}
    button.btn-primary {{
      background: #0284C7;
      color: #fff;
      font-weight: 600;
      font-size: 12px;
      border: none;
      padding: 7px 14px;
      border-radius: 6px;
      cursor: pointer;
    }}
    button.btn-primary:hover {{
      background: #0369A1;
    }}
    button.btn-toggle {{
      background: #1E293B;
      color: var(--text-muted);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      cursor: pointer;
    }}
    button.btn-toggle.active {{
      background: var(--primary);
      color: #0F172A;
      font-weight: 600;
      border-color: var(--primary);
    }}

    .grid-cameras {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 20px;
    }}
    .grid-cameras.single-cam-0 .card-cam1 {{ display: none; }}
    .grid-cameras.single-cam-0 {{ grid-template-columns: 1fr; }}
    .grid-cameras.single-cam-1 .card-cam0 {{ display: none; }}
    .grid-cameras.single-cam-1 {{ grid-template-columns: 1fr; }}

    .card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }}
    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 14px;
      background: rgba(255,255,255,0.02);
      border-bottom: 1px solid var(--border);
      font-size: 13px;
      font-weight: 600;
    }}
    .feed-container {{
      position: relative;
      background: #000;
      aspect-ratio: 16 / 9;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .feed-container img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
    }}

    .grid-analytics {{
      display: grid;
      grid-template-columns: 1.8fr 1fr 1fr 1.3fr;
      gap: 16px;
      margin-bottom: 20px;
    }}
    @media (max-width: 1400px) {{
      .grid-analytics {{ grid-template-columns: 1fr 1fr; }}
    }}
    @media (max-width: 850px) {{
      .grid-analytics {{ grid-template-columns: 1fr; }}
    }}

    /* Alerts Sidebar Styling */
    .badge-alert {{
      background: rgba(239, 68, 68, 0.2);
      color: #F87171;
      border: 1px solid rgba(239, 68, 68, 0.4);
      animation: alert-pulse 1.5s infinite;
    }}
    .badge-normal {{
      background: rgba(16, 185, 129, 0.15);
      color: var(--accent);
      border: 1px solid rgba(16, 185, 129, 0.3);
    }}
    @keyframes alert-pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); }}
      50% {{ opacity: 0.7; transform: scale(1.03); }}
    }}
    .alert-card {{
      background: rgba(239, 68, 68, 0.08);
      border: 1px solid rgba(239, 68, 68, 0.35);
      border-left: 4px solid #EF4444;
      border-radius: 8px;
      padding: 12px;
      margin-bottom: 10px;
      animation: fadeIn 0.3s ease;
    }}
    .alert-card-title {{
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      font-weight: 700;
      color: #FCA5A5;
      margin-bottom: 6px;
    }}
    .alert-card-msg {{
      font-size: 11px;
      line-height: 1.5;
      color: #E2E8F0;
    }}
    .alert-card-meta {{
      font-size: 10px;
      color: var(--text-muted);
      margin-top: 6px;
      font-family: 'JetBrains Mono', monospace;
    }}
    .alert-empty {{
      background: rgba(255, 255, 255, 0.02);
      border: 1px dashed var(--border);
      border-radius: 8px;
      padding: 18px 12px;
      text-align: center;
      font-size: 11px;
      color: var(--text-muted);
    }}

    .metrics-row {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 14px;
    }}
    .metric-pill {{
      background: rgba(255,255,255,0.03);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .metric-title {{
      font-size: 11px;
      color: var(--text-muted);
      margin-bottom: 4px;
    }}
    .metric-value {{
      font-size: 20px;
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
    }}

    .emotion-bar {{
      margin-bottom: 8px;
    }}
    .emotion-info {{
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      margin-bottom: 3px;
      font-family: 'JetBrains Mono', monospace;
    }}
    .bar-bg {{
      background: rgba(255,255,255,0.08);
      height: 7px;
      border-radius: 4px;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 4px;
      transition: width 0.3s ease;
    }}

    /* MediaPipe Kinematics Bars */
    .kinematic-item {{
      margin-bottom: 9px;
    }}
    .kinematic-header {{
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      margin-bottom: 3px;
      color: #CBD5E1;
      font-family: 'JetBrains Mono', monospace;
    }}

    .disclaimer-banner {{
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 11px;
      color: var(--text-muted);
      line-height: 1.5;
      margin-top: 10px;
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>DualCam AI V2</h1>
      <span class="badge">{plat_badge}</span>
      <span class="badge badge-model">Model: EmotiEffLib EfficientNet-B0</span>
      <span class="badge badge-live">● LIVE AI DETECTION</span>
    </div>
    <div style="font-size: 12px; color: var(--text-muted);" id="sys-telemetry">
      Connecting WebSocket...
    </div>
  </header>

  <!-- Hardware Camera Selector & View Controls -->
  <div class="config-bar">
    <div class="config-group">
      <span class="config-label">📷 Cam 0:</span>
      <select id="select-cam0"><option value="0">Loading...</option></select>
      <span class="config-label">📷 Cam 1:</span>
      <select id="select-cam1"><option value="3">Loading...</option></select>
      <button class="btn-primary" onclick="applyCameraSwitch()">Apply Switch</button>
      <button class="btn-toggle" onclick="applyPreset(0, 3)" title="External C920 + Built-in ACER">⚡ Dual Cam (0+3)</button>
      <button class="btn-toggle" onclick="applyPreset(0, 0)" title="Mirror Camera 0 to both">🪞 Mirror Cam 0</button>
      <button class="btn-toggle" onclick="loadAvailableCameras(true)" title="Refresh device scan">🔄 Refresh</button>
      <span id="switch-status" style="font-size: 11px; color: var(--accent);"></span>
    </div>

    <div class="config-group">
      <span class="config-label">Layout:</span>
      <button class="btn-toggle active" id="btn-view-dual" onclick="setViewMode('dual')">Dual View</button>
      <button class="btn-toggle" id="btn-view-c0" onclick="setViewMode('single-cam-0')">Cam 0 Only</button>
      <button class="btn-toggle" id="btn-view-c1" onclick="setViewMode('single-cam-1')">Cam 1 Only</button>
      <button class="btn-toggle" id="btn-browser-cam" onclick="toggleBrowserWebcam()" style="border-color: #38BDF8; color: #38BDF8;">🎥 Stream My Webcam</button>
    </div>
  </div>

  <!-- Camera Feeds -->
  <div class="grid-cameras" id="camera-grid">
    <div class="card card-cam0">
      <div class="card-header">
        <span id="cam0-label">CAMERA 0 (c0)</span>
        <span class="badge" id="cam0-fps">-- FPS</span>
      </div>
      <div class="feed-container">
        <img id="stream-img-0" src="/api/cameras/stream/cam_0" alt="Camera 0 Stream">
      </div>
    </div>
    <div class="card card-cam1">
      <div class="card-header">
        <span id="cam1-label">CAMERA 1 (c1)</span>
        <span class="badge" id="cam1-fps">-- FPS</span>
      </div>
      <div class="feed-container">
        <img id="stream-img-1" src="/api/cameras/stream/cam_1" alt="Camera 1 Stream">
      </div>
    </div>
  </div>

  <div class="grid-analytics">
    <!-- Panel 1: Emotion Probability Distribution -->
    <div class="card" style="padding: 16px;">
      <h2 style="font-size: 14px; margin-bottom: 12px; font-weight: 600;">System-Wide Observable Expression Distribution</h2>
      
      <div class="metrics-row">
        <div class="metric-pill">
          <div class="metric-title">ACTIVE FACES</div>
          <div class="metric-value" id="val-faces">0</div>
        </div>
        <div class="metric-pill">
          <div class="metric-title">DOMINANT</div>
          <div class="metric-value" id="val-emotion" style="color: var(--accent); text-transform: uppercase;">NONE</div>
        </div>
        <div class="metric-pill">
          <div class="metric-title">ENGAGEMENT</div>
          <div class="metric-value" id="val-engagement">0%</div>
        </div>
        <div class="metric-pill">
          <div class="metric-title">UNKNOWN / AMBIG.</div>
          <div class="metric-value" id="val-unknown" style="color: var(--warning);">0</div>
        </div>
      </div>

      <div id="emotion-bars"></div>
    </div>

    <!-- Panel 2: MediaPipe Facial Kinematics -->
    <div class="card" style="padding: 16px;">
      <h2 style="font-size: 14px; margin-bottom: 12px; font-weight: 600;">MediaPipe FACS Kinematics (AU)</h2>
      <p style="font-size: 11px; color: var(--text-muted); margin-bottom: 12px;">Observable facial muscle movement coefficients (decoupled from emotional inference):</p>
      
      <div class="kinematic-item">
        <div class="kinematic-header"><span>Smile Intensity (AU12)</span><span id="mp-smile">0%</span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar-mp-smile" style="width: 0%; background: #10B981;"></div></div>
      </div>
      <div class="kinematic-item">
        <div class="kinematic-header"><span>Brow Furrow (AU4)</span><span id="mp-brow-furrow">0%</span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar-mp-brow-furrow" style="width: 0%; background: #EF4444;"></div></div>
      </div>
      <div class="kinematic-item">
        <div class="kinematic-header"><span>Brow Raise (AU1+2)</span><span id="mp-brow-raise">0%</span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar-mp-brow-raise" style="width: 0%; background: #FBBF24;"></div></div>
      </div>
      <div class="kinematic-item">
        <div class="kinematic-header"><span>Eye Widening (AU5)</span><span id="mp-eye-widen">0%</span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar-mp-eye-widen" style="width: 0%; background: #38BDF8;"></div></div>
      </div>
      <div class="kinematic-item">
        <div class="kinematic-header"><span>Jaw Opening (AU26)</span><span id="mp-jaw-open">0%</span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar-mp-jaw-open" style="width: 0%; background: #A855F7;"></div></div>
      </div>
      <div class="kinematic-item">
        <div class="kinematic-header"><span>Blink / Eye Closure</span><span id="mp-blink">0%</span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar-mp-blink" style="width: 0%; background: #94A3B8;"></div></div>
      </div>
    </div>

    <!-- Panel 3: Hardware & Model Telemetry -->
    <div class="card" style="padding: 16px;">
      <h2 style="font-size: 14px; margin-bottom: 12px; font-weight: 600;">Engine Latency & Telemetry</h2>
      <div style="font-size: 12px; line-height: 2.0; font-family: 'JetBrains Mono', monospace;">
        <div><b>MODEL:</b> <span style="color: #C084FC;">EfficientNet-B0</span></div>
        <div><b>DETECTION:</b> <span id="tel-det-lat">0.0 ms</span></div>
        <div><b>INFERENCE:</b> <span id="tel-inf-lat">0.0 ms</span></div>
        <div><b>MEDIAPIPE:</b> <span id="tel-mp-lat">0.0 ms</span></div>
        <div><b>TOTAL LOOP:</b> <span id="tel-loop-lat">0.0 ms</span></div>
        <div style="border-top: 1px solid var(--border); margin: 6px 0;"></div>
        <div><b>CAM 0 FRAMES:</b> <span id="tel-c0-frames">0</span></div>
        <div><b>CAM 1 FRAMES:</b> <span id="tel-c1-frames">0</span></div>
        <div><b>CPU USAGE:</b> <span id="tel-cpu">0%</span></div>
        <div><b>RAM USAGE:</b> <span id="tel-ram">0%</span></div>
      </div>
    </div>

    <!-- Panel 4: Affect Alerts Sidebar -->
    <div class="card" style="padding: 16px;">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <h2 style="font-size: 14px; font-weight: 600;">🔔 Live Alerts Sidebar</h2>
        <span id="alert-badge" class="badge badge-normal">0 ALERTS</span>
      </div>
      <p style="font-size: 11px; color: var(--text-muted); margin-bottom: 12px;">
        Real-time notifications for sustained negative affect (&gt; 10s):
      </p>

      <div id="alerts-container">
        <div class="alert-empty">
          <div style="color: #10B981; font-weight: 600; margin-bottom: 4px;">✓ Normal Baseline</div>
          No prolonged sadness detected (&gt; 10s threshold).
        </div>
      </div>
    </div>
  </div>

  <div class="disclaimer-banner">
    <b>Scientific Disclaimer (Task 9):</b> Facial expression classifications represent algorithmic approximations of observable facial muscle configurations (Action Units) based on RGB pixel data. These estimates do not measure, assert, or verify ground-truth internal emotional states, thoughts, or psychological feelings.
  </div>

  <script>
    const EMOTION_COLORS = {{
      neutral: "#94A3B8",
      happy: "#10B981",
      sad: "#38BDF8",
      surprise: "#FBBF24",
      fear: "#A855F7",
      disgust: "#14B8A6",
      anger: "#EF4444",
      unknown: "#64748B"
    }};

    const container = document.getElementById("emotion-bars");
    const emotions = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "unknown"];
    
    // Build initial bar containers
    emotions.forEach(e => {{
      const div = document.createElement("div");
      div.className = "emotion-bar";
      div.innerHTML = `
        <div class="emotion-info">
          <span>${{e.toUpperCase()}}</span>
          <span id="pct-${{e}}">0%</span>
        </div>
        <div class="bar-bg">
          <div class="bar-fill" id="bar-${{e}}" style="width: 0%; background: ${{EMOTION_COLORS[e]}}"></div>
        </div>
      `;
      container.appendChild(div);
    }});

    // Populate camera selector dropdowns
    async function loadAvailableCameras(refresh = false) {{
      try {{
        const res = await fetch("/api/cameras/available" + (refresh ? "?refresh=true" : ""));
        const data = await res.json();
        const select0 = document.getElementById("select-cam0");
        const select1 = document.getElementById("select-cam1");
        select0.innerHTML = "";
        select1.innerHTML = "";

        const available = data.available_cameras || [];
        const current = data.current_sources || {{}};

        available.forEach(cam => {{
          const opt0 = document.createElement("option");
          opt0.value = cam.index;
          opt0.textContent = `${{cam.name}} (${{cam.resolution}})`;
          if (cam.index === current.cam_0) opt0.selected = true;
          select0.appendChild(opt0);

          const opt1 = document.createElement("option");
          opt1.value = cam.index;
          opt1.textContent = `${{cam.name}} (${{cam.resolution}})`;
          if (cam.index === current.cam_1) opt1.selected = true;
          select1.appendChild(opt1);
        }});
      }} catch (err) {{
        console.error("Failed to load available cameras:", err);
      }}
    }}

    // Apply quick camera preset
    async function applyPreset(c0, c1) {{
      const select0 = document.getElementById("select-cam0");
      const select1 = document.getElementById("select-cam1");
      if (select0) select0.value = c0;
      if (select1) select1.value = c1;
      await applyCameraSwitch(c0, c1);
    }}

    // Apply camera switch dynamically
    async function applyCameraSwitch(override0, override1) {{
      const c0 = override0 !== undefined ? override0 : parseInt(document.getElementById("select-cam0").value);
      const c1 = override1 !== undefined ? override1 : parseInt(document.getElementById("select-cam1").value);
      const statusSpan = document.getElementById("switch-status");
      statusSpan.textContent = "Switching cameras...";

      try {{
        const res = await fetch("/api/cameras/select", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ cam_0: c0, cam_1: c1 }})
        }});
        const data = await res.json();
        statusSpan.textContent = "✓ Switched!";
        setTimeout(() => statusSpan.textContent = "", 3000);

        // Force reload image stream sources
        const img0 = document.getElementById("stream-img-0");
        const img1 = document.getElementById("stream-img-1");
        img0.src = "/api/cameras/stream/cam_0?t=" + Date.now();
        img1.src = "/api/cameras/stream/cam_1?t=" + Date.now();
      }} catch (err) {{
        statusSpan.textContent = "Switch error!";
        console.error(err);
      }}
    }}

    let clientWebcamStream = null;
    let clientWebcamInterval = null;

    async function toggleBrowserWebcam() {{
      const btn = document.getElementById("btn-browser-cam");
      if (clientWebcamStream) {{
        clientWebcamStream.getTracks().forEach(t => t.stop());
        clientWebcamStream = null;
        clearInterval(clientWebcamInterval);
        btn.textContent = "🎥 Stream My Webcam";
        btn.classList.remove("active");
        return;
      }}

      try {{
        const stream = await navigator.mediaDevices.getUserMedia({{
          video: {{ width: {{ ideal: 640 }}, height: {{ ideal: 480 }} }}
        }});
        clientWebcamStream = stream;
        btn.textContent = "⏹ Stop Webcam Stream";
        btn.classList.add("active");

        const video = document.createElement("video");
        video.srcObject = stream;
        video.play();

        const canvas = document.createElement("canvas");
        canvas.width = 640;
        canvas.height = 480;
        const ctx = canvas.getContext("2d");

        let isPushing = false;
        clientWebcamInterval = setInterval(async () => {{
          if (isPushing || !clientWebcamStream || video.readyState < 2) return;
          isPushing = true;
          try {{
            ctx.drawImage(video, 0, 0, 640, 480);
            const b64 = canvas.toDataURL("image/jpeg", 0.55);
            await fetch("/api/cameras/push_frame", {{
              method: "POST",
              headers: {{ "Content-Type": "application/json" }},
              body: JSON.stringify({{ camera_id: "cam_0", image_base64: b64 }})
            }});
            await fetch("/api/cameras/push_frame", {{
              method: "POST",
              headers: {{ "Content-Type": "application/json" }},
              body: JSON.stringify({{ camera_id: "cam_1", image_base64: b64 }})
            }});
          }} catch (e) {{}}
          finally {{
            isPushing = false;
          }}
        }}, 100);
      }} catch (err) {{
        alert("Webcam access error: " + err.message);
      }}
    }}

    // View layout switcher
    function setViewMode(mode) {{
      const grid = document.getElementById("camera-grid");
      grid.className = "grid-cameras " + (mode === "dual" ? "" : mode);

      document.getElementById("btn-view-dual").className = "btn-toggle " + (mode === "dual" ? "active" : "");
      document.getElementById("btn-view-c0").className = "btn-toggle " + (mode === "single-cam-0" ? "active" : "");
      document.getElementById("btn-view-c1").className = "btn-toggle " + (mode === "single-cam-1" ? "active" : "");
    }}

    loadAvailableCameras();

    // Setup live WebSocket stream
    function connectWs() {{
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${{proto}}//${{window.location.host}}/ws/stream`);

      ws.onmessage = (event) => {{
        try {{
          const data = JSON.parse(event.data);
          const an = data.analytics || {{}};
          const dist = an.distribution || {{}};
          const cams = data.cameras || {{}};
          const sys = data.system || {{}};
          const tel = data.telemetry || {{}};

          // Update metrics
          document.getElementById("val-faces").textContent = an.total_faces || 0;
          document.getElementById("val-emotion").textContent = (an.dominant_expression || "none").toUpperCase();
          document.getElementById("val-engagement").textContent = Math.round((an.engagement_score || 0) * 100) + "%";
          document.getElementById("val-unknown").textContent = an.unknown_count || 0;

          // Update emotion distribution bars
          emotions.forEach(e => {{
            const val = Math.round((dist[e] || 0) * 100);
            const elPct = document.getElementById(`pct-${{e}}`);
            const elBar = document.getElementById(`bar-${{e}}`);
            if (elPct) elPct.textContent = val + "%";
            if (elBar) elBar.style.width = val + "%";
          }});

          // Update MediaPipe Kinematics from active track
          let foundBlendshapes = false;
          if (an.cameras) {{
            for (const cid in an.cameras) {{
              const faces = an.cameras[cid].faces || [];
              if (faces.length > 0 && faces[0].blendshapes) {{
                const bs = faces[0].blendshapes;
                foundBlendshapes = true;
                const sm = Math.round((bs.smile || 0) * 100);
                const bf = Math.round((bs.brow_furrow || 0) * 100);
                const br = Math.round((bs.brow_raise || 0) * 100);
                const ew = Math.round((bs.eye_widen || 0) * 100);
                const jo = Math.round((bs.jaw_open || 0) * 100);
                const bl = Math.round((bs.eye_blink || 0) * 100);

                document.getElementById("mp-smile").textContent = sm + "%";
                document.getElementById("bar-mp-smile").style.width = sm + "%";
                document.getElementById("mp-brow-furrow").textContent = bf + "%";
                document.getElementById("bar-mp-brow-furrow").style.width = bf + "%";
                document.getElementById("mp-brow-raise").textContent = br + "%";
                document.getElementById("bar-mp-brow-raise").style.width = br + "%";
                document.getElementById("mp-eye-widen").textContent = ew + "%";
                document.getElementById("bar-mp-eye-widen").style.width = ew + "%";
                document.getElementById("mp-jaw-open").textContent = jo + "%";
                document.getElementById("bar-mp-jaw-open").style.width = jo + "%";
                document.getElementById("mp-blink").textContent = bl + "%";
                document.getElementById("bar-mp-blink").style.width = bl + "%";
                break;
              }}
            }}
          }}
          if (!foundBlendshapes) {{
            ["smile", "brow-furrow", "brow-raise", "eye-widen", "jaw-open", "blink"].forEach(k => {{
              const p = document.getElementById(`mp-${{k}}`);
              const b = document.getElementById(`bar-mp-${{k}}`);
              if (p) p.textContent = "0%";
              if (b) b.style.width = "0%";
            }});
          }}

          // Update Latency Telemetry
          if (tel.detection_latency_ms !== undefined) {{
            document.getElementById("tel-det-lat").textContent = tel.detection_latency_ms + " ms";
            document.getElementById("tel-inf-lat").textContent = tel.inference_latency_ms + " ms";
            document.getElementById("tel-mp-lat").textContent = tel.mediapipe_latency_ms + " ms";
            document.getElementById("tel-loop-lat").textContent = tel.total_loop_ms + " ms";
          }}

          // Update camera badges
          if (cams.cam_0) {{
            document.getElementById("cam0-fps").textContent = cams.cam_0.measured_fps + " FPS";
            document.getElementById("tel-c0-frames").textContent = cams.cam_0.total_frames || 0;
          }}
          if (cams.cam_1) {{
            document.getElementById("cam1-fps").textContent = cams.cam_1.measured_fps + " FPS";
            document.getElementById("tel-c1-frames").textContent = cams.cam_1.total_frames || 0;
          }}

          document.getElementById("tel-cpu").textContent = (sys.cpu_percent || 0) + "%";
          document.getElementById("tel-ram").textContent = (sys.memory_percent || 0) + "%";
          document.getElementById("sys-telemetry").textContent = "Connected (10 Hz live telemetry)";

          // Update Live Alerts Sidebar
          const alerts = an.alerts || [];
          const alertBadge = document.getElementById("alert-badge");
          const alertsContainer = document.getElementById("alerts-container");

          if (alertBadge && alertsContainer) {{
            if (alerts.length > 0) {{
              alertBadge.className = "badge badge-alert";
              alertBadge.textContent = `⚠️ ${{alerts.length}} ALERT${{alerts.length > 1 ? 'S' : ''}}`;

              alertsContainer.innerHTML = "";
              alerts.forEach(al => {{
                const div = document.createElement("div");
                div.className = "alert-card sadness";
                div.innerHTML = `
                  <div class="alert-card-title">
                    <span>⚠️</span>
                    <span>PROLONGED SADNESS DETECTED</span>
                  </div>
                  <div class="alert-card-msg">
                    <b>Subject ${{al.track_id}}</b> on <b>${{al.camera_id.toUpperCase()}}</b> has been continuously <b>SAD</b> for <span style="color: #F87171; font-weight: 700;">${{al.duration_seconds}}s</span>.
                  </div>
                  <div class="alert-card-meta">
                    Threshold: &gt; 10.0s • Sustained Affect Alert
                  </div>
                `;
                alertsContainer.appendChild(div);
              }});
            }} else {{
              alertBadge.className = "badge badge-normal";
              alertBadge.textContent = "0 ALERTS";
              alertsContainer.innerHTML = `
                <div class="alert-empty">
                  <div style="color: #10B981; font-weight: 600; margin-bottom: 4px;">✓ Normal Baseline</div>
                  No prolonged sadness detected (&gt; 10s threshold).
                </div>
              `;
            }}
          }}
        }} catch(err) {{
          console.error(err);
        }}
      }};

      ws.onclose = () => {{
        document.getElementById("sys-telemetry").textContent = "Reconnecting WebSocket...";
        setTimeout(connectWs, 2000);
      }};
    }}

    connectWs();
  </script>
</body>
</html>
"""
    return html_content
