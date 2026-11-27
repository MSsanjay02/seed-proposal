"""API and endpoint tests for FastAPI server."""

from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from backend.app.api.main import app


def test_api_endpoints():
    mock_cameras = [{"index": 0, "name": "Test Webcam (Index 0)", "resolution": "1280x720", "fps": 30.0}]
    with patch("backend.app.api.main.PipelineService.start", return_value={"cam_0": True, "cam_1": True}), \
         patch("backend.app.api.main.PipelineService.stop"), \
         patch("backend.app.api.main.CameraManager.scan_hardware_cameras", return_value=mock_cameras):
        with TestClient(app) as client:
            # 1. Health endpoint
            res = client.get("/api/health")
            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "healthy"
            assert "EfficientNet-B0" in data["model"]

            # 2. Model benchmark endpoint
            res_bm = client.get("/api/model/benchmark")
            assert res_bm.status_code == 200
            bm_data = res_bm.json()
            assert "EmotiEffLib" in bm_data["selected_model"]
            assert "ONNX FERPlus" in bm_data["models"]

            # 3. Available cameras endpoint
            res_cam = client.get("/api/cameras/available")
            assert res_cam.status_code == 200

            # 4. Root dashboard HTML
            res_ui = client.get("/")
            assert res_ui.status_code == 200
            assert "DualCam AI V2" in res_ui.text
            assert "MediaPipe FACS Kinematics" in res_ui.text

