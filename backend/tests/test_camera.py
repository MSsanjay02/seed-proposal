"""Unit tests for camera interfaces and data contracts."""

import time
import numpy as np
import pytest

from backend.app.camera.interfaces import (
    CameraInterface,
    CameraStatus,
    FrameData,
)
from backend.app.camera.camera_manager import CameraManager


def test_frame_data_contract():
    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame = FrameData(
        camera_id="cam_0",
        frame_id=1,
        timestamp=time.time(),
        image=dummy_img,
        width=1280,
        height=720,
        fps=30.0,
        is_valid=True,
    )

    assert frame.camera_id == "cam_0"
    assert frame.is_valid is True
    assert frame.image.shape == (720, 1280, 3)
    assert frame.width == 1280
    assert frame.height == 720


def test_camera_manager_initialization():
    manager = CameraManager()
    assert len(manager.cameras) == 2
    assert "cam_0" in manager.cameras
    assert "cam_1" in manager.cameras

    statuses = manager.get_status()
    for cam_id, status in statuses.items():
        assert status == CameraStatus.DISCONNECTED

    metrics = manager.get_metrics()
    assert "cam_0" in metrics
    assert "cam_1" in metrics


def test_mirror_camera_adapter():
    from backend.app.camera.camera_manager import MirrorCameraAdapter
    from backend.app.camera.synthetic_camera import SyntheticCameraAdapter

    parent = SyntheticCameraAdapter(camera_id="cam_0")
    parent.connect()
    mirror = MirrorCameraAdapter(camera_id="cam_1", parent_adapter=parent)

    assert mirror.connect() is True
    assert mirror.get_status() == CameraStatus.CONNECTED

    frame = mirror.read_frame()
    assert frame.camera_id == "cam_1"
    assert frame.is_valid is True
    assert frame.image is not None

    metrics = mirror.get_metrics()
    assert metrics["is_mirror"] is True
    assert metrics["camera_id"] == "cam_1"

    parent.release()
