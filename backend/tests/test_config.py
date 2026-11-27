"""Unit tests for configuration loading and inheritance."""

from pathlib import Path
from backend.app.core.config import AppConfig, deep_merge


def test_deep_merge():
    base = {"app": {"name": "Test", "port": 8000}, "debug": False}
    override = {"app": {"port": 9000}, "debug": True}
    merged = deep_merge(base, override)

    assert merged["app"]["name"] == "Test"
    assert merged["app"]["port"] == 9000
    assert merged["debug"] is True


def test_config_loading():
    config = AppConfig()
    assert config.get("application.name") == "DualCam AI"
    assert config.get("camera.fps") == 30
    assert config.get("camera.dual_mode") is True
    assert "camera_0" in config.get("camera.cameras")
    assert "camera_1" in config.get("camera.cameras")


def test_forced_platform_config():
    win_config = AppConfig(forced_platform="windows")
    assert win_config.get("platform.name") == "windows"

    jetson_config = AppConfig(forced_platform="jetson")
    assert jetson_config.get("platform.name") == "jetson"
    assert jetson_config.get("inference.backend") == "tensorrt"
