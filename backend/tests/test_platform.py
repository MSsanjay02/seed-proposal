"""Unit tests for platform detection."""

import platform
from backend.app.core.platform import PlatformDetector, PlatformType


def test_platform_detection_consistency():
    current_os = platform.system().lower()
    detected = PlatformDetector.detect_platform()

    if current_os == "windows":
        assert detected == PlatformType.WINDOWS
        assert PlatformDetector.is_windows() is True
        assert PlatformDetector.is_jetson() is False
    elif current_os == "linux":
        assert detected in (PlatformType.JETSON, PlatformType.LINUX_GENERIC)


def test_system_summary():
    summary = PlatformDetector.get_system_summary()
    assert "platform" in summary
    assert "os" in summary
    assert "python_version" in summary
    assert "is_windows" in summary
    assert "is_jetson" in summary
