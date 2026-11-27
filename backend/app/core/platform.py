"""
Platform detection and hardware capability verification.
Maintains cross-platform abstraction without importing platform-specific APIs into core logic.
"""

import os
import platform
import sys
from enum import Enum
from typing import Dict, Any


class PlatformType(str, Enum):
    WINDOWS = "windows"
    JETSON = "jetson"
    LINUX_GENERIC = "linux"
    UNKNOWN = "unknown"


class PlatformDetector:
    """Detects running OS, hardware acceleration capabilities, and execution environment."""

    @staticmethod
    def get_os_name() -> str:
        return platform.system().lower()

    @staticmethod
    def is_windows() -> bool:
        return platform.system().lower() == "windows"

    @staticmethod
    def is_jetson() -> bool:
        """
        Check for NVIDIA Jetson hardware markers.
        Never assume Linux is Jetson without verifying Tegra markers.
        """
        if platform.system().lower() != "linux":
            return False

        # Check for Jetson/Tegra release file
        if os.path.exists("/etc/nv_tegra_release"):
            return True

        # Check device-tree model
        compat_path = "/proc/device-tree/compatible"
        if os.path.exists(compat_path):
            try:
                with open(compat_path, "r", errors="ignore") as f:
                    content = f.read().lower()
                    if "tegra" in content or "jetson" in content:
                        return True
            except Exception:
                pass

        return False

    @classmethod
    def detect_platform(cls) -> PlatformType:
        if cls.is_windows():
            return PlatformType.WINDOWS
        elif cls.is_jetson():
            return PlatformType.JETSON
        elif platform.system().lower() == "linux":
            return PlatformType.LINUX_GENERIC
        return PlatformType.UNKNOWN

    @classmethod
    def get_system_summary(cls) -> Dict[str, Any]:
        return {
            "platform": cls.detect_platform().value,
            "os": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "architecture": platform.machine(),
            "python_version": sys.version.split()[0],
            "is_windows": cls.is_windows(),
            "is_jetson": cls.is_jetson(),
        }
