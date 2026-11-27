"""
DualCam AI - Environment Verification Script
Validates system, Python runtime, OpenCV build details, and platform detection.
"""

import os
import platform
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.platform import PlatformDetector, PlatformType
from backend.app.core.config import get_config


def main():
    print("=" * 60)
    print(" DUALCAM AI - ENVIRONMENT VERIFICATION")
    print("=" * 60)

    # 1. Operating System & Platform Detection
    plat = PlatformDetector.detect_platform()
    summary = PlatformDetector.get_system_summary()
    print(f"Detected Platform:      {plat.value.upper()}")
    print(f"OS System:              {summary['os']} ({summary['architecture']})")
    print(f"OS Release/Version:     {summary['os_release']} / {summary['os_version']}")
    print(f"Is Windows:             {summary['is_windows']}")
    print(f"Is NVIDIA Jetson:       {summary['is_jetson']}")
    print(f"Python Executable:      {sys.executable}")
    print(f"Python Version:         {summary['python_version']}")

    # 2. Dependency checks
    print("\n--- Core Dependencies ---")
    try:
        import numpy as np
        print(f"NumPy Version:          {np.__version__} [OK]")
    except ImportError as e:
        print(f"NumPy:                  MISSING ({e})")

    try:
        import cv2
        print(f"OpenCV Version:         {cv2.__version__} [OK]")
        
        # Check available backends
        build_info = cv2.getBuildInformation()
        has_dshow = "DirectShow: YES" in build_info
        has_msmf = "Media Foundation: YES" in build_info
        has_v4l = "V4L/V4L2: YES" in build_info
        has_gstreamer = "GStreamer: YES" in build_info
        print(f"  - DirectShow:         {'YES' if has_dshow else 'NO/UNAVAILABLE'}")
        print(f"  - Media Foundation:   {'YES' if has_msmf else 'NO/UNAVAILABLE'}")
        print(f"  - V4L / V4L2:         {'YES' if has_v4l else 'NO/UNAVAILABLE'}")
        print(f"  - GStreamer:          {'YES' if has_gstreamer else 'NO/UNAVAILABLE'}")
    except ImportError as e:
        print(f"OpenCV:                 MISSING ({e})")

    try:
        import yaml
        print(f"PyYAML Version:         {yaml.__version__} [OK]")
    except ImportError as e:
        print(f"PyYAML:                 MISSING ({e})")

    try:
        import pydantic
        print(f"Pydantic Version:       {pydantic.__version__} [OK]")
    except ImportError as e:
        print(f"Pydantic:               MISSING ({e})")

    try:
        import psutil
        cpu_count = psutil.cpu_count(logical=True)
        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
        print(f"System Hardware:        {cpu_count} CPU threads, {ram_gb} GB RAM [OK]")
    except ImportError:
        pass

    # 3. Configuration loading
    print("\n--- Configuration Integrity ---")
    try:
        config = get_config()
        app_name = config.get("application.name")
        version = config.get("application.version")
        target_fps = config.get("camera.fps")
        target_res = f"{config.get('camera.width')}x{config.get('camera.height')}"
        print(f"Loaded Application:     {app_name} v{version}")
        print(f"Default Resolution:     {target_res} @ {target_fps} FPS")
        print(f"Config Status:          LOADED SUCCESSFULLY [OK]")
    except Exception as e:
        print(f"Config Loading Error:   {e} [FAIL]")

    print("=" * 60)
    print(" VERIFICATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
