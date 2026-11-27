"""
DualCam AI - Camera Verification & Simultaneous Capture Test
1. Scans and enumerates available hardware camera indices.
2. Initializes both primary and secondary cameras simultaneously via CameraManager.
3. Streams for 5 seconds to verify concurrent capture and measure real-time FPS on both.
4. Saves sample frames to verify visual image integrity.
"""

import os
import sys
import time
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.platform import PlatformDetector
from backend.app.camera.camera_manager import CameraManager
from backend.app.camera.interfaces import CameraStatus


def scan_available_cameras(max_devices: int = 4):
    print("Scanning available video capture devices...")
    available = []
    is_windows = PlatformDetector.is_windows()
    backend = cv2.CAP_DSHOW if is_windows else cv2.CAP_V4L2

    for index in range(max_devices):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(index, cv2.CAP_ANY)

        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                print(f"  [Found Device] Index {index}: Default {w}x{h} @ {fps} FPS")
                available.append(index)
            cap.release()
    return available


def test_dual_camera_simultaneous():
    print("\n" + "=" * 60)
    print(" SIMULTANEOUS DUAL-CAMERA CAPTURE VERIFICATION")
    print("=" * 60)

    output_dir = PROJECT_ROOT / "temp_test_captures"
    output_dir.mkdir(parents=True, exist_ok=True)

    manager = CameraManager()
    print(f"Configured cameras: {list(manager.cameras.keys())}")

    print("Attempting to connect and start capture workers concurrently...")
    results = manager.start()

    all_started = all(results.values())
    print(f"Camera start results: {results}")

    if not all_started:
        print("\n[WARNING] Not all cameras could connect simultaneously!")
        for cid, status in manager.get_status().items():
            print(f"  {cid}: Status = {status.value}")
        manager.stop()
        return False

    print("\nStreaming both cameras simultaneously for 5.0 seconds...")
    start_time = time.time()
    frames_received = {cid: 0 for cid in manager.cameras.keys()}
    sample_saved = {cid: False for cid in manager.cameras.keys()}

    while time.time() - start_time < 5.0:
        frames = manager.get_all_frames()
        for cid, frame_data in frames.items():
            if frame_data.is_valid and frame_data.image is not None:
                frames_received[cid] += 1
                if not sample_saved[cid]:
                    out_path = output_dir / f"{cid}_sample.jpg"
                    cv2.imwrite(str(out_path), frame_data.image)
                    sample_saved[cid] = True
                    print(f"  Saved sample frame for [{cid}] -> {out_path.name} ({frame_data.width}x{frame_data.height})")
        time.sleep(0.03)  # poll at ~30Hz

    duration = time.time() - start_time
    print(f"\nCompleted capture test in {duration:.2f} seconds.")

    metrics = manager.get_metrics()
    print("\n--- Live Camera Capture Metrics ---")
    for cid, m in metrics.items():
        print(
            f"  Camera [{cid}]:\n"
            f"    - Status:         {m['status']}\n"
            f"    - Measured FPS:   {m['measured_fps']} FPS\n"
            f"    - Total Frames:   {m['total_frames']} frames\n"
            f"    - Dropped:        {m['dropped_frames']} frames\n"
            f"    - Read Poll Count:{frames_received[cid]} samples\n"
        )

    manager.stop()
    print("Both cameras cleanly released.")

    # Validation criteria: both cameras must have captured frames concurrently
    success = all(frames_received[cid] > 10 for cid in manager.cameras.keys())
    if success:
        print("\n>>> DUAL-CAMERA SIMULTANEOUS CAPTURE TEST PASSED! <<<")
    else:
        print("\n>>> DUAL-CAMERA SIMULTANEOUS CAPTURE TEST FAILED! <<<")

    return success


def main():
    print("=" * 60)
    print(" DUALCAM AI - CAMERA VERIFICATION")
    print("=" * 60)

    devices = scan_available_cameras(max_devices=4)
    print(f"Accessible camera indices: {devices}\n")

    if len(devices) < 2:
        print(f"[NOTE] Found {len(devices)} accessible camera(s). At least 2 cameras are required for simultaneous physical capture.")

    success = test_dual_camera_simultaneous()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
