"""
DualCam AI - System Profiler & Performance Audit
Measures CPU, Memory, Frame Rates, Inference Latency, and Detection Latency.
"""

import time
import sys
from pathlib import Path
import psutil
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app.core.platform import PlatformDetector
from backend.app.camera.camera_manager import CameraManager
from backend.app.detection.face_detector import FaceDetector
from backend.app.inference.expression_classifier import ExpressionClassifier
from backend.app.tracking.face_tracker import FaceTracker


def profile_pipeline():
    print("=" * 60)
    print(" DUALCAM AI - COMPONENT LATENCY & RESOURCE PROFILE")
    print("=" * 60)

    # 1. System Baseline
    vm = psutil.virtual_memory()
    print(f"System CPU Cores: {psutil.cpu_count(logical=True)} logical, {psutil.cpu_count(logical=False)} physical")
    print(f"System RAM Total: {vm.total / (1024**3):.2f} GB | Available: {vm.available / (1024**3):.2f} GB ({vm.percent}% used)")

    # 2. Benchmark Face Detection Latency (YuNet on 1280x720 vs 640x360 vs 320x180)
    print("\n--- 1. Face Detector Latency (YuNet) ---")
    detector = FaceDetector()
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    # Warmup
    for _ in range(5):
        detector.detect(dummy_frame)

    # Benchmark 20 iterations
    t0 = time.time()
    for _ in range(20):
        detector.detect(dummy_frame)
    avg_det_time = (time.time() - t0) / 20.0 * 1000
    print(f"YuNet Detection Latency (720p frame): {avg_det_time:.2f} ms ({1000/avg_det_time:.1f} detections/sec)")

    # 3. Benchmark ONNX FERPlus Inference Latency
    print("\n--- 2. Expression Classifier Latency (ONNX FERPlus) ---")
    classifier = ExpressionClassifier()
    dummy_crop = np.random.randint(0, 255, (120, 120, 3), dtype=np.uint8)

    # Warmup
    for _ in range(5):
        classifier.classify_crop(dummy_crop)

    t0 = time.time()
    for _ in range(50):
        classifier.classify_crop(dummy_crop)
    avg_inf_time = (time.time() - t0) / 50.0 * 1000
    print(f"ONNX FERPlus Inference Latency: {avg_inf_time:.2f} ms ({1000/avg_inf_time:.1f} inferences/sec)")

    # 4. Benchmark Tracking Latency
    print("\n--- 3. Face Tracker Latency ---")
    tracker = FaceTracker()
    from backend.app.detection.face_detector import DetectedFace
    mock_detections = [
        DetectedFace(bbox=(100, 100, 150, 150), confidence=0.9),
        DetectedFace(bbox=(400, 200, 160, 160), confidence=0.88),
    ]
    t0 = time.time()
    for _ in range(100):
        tracker.update(mock_detections)
    avg_track_time = (time.time() - t0) / 100.0 * 1000
    print(f"Face Tracker Latency (2 tracks): {avg_track_time:.3f} ms")

    # 5. JPEG Encoding Latency (for streaming)
    print("\n--- 4. JPEG Compression Latency ---")
    t0 = time.time()
    for _ in range(50):
        cv2.imencode(".jpg", dummy_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    avg_jpeg_time = (time.time() - t0) / 50.0 * 1000
    print(f"JPEG Encoding Latency (1280x720, Q=75): {avg_jpeg_time:.2f} ms ({1000/avg_jpeg_time:.1f} fps)")

    print("\n--- 5. Process Resource Consumption ---")
    current_proc = psutil.Process()
    print(f"Profiler Process RSS RAM: {current_proc.memory_info().rss / (1024**2):.2f} MB")

    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'cpu_percent', 'memory_percent']):
        try:
            cmd = " ".join(proc.info['cmdline'] or [])
            if "uvicorn" in cmd:
                rss = proc.memory_info().rss / (1024**2)
                cpu = proc.cpu_percent(interval=0.5)
                print(f"Uvicorn Server PID {proc.info['pid']}: CPU: {cpu}% | RAM: {rss:.2f} MB ({proc.info['memory_percent']:.1f}%)")
        except Exception:
            pass

    print("=" * 60)


if __name__ == "__main__":
    profile_pipeline()
