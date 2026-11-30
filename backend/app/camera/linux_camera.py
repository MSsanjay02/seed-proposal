"""
Linux/Jetson Camera Adapter using V4L2 or GStreamer pipeline.
Adheres to the same CameraInterface abstraction as Windows.
"""

import logging
import threading
import time
from typing import Optional, Dict, Any
import cv2
import numpy as np

from backend.app.camera.interfaces import CameraInterface, CameraStatus, FrameData

logger = logging.getLogger("DualCam.LinuxCamera")


class LinuxCameraAdapter(CameraInterface):
    """
    Linux / NVIDIA Jetson camera adapter.
    Supports native V4L2 devices (/dev/video*) or hardware-accelerated GStreamer pipelines (nvv4l2camerasrc).
    """

    def __init__(
        self,
        camera_id: str,
        device_path: str = "/dev/video0",
        gstreamer_pipeline: Optional[str] = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend_type: str = "v4l2",
        auto_reconnect: bool = True,
        reconnect_delay: float = 2.0,
        max_reconnect_attempts: int = 10,
    ):
        self.camera_id = camera_id
        self.device_path = device_path
        self.gstreamer_pipeline = gstreamer_pipeline
        self.width = width
        self.height = height
        self.target_fps = fps
        self.backend_type = backend_type.lower()
        self.auto_reconnect = auto_reconnect
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts

        self._status = CameraStatus.DISCONNECTED
        self._cap: Optional[cv2.VideoCapture] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_frame: Optional[FrameData] = None
        self._frame_counter = 0

        self._fps_measuring_start = time.time()
        self._fps_frame_count = 0
        self._measured_fps = 0.0
        self._dropped_frames = 0
        self._last_successful_read = 0.0
        self._error_message: Optional[str] = None

    def _build_gstreamer_pipeline(self) -> str:
        if self.gstreamer_pipeline:
            return self.gstreamer_pipeline
        # Default Jetson V4L2 hardware pipeline
        return (
            f"v4l2src device={self.device_path} io-mode=2 ! "
            f"video/x-raw, width={self.width}, height={self.height}, framerate={self.target_fps}/1 ! "
            f"videoconvert ! appsink drop=true sync=false"
        )

    def connect(self) -> bool:
        with self._lock:
            if self._status == CameraStatus.CONNECTED:
                return True

            self._status = CameraStatus.CONNECTING
            logger.info(
                f"[{self.camera_id}] Connecting to Linux camera {self.device_path} ({self.backend_type})..."
            )

            if self.backend_type == "gstreamer":
                pipeline = self._build_gstreamer_pipeline()
                logger.info(f"[{self.camera_id}] Launching GStreamer: {pipeline}")
                cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            else:
                cap = cv2.VideoCapture(self.device_path, cv2.CAP_V4L2)

            if not cap.isOpened():
                self._status = CameraStatus.ERROR
                self._error_message = f"Failed to open Linux camera device at {self.device_path}"
                logger.error(f"[{self.camera_id}] {self._error_message}")
                return False

            if self.backend_type != "gstreamer":
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            ret, test_frame = cap.read()
            if not ret or test_frame is None or test_frame.size == 0:
                cap.release()
                self._status = CameraStatus.ERROR
                self._error_message = f"Opened {self.device_path} but failed to capture test frame."
                logger.error(f"[{self.camera_id}] {self._error_message}")
                return False

            self._cap = cap
            self._status = CameraStatus.CONNECTED
            self._error_message = None
            self._last_successful_read = time.time()
            logger.info(f"[{self.camera_id}] Connected successfully to {self.device_path}.")

            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._capture_worker,
                name=f"Worker-{self.camera_id}",
                daemon=True,
            )
            self._worker_thread.start()
            return True

    def _capture_worker(self) -> None:
        consecutive_failures = 0
        max_consecutive_failures = 15

        while not self._stop_event.is_set():
            if not self._cap or not self._cap.isOpened():
                time.sleep(0.05)
                continue

            ret, frame = self._cap.read()
            now = time.time()

            if not ret or frame is None or frame.size == 0:
                consecutive_failures += 1
                self._dropped_frames += 1
                if consecutive_failures >= max_consecutive_failures:
                    logger.warning(
                        f"[{self.camera_id}] Lost video signal from {self.device_path}."
                    )
                    self._status = CameraStatus.ERROR
                    if self.auto_reconnect:
                        self._trigger_reconnect()
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            self._frame_counter += 1
            self._fps_frame_count += 1
            self._last_successful_read = now

            elapsed = now - self._fps_measuring_start
            if elapsed >= 1.0:
                self._measured_fps = round(self._fps_frame_count / elapsed, 1)
                self._fps_measuring_start = now
                self._fps_frame_count = 0

            h, w = frame.shape[:2]
            frame_data = FrameData(
                camera_id=self.camera_id,
                frame_id=self._frame_counter,
                timestamp=now,
                image=frame,
                width=w,
                height=h,
                fps=self._measured_fps,
                is_valid=True,
            )

            with self._lock:
                self._latest_frame = frame_data

    def set_client_frame(self, frame_bgr: np.ndarray) -> None:
        """Allows browser clients (e.g. Vercel frontend) to push live client-side frames."""
        now = time.time()
        h, w = frame_bgr.shape[:2]
        self._frame_counter += 1
        self._status = CameraStatus.CONNECTED
        with self._lock:
            self._latest_frame = FrameData(
                camera_id=self.camera_id,
                frame_id=self._frame_counter,
                timestamp=now,
                image=frame_bgr,
                width=w,
                height=h,
                fps=30.0,
                is_valid=True,
            )

    def read_frame(self) -> FrameData:
        with self._lock:
            if self._latest_frame is not None:
                return self._latest_frame

        return FrameData(
            camera_id=self.camera_id,
            frame_id=0,
            timestamp=time.time(),
            image=None,
            width=self.width,
            height=self.height,
            fps=0.0,
            is_valid=False,
            error_message="No frame available yet.",
        )

    def get_status(self) -> CameraStatus:
        return self._status

    def _trigger_reconnect(self) -> None:
        reconnect_thread = threading.Thread(
            target=self.reconnect,
            name=f"Reconnect-{self.camera_id}",
            daemon=True,
        )
        reconnect_thread.start()

    def reconnect(self) -> bool:
        logger.info(f"[{self.camera_id}] Initiating Linux camera reconnection...")
        self._status = CameraStatus.RECONNECTING
        self._stop_event.set()
        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

        for attempt in range(1, self.max_reconnect_attempts + 1):
            time.sleep(self.reconnect_delay)
            if self.connect():
                return True

        self._status = CameraStatus.ERROR
        self._error_message = f"Failed to reconnect after {self.max_reconnect_attempts} attempts."
        return False

    def release(self) -> None:
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)

        with self._lock:
            if self._cap:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._status = CameraStatus.DISCONNECTED
            self._latest_frame = None

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "status": self._status.value,
            "device_path": self.device_path,
            "backend": self.backend_type,
            "measured_fps": self._measured_fps,
            "target_fps": self.target_fps,
            "total_frames": self._frame_counter,
            "dropped_frames": self._dropped_frames,
            "last_read_seconds_ago": round(time.time() - self._last_successful_read, 2)
            if self._last_successful_read > 0
            else None,
            "error": self._error_message,
        }
