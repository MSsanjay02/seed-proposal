"""
Windows Camera Adapter using DirectShow / MSMF backends.
Implements non-blocking background capture worker and auto-reconnection.
"""

import logging
import queue
import threading
import time
from typing import Optional, Dict, Any
import cv2
import numpy as np

from backend.app.camera.interfaces import CameraInterface, CameraStatus, FrameData

logger = logging.getLogger("DualCam.WindowsCamera")

# Global DirectShow COM lock to serialize filter graph allocation across threads
_DSHOW_LOCK = threading.Lock()


class WindowsCameraAdapter(CameraInterface):
    """
    Windows-specific camera adapter utilizing OpenCV DirectShow (CAP_DSHOW) or MSMF.
    Runs an isolated capture thread per camera to guarantee real-time latency and
    prevent USB queue lag.
    """

    def __init__(
        self,
        camera_id: str,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        api_preference: str = "dshow",
        auto_reconnect: bool = True,
        reconnect_delay: float = 2.0,
        max_reconnect_attempts: int = 10,
    ):
        self.camera_id = camera_id
        self.index = index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.api_preference = api_preference.lower()
        self.auto_reconnect = auto_reconnect
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts

        self._status = CameraStatus.DISCONNECTED
        self._cap: Optional[cv2.VideoCapture] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Double-buffer / latest frame store
        self._latest_frame: Optional[FrameData] = None
        self._frame_counter = 0

        # Performance metrics
        self._fps_measuring_start = time.time()
        self._fps_frame_count = 0
        self._measured_fps = 0.0
        self._dropped_frames = 0
        self._last_successful_read = 0.0
        self._error_message: Optional[str] = None

    def _get_cv_backend(self) -> int:
        if self.api_preference == "dshow":
            return cv2.CAP_DSHOW
        elif self.api_preference == "msmf":
            return cv2.CAP_MSMF
        return cv2.CAP_ANY

    def connect(self) -> bool:
        with self._lock:
            if self._status == CameraStatus.CONNECTED:
                return True

            self._status = CameraStatus.CONNECTING
            logger.info(
                f"[{self.camera_id}] Connecting to camera index {self.index} with backend {self.api_preference}..."
            )

            try:
                backend = self._get_cv_backend()
                with _DSHOW_LOCK:
                    cap = cv2.VideoCapture(self.index, backend)

                    if not cap.isOpened():
                        self._status = CameraStatus.ERROR
                        self._error_message = f"Failed to open video capture device at index {self.index}"
                        logger.error(f"[{self.camera_id}] {self._error_message}")
                        return False

                    # Configure resolution safely without redundant DirectShow filter graph rebuilds
                    try:
                        cur_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        cur_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        if cur_w != self.width or cur_h != self.height:
                            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    except Exception as e:
                        logger.warning(f"[{self.camera_id}] Could not configure resolution on index {self.index}: {e}")

                    # Read test frame to verify sensor stream
                    ret, test_frame = cap.read()
                    if not ret or test_frame is None or test_frame.size == 0:
                        cap.release()
                        self._status = CameraStatus.ERROR
                        self._error_message = f"Opened device {self.index} but failed to read initial frame."
                        logger.error(f"[{self.camera_id}] {self._error_message}")
                        return False

                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_fps = cap.get(cv2.CAP_PROP_FPS)

                self._cap = cap
                self._status = CameraStatus.CONNECTED
                self._error_message = None
                self._last_successful_read = time.time()

                # Seed initial frame immediately so read_frame() is valid with zero latency
                self._latest_frame = FrameData(
                    camera_id=self.camera_id,
                    frame_id=1,
                    timestamp=self._last_successful_read,
                    image=test_frame,
                    width=test_frame.shape[1],
                    height=test_frame.shape[0],
                    fps=actual_fps if actual_fps > 0 else float(self.target_fps),
                    is_valid=True,
                )

                logger.info(
                    f"[{self.camera_id}] Successfully connected. Resolution: {actual_w}x{actual_h}, Target FPS: {actual_fps}"
                )

                # Start dedicated capture worker thread
                self._stop_event.clear()
                self._worker_thread = threading.Thread(
                    target=self._capture_worker,
                    name=f"Worker-{self.camera_id}",
                    daemon=True,
                )
                self._worker_thread.start()
                return True
            except Exception as e:
                self._status = CameraStatus.ERROR
                self._error_message = f"Exception opening camera {self.index}: {e}"
                logger.error(f"[{self.camera_id}] {self._error_message}")
                return False

    def _capture_worker(self) -> None:
        """Dedicated background thread reading frames as fast as delivered by driver."""
        logger.debug(f"[{self.camera_id}] Capture worker thread started.")
        consecutive_failures = 0
        max_consecutive_failures = 15

        while not self._stop_event.is_set():
            try:
                if not self._cap or not self._cap.isOpened():
                    time.sleep(0.05)
                    continue

                ret, frame = self._cap.read()
            except Exception as e:
                logger.warning(f"[{self.camera_id}] Driver read exception: {e}")
                time.sleep(0.02)
                continue

            now = time.time()

            if not ret or frame is None or frame.size == 0:
                consecutive_failures += 1
                self._dropped_frames += 1
                if consecutive_failures >= max_consecutive_failures:
                    logger.warning(
                        f"[{self.camera_id}] Lost video signal ({consecutive_failures} consecutive read failures)."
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

            # Measure real-time FPS over rolling 1.0 second windows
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

            # Atomic store of latest frame
            with self._lock:
                self._latest_frame = frame_data

        logger.debug(f"[{self.camera_id}] Capture worker thread exiting.")

    def set_client_frame(self, frame_bgr: np.ndarray) -> None:
        """Allows browser clients (e.g. Vercel frontend) to push live client-side frames."""
        now = time.time()
        h, w = frame_bgr.shape[:2]
        self._frame_counter += 1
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

        # Return invalid placeholder if no frame yet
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
        """Internal worker hook to trigger reconnection in separate daemon thread."""
        reconnect_thread = threading.Thread(
            target=self.reconnect,
            name=f"Reconnect-{self.camera_id}",
            daemon=True,
        )
        reconnect_thread.start()

    def reconnect(self) -> bool:
        logger.info(f"[{self.camera_id}] Initiating camera reconnection routine...")
        self._status = CameraStatus.RECONNECTING

        # Release current device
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
            logger.info(
                f"[{self.camera_id}] Reconnection attempt {attempt}/{self.max_reconnect_attempts}..."
            )
            time.sleep(self.reconnect_delay)

            if self.connect():
                logger.info(f"[{self.camera_id}] Reconnection successful on attempt {attempt}!")
                return True

        self._status = CameraStatus.ERROR
        self._error_message = f"Failed to reconnect after {self.max_reconnect_attempts} attempts."
        logger.error(f"[{self.camera_id}] {self._error_message}")
        return False

    def release(self) -> None:
        logger.info(f"[{self.camera_id}] Releasing camera resource...")
        self._stop_event.set()

        with self._lock:
            if self._cap:
                try:
                    with _DSHOW_LOCK:
                        self._cap.release()
                except Exception as e:
                    logger.warning(f"[{self.camera_id}] Exception while releasing cap: {e}")
                self._cap = None
            self._status = CameraStatus.DISCONNECTED
            self._latest_frame = None

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.2)

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "status": self._status.value,
            "index": self.index,
            "measured_fps": self._measured_fps,
            "target_fps": self.target_fps,
            "total_frames": self._frame_counter,
            "dropped_frames": self._dropped_frames,
            "last_read_seconds_ago": round(time.time() - self._last_successful_read, 2)
            if self._last_successful_read > 0
            else None,
            "error": self._error_message,
        }
