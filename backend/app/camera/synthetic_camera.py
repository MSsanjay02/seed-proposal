"""
Synthetic / Cloud Demo Camera Adapter.
Provides fallback video generation for cloud deployments (Render, Docker, CI/CD)
where physical USB video capture devices (/dev/video* or DirectShow) are absent.
Simulates a live human face with natural movement, eye blinks, and emotional expressions
so the detection, tracking, and classification pipeline runs smoothly out of the box in the cloud.
"""

import math
import threading
import time
from typing import Optional, Dict, Any, Tuple
import cv2
import numpy as np

from backend.app.camera.interfaces import CameraInterface, CameraStatus, FrameData


class SyntheticCameraAdapter(CameraInterface):
    """Generates synthetic video feed for cloud or testing environments."""

    def __init__(
        self,
        camera_id: str,
        role: str = "primary",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ):
        self.camera_id = camera_id
        self.role = role
        self.width = width
        self.height = height
        self.target_fps = fps

        self._status = CameraStatus.DISCONNECTED
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_frame: Optional[FrameData] = None
        self._frame_counter = 0
        self._fps_measuring_start = time.time()
        self._fps_frame_count = 0
        self._measured_fps = float(fps)
        self._last_successful_read = 0.0

        # Custom client-pushed frame store (for browser webcam streaming)
        self._client_frame: Optional[np.ndarray] = None
        self._client_frame_timestamp: float = 0.0

    def connect(self) -> bool:
        with self._lock:
            if self._status == CameraStatus.CONNECTED:
                return True

            self._status = CameraStatus.CONNECTED
            self._stop_event.clear()
            self._last_successful_read = time.time()
            init_img = self._render_synthetic_face(0.0)
            self._latest_frame = FrameData(
                camera_id=self.camera_id,
                frame_id=1,
                timestamp=self._last_successful_read,
                image=init_img,
                width=self.width,
                height=self.height,
                fps=float(self.target_fps),
                is_valid=True,
            )
            self._worker_thread = threading.Thread(
                target=self._generation_worker,
                name=f"SyntheticWorker-{self.camera_id}",
                daemon=True,
            )
            self._worker_thread.start()
            return True

    def set_client_frame(self, frame_bgr: np.ndarray) -> None:
        """Allows browser client-side webcam streaming into this adapter."""
        if frame_bgr is None or frame_bgr.size == 0:
            return
        now = time.time()
        h, w = frame_bgr.shape[:2]
        with self._lock:
            self._client_frame = frame_bgr.copy()
            self._client_frame_timestamp = now
            self._frame_counter += 1
            self._status = CameraStatus.CONNECTED
            self._latest_frame = FrameData(
                camera_id=self.camera_id,
                frame_id=self._frame_counter,
                timestamp=now,
                image=frame_bgr,
                width=w,
                height=h,
                fps=float(self.target_fps),
                is_valid=True,
            )

    def _generation_worker(self) -> None:
        frame_interval = 1.0 / max(1.0, float(self.target_fps))
        start_time = time.time()

        while not self._stop_event.is_set():
            t = time.time() - start_time
            now = time.time()

            # Check if user uploaded a fresh client browser frame (< 10.0s old)
            client_img = None
            with self._lock:
                if self._client_frame is not None and (now - self._client_frame_timestamp < 10.0):
                    client_img = self._client_frame.copy()

            if client_img is not None:
                frame = cv2.resize(client_img, (self.width, self.height))
            else:
                frame = self._render_synthetic_face(t)

            self._frame_counter += 1
            self._fps_frame_count += 1
            self._last_successful_read = now

            elapsed = now - self._fps_measuring_start
            if elapsed >= 1.0:
                self._measured_fps = round(self._fps_frame_count / elapsed, 1)
                self._fps_measuring_start = now
                self._fps_frame_count = 0

            fd = FrameData(
                camera_id=self.camera_id,
                frame_id=self._frame_counter,
                timestamp=now,
                image=frame,
                width=self.width,
                height=self.height,
                fps=self._measured_fps,
                is_valid=True,
            )

            with self._lock:
                self._latest_frame = fd

            time.sleep(frame_interval)

    def _render_synthetic_face(self, t: float) -> np.ndarray:
        """Renders a clean high-tech camera standby slate (no cartoon toy figures)."""
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Sleek dark background (#0B0F19)
        canvas[:, :] = (25, 15, 11)

        # Draw subtle cybernetic grid
        for gx in range(0, self.width, 80):
            cv2.line(canvas, (gx, 0), (gx, self.height), (35, 25, 20), 1)
        for gy in range(0, self.height, 80):
            cv2.line(canvas, (0, gy), (self.width, gy), (35, 25, 20), 1)

        # Center reticle and viewfinder
        cx = self.width // 2
        cy = self.height // 2
        box_w, box_h = 340, 220
        x1, y1 = cx - box_w // 2, cy - box_h // 2
        x2, y2 = cx + box_w // 2, cy + box_h // 2

        # Viewfinder corner brackets
        corner_len = 35
        reticle_color = (248, 189, 56)  # Sky blue BGR: #38BDF8 -> (248, 189, 56)

        # Corners
        cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), reticle_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), reticle_color, 2, cv2.LINE_AA)

        # Pulsing center target ring
        pulse_r = int(24 + 4 * math.sin(t * 3.0))
        cv2.circle(canvas, (cx, cy - 25), pulse_r, reticle_color, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy - 25), 3, reticle_color, -1, cv2.LINE_AA)

        # Typography
        cv2.putText(
            canvas,
            "DUALCAM AI  |  CAMERA STANDBY",
            (cx - 170, cy + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        feed_label = f"AWAITING LIVE FEED [{self.camera_id.upper()}]"
        cv2.putText(
            canvas,
            feed_label,
            (cx - 130, cy + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (129, 185, 16),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            canvas,
            "Click 'Stream My Webcam' in your browser to display your live face",
            (cx - 260, cy + 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (184, 163, 148),
            1,
            cv2.LINE_AA,
        )

        # Status footer
        cv2.putText(
            canvas,
            f"READY FOR HARDWARE OR CLIENT STREAM  |  {self.width}x{self.height} @ 30 FPS",
            (24, self.height - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 140, 120),
            1,
            cv2.LINE_AA,
        )

        return canvas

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
            fps=float(self.target_fps),
            is_valid=False,
            error_message="Initializing synthetic feed...",
        )

    def get_status(self) -> CameraStatus:
        return self._status

    def reconnect(self) -> bool:
        self.release()
        return self.connect()

    def release(self) -> None:
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.5)
        self._status = CameraStatus.DISCONNECTED

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "status": self._status.value,
            "index": "synthetic",
            "measured_fps": self._measured_fps,
            "target_fps": self.target_fps,
            "total_frames": self._frame_counter,
            "dropped_frames": 0,
            "is_synthetic": True,
        }
