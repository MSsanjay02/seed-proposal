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
        with self._lock:
            self._client_frame = frame_bgr
            self._client_frame_timestamp = time.time()

    def _generation_worker(self) -> None:
        frame_interval = 1.0 / max(1.0, float(self.target_fps))
        start_time = time.time()

        while not self._stop_event.is_set():
            t = time.time() - start_time
            now = time.time()

            # Check if user uploaded a fresh client browser frame (< 1.5s old)
            client_img = None
            with self._lock:
                if self._client_frame is not None and (now - self._client_frame_timestamp < 1.5):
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
        """Renders an organic synthetic portrait with facial geometry suitable for YuNet."""
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Subtle dark gradient studio background
        for y in range(self.height):
            ratio = y / float(self.height)
            b = int(25 + 15 * ratio)
            g = int(30 + 10 * ratio)
            r = int(45 + 15 * ratio)
            canvas[y, :] = (b, g, r)

        # Head motion kinematics
        cx = int(self.width // 2 + math.sin(t * 0.7) * 45)
        cy = int(self.height // 2 + math.cos(t * 0.5) * 25)
        scale = 1.0 + 0.04 * math.sin(t * 0.4)

        face_w = int(220 * scale)
        face_h = int(290 * scale)

        # Draw Torso
        torso_color = (65, 80, 110) if self.camera_id == "cam_0" else (90, 70, 120)
        cv2.ellipse(
            canvas,
            (cx, cy + int(240 * scale)),
            (int(260 * scale), int(160 * scale)),
            0,
            0,
            180,
            torso_color,
            -1,
            cv2.LINE_AA,
        )

        # Draw Neck
        neck_color = (165, 185, 220)
        cv2.rectangle(
            canvas,
            (cx - int(45 * scale), cy + int(70 * scale)),
            (cx + int(45 * scale), cy + int(180 * scale)),
            neck_color,
            -1,
        )

        # Draw Head / Face Oval
        skin_color = (180, 205, 240)
        cv2.ellipse(
            canvas,
            (cx, cy),
            (face_w // 2, face_h // 2),
            0,
            0,
            360,
            skin_color,
            -1,
            cv2.LINE_AA,
        )

        # Hair
        hair_color = (25, 30, 45)
        cv2.ellipse(
            canvas,
            (cx, cy - int(60 * scale)),
            (int(face_w * 0.54), int(face_h * 0.42)),
            0,
            180,
            360,
            hair_color,
            -1,
            cv2.LINE_AA,
        )

        # Eyes & Blinking (natural blink cycle every ~3.5 seconds)
        eye_spacing = int(48 * scale)
        eye_y = cy - int(25 * scale)
        blink = (math.sin(t * 1.8) > 0.94)

        for side in (-1, 1):
            ex = cx + side * eye_spacing
            if blink:
                cv2.line(canvas, (ex - 16, eye_y), (ex + 16, eye_y), (40, 50, 70), 3, cv2.LINE_AA)
            else:
                # Sclera
                cv2.ellipse(canvas, (ex, eye_y), (18, 11), 0, 0, 360, (245, 248, 252), -1, cv2.LINE_AA)
                # Iris & Pupil
                iris_x = ex + int(math.sin(t * 0.9) * 3)
                cv2.circle(canvas, (iris_x, eye_y), 7, (85, 55, 35), -1, cv2.LINE_AA)
                cv2.circle(canvas, (iris_x, eye_y), 3, (15, 15, 15), -1, cv2.LINE_AA)

        # Eyebrows
        brow_raise = int(math.sin(t * 1.1) * 6)
        for side in (-1, 1):
            ex = cx + side * eye_spacing
            cv2.line(
                canvas,
                (ex - 20, eye_y - 18 - brow_raise),
                (ex + 20, eye_y - 16 - brow_raise),
                hair_color,
                4,
                cv2.LINE_AA,
            )

        # Nose
        cv2.line(canvas, (cx, cy - 8), (cx - 4, cy + 22), (150, 175, 210), 3, cv2.LINE_AA)
        cv2.line(canvas, (cx - 4, cy + 22), (cx + 8, cy + 22), (150, 175, 210), 3, cv2.LINE_AA)

        # Mouth & Dynamic Smile expression
        mouth_y = cy + int(65 * scale)
        smile_amount = math.sin(t * 0.8)
        mouth_w = int((36 + 10 * max(0, smile_amount)) * scale)

        if smile_amount > 0.2:
            # Smiling curve
            cv2.ellipse(
                canvas,
                (cx, mouth_y),
                (mouth_w, int(14 * scale)),
                0,
                10,
                170,
                (80, 70, 160),
                -1,
                cv2.LINE_AA,
            )
        else:
            # Neutral / resting mouth
            cv2.line(
                canvas,
                (cx - mouth_w, mouth_y),
                (cx + mouth_w, mouth_y),
                (90, 80, 170),
                3,
                cv2.LINE_AA,
            )

        # Cloud Mode HUD Watermark
        cv2.putText(
            canvas,
            f"CLOUD DEMO STREAM | {self.camera_id.upper()} | SIMULATED FACE",
            (20, self.height - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (160, 200, 240),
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
