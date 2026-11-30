"""
Unified Camera Manager orchestrating dual-camera capture.
Abstracts platform-specific adapter instantiation, provides synchronous/asynchronous
frame access, and supports dynamic camera scanning and hot-switching at runtime.
"""

import logging
import subprocess
import threading
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np

from backend.app.core.config import AppConfig, get_config
from backend.app.core.platform import PlatformDetector, PlatformType
from backend.app.camera.interfaces import CameraInterface, CameraStatus, FrameData
from backend.app.camera.windows_camera import WindowsCameraAdapter
from backend.app.camera.linux_camera import LinuxCameraAdapter
from backend.app.camera.synthetic_camera import SyntheticCameraAdapter

logger = logging.getLogger("DualCam.CameraManager")


class MirrorCameraAdapter(CameraInterface):
    """
    Safely mirrors an active camera feed to prevent DirectShow hardware contention
    when the same physical camera index is selected for multiple logical feeds.
    """
    def __init__(self, camera_id: str, parent_adapter: CameraInterface):
        self.camera_id = camera_id
        self.parent = parent_adapter

    def connect(self) -> bool:
        return self.parent.get_status() == CameraStatus.CONNECTED

    def read_frame(self) -> FrameData:
        pf = self.parent.read_frame()
        return FrameData(
            camera_id=self.camera_id,
            frame_id=pf.frame_id,
            timestamp=pf.timestamp,
            image=pf.image.copy() if pf.image is not None else None,
            width=pf.width,
            height=pf.height,
            fps=pf.fps,
            is_valid=pf.is_valid,
            error_message=pf.error_message,
        )

    def get_status(self) -> CameraStatus:
        return self.parent.get_status()

    def set_client_frame(self, frame_bgr: np.ndarray) -> None:
        if hasattr(self.parent, "set_client_frame"):
            self.parent.set_client_frame(frame_bgr)

    def reconnect(self) -> bool:
        return self.parent.reconnect()

    def release(self) -> None:
        pass  # Do not release parent hardware stream

    def get_metrics(self) -> Dict[str, Any]:
        m = self.parent.get_metrics().copy()
        m["camera_id"] = self.camera_id
        m["is_mirror"] = True
        return m

    def set_client_frame(self, frame_bgr: np.ndarray) -> None:
        if hasattr(self.parent, "set_client_frame"):
            self.parent.set_client_frame(frame_bgr)


class CameraManager:
    """
    Orchestrates simultaneous capture across primary and secondary cameras.
    Supports dynamic hardware scanning and runtime camera switching.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or get_config()
        self.cameras: Dict[str, CameraInterface] = {}
        self._is_running = False
        self._camera_sources: Dict[str, Any] = {}
        self._switch_lock = threading.Lock()
        self._init_adapters()

    def _init_adapters(self) -> None:
        """Instantiate the correct platform adapters based on current operating system."""
        platform_type = PlatformDetector.detect_platform()
        cam_conf = self.config.get("camera", {})
        cameras_def = cam_conf.get("cameras", {})
        common_w = cam_conf.get("width", 1280)
        common_h = cam_conf.get("height", 720)
        common_fps = cam_conf.get("fps", 30)
        auto_reconnect = cam_conf.get("auto_reconnect", True)
        reconnect_delay = cam_conf.get("reconnect_delay_seconds", 2.0)

        for cam_key, cinfo in cameras_def.items():
            cam_id = cinfo.get("id", cam_key)
            if platform_type == PlatformType.WINDOWS:
                index = cinfo.get("index", 0)
                backend = cam_conf.get("capture_api", "dshow")
                adapter = WindowsCameraAdapter(
                    camera_id=cam_id,
                    index=index,
                    width=common_w,
                    height=common_h,
                    fps=common_fps,
                    api_preference=backend,
                    auto_reconnect=auto_reconnect,
                    reconnect_delay=reconnect_delay,
                )
                self._camera_sources[cam_id] = index
            else:
                # Linux or Jetson
                device_path = cinfo.get("device_path", "/dev/video0")
                gstreamer_pipeline = cinfo.get("gstreamer_pipeline")
                backend = cam_conf.get("backend", "v4l2")
                adapter = LinuxCameraAdapter(
                    camera_id=cam_id,
                    device_path=device_path,
                    gstreamer_pipeline=gstreamer_pipeline,
                    width=common_w,
                    height=common_h,
                    fps=common_fps,
                    backend_type=backend,
                    auto_reconnect=auto_reconnect,
                    reconnect_delay=reconnect_delay,
                )
                self._camera_sources[cam_id] = device_path

            self.cameras[cam_id] = adapter
            logger.info(f"Registered camera adapter: {cam_id} ({type(adapter).__name__})")

    @staticmethod
    def scan_hardware_cameras(max_devices: int = 6, active_indices: Optional[set] = None) -> List[Dict[str, Any]]:
        """
        Scans all accessible hardware camera devices on the laptop and retrieves
        their index/path, friendly name, and default resolution.
        Preserves active indices to prevent DirectShow device lock collisions.
        """
        is_windows = PlatformDetector.is_windows()
        available = []
        active_set = active_indices or set()

        # Get device friendly names if on Windows
        friendly_names = []
        if is_windows:
            try:
                cmd = "Get-PnpDevice -Class Camera -Status OK | Select-Object -ExpandProperty FriendlyName"
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if res.returncode == 0:
                    friendly_names = [n.strip() for n in res.stdout.strip().split("\n") if n.strip()]
            except Exception:
                pass

        # Probe indices using DirectShow (Windows) or V4L2 (Linux)
        backend = cv2.CAP_DSHOW if is_windows else cv2.CAP_V4L2
        opened_count = 0

        for idx in range(max_devices):
            # If index is currently active in this process, DirectShow cannot open a second handle
            if idx in active_set:
                name = friendly_names[opened_count] if opened_count < len(friendly_names) else f"Camera #{idx}"
                opened_count += 1
                available.append(
                    {
                        "index": idx,
                        "name": f"{name} (Index {idx}) [Active]",
                        "device_path": f"/dev/video{idx}" if not is_windows else f"index:{idx}",
                        "resolution": "1280x720",
                        "fps": 30.0,
                    }
                )
                continue

            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = round(cap.get(cv2.CAP_PROP_FPS), 1)
                cap.release()

                name = friendly_names[opened_count] if opened_count < len(friendly_names) else f"Camera #{idx}"
                opened_count += 1
                available.append(
                    {
                        "index": idx,
                        "name": f"{name} (Index {idx})",
                        "device_path": f"/dev/video{idx}" if not is_windows else f"index:{idx}",
                        "resolution": f"{w}x{h}",
                        "fps": fps if fps > 0 else 30.0,
                    }
                )

        return available

    def switch_camera(self, camera_id: str, new_source: Any) -> bool:
        """
        Dynamically switch a camera feed to a different hardware index/path at runtime.
        Thread-safe under self._switch_lock to prevent concurrent DirectShow COM initialization crashes.
        """
        with self._switch_lock:
            current_source = self._camera_sources.get(camera_id)
            if current_source is not None and str(current_source) == str(new_source):
                if camera_id in self.cameras and self.cameras[camera_id].get_status() == CameraStatus.CONNECTED:
                    logger.info(f"[{camera_id}] Source is already {new_source} and connected. Keeping existing adapter.")
                    return True

            logger.info(f"Switching {camera_id} to new source: {new_source}...")
            platform_type = PlatformDetector.detect_platform()
            cam_conf = self.config.get("camera", {})
            common_w = cam_conf.get("width", 1280)
            common_h = cam_conf.get("height", 720)
            common_fps = cam_conf.get("fps", 30)

            # 1. Release existing adapter if active
            if camera_id in self.cameras:
                try:
                    self.cameras[camera_id].release()
                except Exception as e:
                    logger.warning(f"Error releasing camera {camera_id}: {e}")

            # Check if another camera already uses this source to prevent DirectShow conflict
            other_cam_id = "cam_1" if camera_id == "cam_0" else "cam_0"
            other_source = self._camera_sources.get(other_cam_id)

            if str(other_source) == str(new_source) and other_cam_id in self.cameras:
                parent = self.cameras[other_cam_id]
                logger.info(f"Source {new_source} is already in use by {other_cam_id}. Mirroring to prevent device lock.")
                new_adapter = MirrorCameraAdapter(camera_id=camera_id, parent_adapter=parent)
                self._camera_sources[camera_id] = new_source
                self.cameras[camera_id] = new_adapter
                return True

            # 2. Instantiate new adapter
            if platform_type == PlatformType.WINDOWS:
                backend = cam_conf.get("capture_api", "dshow")
                idx = int(new_source)
                new_adapter = WindowsCameraAdapter(
                    camera_id=camera_id,
                    index=idx,
                    width=common_w,
                    height=common_h,
                    fps=common_fps,
                    api_preference=backend,
                )
                self._camera_sources[camera_id] = idx
            else:
                path = str(new_source)
                backend = cam_conf.get("backend", "v4l2")
                new_adapter = LinuxCameraAdapter(
                    camera_id=camera_id,
                    device_path=path,
                    width=common_w,
                    height=common_h,
                    fps=common_fps,
                    backend_type=backend,
                )
                self._camera_sources[camera_id] = path

            self.cameras[camera_id] = new_adapter

            # 3. Connect if manager is running
            success = True
            if self._is_running:
                success = new_adapter.connect()
                logger.info(f"Switched {camera_id} start status: {success}")
                if not success and other_cam_id in self.cameras and self.cameras[other_cam_id].get_status() == CameraStatus.CONNECTED:
                    logger.warning(f"Connection failed for {camera_id} on {new_source}. Mirroring {other_cam_id} as fallback.")
                    self.cameras[camera_id] = MirrorCameraAdapter(camera_id=camera_id, parent_adapter=self.cameras[other_cam_id])
                    success = True

            return success

    def start(self) -> Dict[str, bool]:
        """Start all configured cameras simultaneously in parallel threads."""
        import concurrent.futures
        results = {}
        logger.info(f"Starting dual camera capture ({len(self.cameras)} cameras configured) in parallel...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self.cameras))) as executor:
            future_to_cam = {executor.submit(adapter.connect): cam_id for cam_id, adapter in self.cameras.items()}
            for future in concurrent.futures.as_completed(future_to_cam):
                cam_id = future_to_cam[future]
                try:
                    success = future.result()
                    results[cam_id] = success
                except Exception as e:
                    logger.error(f"Camera [{cam_id}] initial start exception: {e}")
                    results[cam_id] = False
                logger.info(f"Camera [{cam_id}] initial start: {'SUCCESS' if results[cam_id] else 'FAILED'}")

        # Check if at least one real camera connected
        connected_cams = [cid for cid, s in results.items() if s and not isinstance(self.cameras[cid], SyntheticCameraAdapter)]
        failed_cams = [cid for cid, s in results.items() if not s]

        if connected_cams and failed_cams:
            primary_cam_id = connected_cams[0]
            primary_adapter = self.cameras[primary_cam_id]
            for failed_id in failed_cams:
                logger.info(f"Hardware camera [{failed_id}] unavailable. Mirroring live feed from [{primary_cam_id}] so real face is displayed.")
                mirror = MirrorCameraAdapter(camera_id=failed_id, parent_adapter=primary_adapter)
                self.cameras[failed_id] = mirror
                results[failed_id] = True
        elif not connected_cams:
            # Cloud / headless container fallback: only when no physical webcam exists at all
            for cam_id in failed_cams:
                logger.info(f"No hardware camera detected. Activating SyntheticCameraAdapter for cloud demo on [{cam_id}].")
                synth = SyntheticCameraAdapter(camera_id=cam_id)
                synth.connect()
                self.cameras[cam_id] = synth
                results[cam_id] = True

        self._is_running = any(results.values())
        return results

    def stop(self) -> None:
        """Stop all camera capture workers and release hardware."""
        logger.info("Stopping all camera workers...")
        for cam_id, adapter in self.cameras.items():
            adapter.release()
        self._is_running = False

    def get_frame(self, camera_id: str) -> FrameData:
        """Fetch latest frame from a specific camera."""
        if camera_id in self.cameras:
            return self.cameras[camera_id].read_frame()
        raise KeyError(f"Camera '{camera_id}' not found.")

    def get_all_frames(self) -> Dict[str, FrameData]:
        """Fetch latest frames from all active cameras."""
        return {cam_id: adapter.read_frame() for cam_id, adapter in self.cameras.items()}

    def get_status(self) -> Dict[str, CameraStatus]:
        """Return operational status of each camera."""
        return {cam_id: adapter.get_status() for cam_id, adapter in self.cameras.items()}

    def get_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Return real-time capture metrics (FPS, drops, latency) for all cameras."""
        return {cam_id: adapter.get_metrics() for cam_id, adapter in self.cameras.items()}

    def get_current_sources(self) -> Dict[str, Any]:
        return self._camera_sources.copy()

    @property
    def is_running(self) -> bool:
        return self._is_running
