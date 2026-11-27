"""
Camera abstraction interface and standardized data models.
Adheres strictly to the PRD:
  CameraInterface:
    - connect()
    - read_frame()
    - get_status()
    - reconnect()
    - release()
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple
import numpy as np


class CameraStatus(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


@dataclass
class FrameData:
    """Standardized camera frame contract across Windows and Linux."""
    camera_id: str
    frame_id: int
    timestamp: float
    image: Optional[np.ndarray]
    width: int
    height: int
    fps: float
    is_valid: bool
    error_message: Optional[str] = None


class CameraInterface(ABC):
    """Abstract base interface that all platform-specific camera adapters must implement."""

    @abstractmethod
    def connect(self) -> bool:
        """Initialize connection to physical camera device."""
        pass

    @abstractmethod
    def read_frame(self) -> FrameData:
        """Retrieve the most recent captured frame from the worker queue."""
        pass

    @abstractmethod
    def get_status(self) -> CameraStatus:
        """Return the current operational status of the camera."""
        pass

    @abstractmethod
    def reconnect(self) -> bool:
        """Attempt to reconnect to the camera after failure or disconnect."""
        pass

    @abstractmethod
    def release(self) -> None:
        """Safely release the hardware camera resource and terminate capture worker."""
        pass

    @abstractmethod
    def get_metrics(self) -> dict:
        """Return real-time metrics including captured FPS, frame count, dropped frames."""
        pass
