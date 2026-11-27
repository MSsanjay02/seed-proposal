"""
Inference engine abstraction interface for cross-platform model execution.
Adheres to Section 3 and Section 7 of the PRD:
  InferenceEngineInterface:
    - load_model()
    - predict()
    - get_info()
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
import numpy as np


class InferenceEngineInterface(ABC):
    """Abstract interface implemented by ONNX and TensorRT adapters."""

    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """Load model weights/engine into memory."""
        pass

    @abstractmethod
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Execute forward inference pass on input tensor."""
        pass

    @abstractmethod
    def get_info(self) -> Dict[str, Any]:
        """Return engine metadata, input/output shapes, and provider info."""
        pass
