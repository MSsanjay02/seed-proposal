"""
ONNX Runtime Inference Adapter.
Guaranteed CPU baseline for Windows development and fallback for Linux/Jetson.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import onnxruntime as ort

from backend.app.inference.interfaces import InferenceEngineInterface

logger = logging.getLogger("DualCam.ONNXEngine")


class ONNXInferenceAdapter(InferenceEngineInterface):
    """
    Executes ONNX models using ONNX Runtime.
    Supports CPUExecutionProvider (baseline) and CUDAExecutionProvider (when available).
    """

    def __init__(self, model_path: str, execution_provider: str = "CPUExecutionProvider"):
        self.model_path = Path(model_path)
        self.execution_provider = execution_provider
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.output_name: str = ""
        self.input_shape: List[Any] = []
        self.output_shape: List[Any] = []
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at: {self.model_path}")

        available_providers = ort.get_available_providers()
        selected_providers = []
        if self.execution_provider in available_providers:
            selected_providers.append(self.execution_provider)
        if "CPUExecutionProvider" not in selected_providers:
            selected_providers.append("CPUExecutionProvider")

        # Configure session options for optimal low-latency thread utilization
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 2

        logger.info(f"Loading ONNX model '{self.model_path.name}' with providers: {selected_providers}")
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options, providers=selected_providers
        )

        # Inspect inputs and outputs
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self.input_name = inputs[0].name
        self.input_shape = inputs[0].shape
        self.output_name = outputs[0].name
        self.output_shape = outputs[0].shape
        logger.info(
            f"Model loaded: Input '{self.input_name}' {self.input_shape} -> Output '{self.output_name}' {self.output_shape}"
        )

    def load_model(self, model_path: str) -> bool:
        self.model_path = Path(model_path)
        self._load()
        return True

    def predict(self, input_data: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError("InferenceSession is not initialized.")
        outputs = self.session.run([self.output_name], {self.input_name: input_data})
        return outputs[0]

    def get_info(self) -> Dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "backend": "onnxruntime",
            "provider": self.execution_provider,
            "input_name": self.input_name,
            "input_shape": self.input_shape,
            "output_name": self.output_name,
            "output_shape": self.output_shape,
        }
