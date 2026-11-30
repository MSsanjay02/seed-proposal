
# Model Assets Directory

This directory stores ONNX models and engine configuration metadata for DualCam AI.

## Supported Interchange Format: ONNX
All model architectures must use ONNX as the interchange format:
1. **Face Detection**: Ultra-lightweight Face Detector / SCRFD / YuNet (`face_detector.onnx`)
2. **Expression Classification**: ResNet18 / MobileNetV2 Facial Emotion Classifier (`expression_classifier.onnx`)

## Target Platforms:
- **Windows Development**: Models are executed via `ONNX Runtime CPU` (`CPUExecutionProvider`).
- **Ubuntu Jetson Orin Nano**: Models are accelerated via `NVIDIA TensorRT` engines generated on-device (`face_detector.engine`, `expression_classifier.engine`).

> **CRITICAL RULE**: Never commit generated `.engine`, `.plan`, or large binary weights directly to git.
> TensorRT engines must be generated on the target Jetson hardware 
matching the exact JetPack, CUDA, and TensorRT runtime versions.
