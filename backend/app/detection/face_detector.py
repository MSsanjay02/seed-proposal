"""
Cross-platform high-accuracy face detection module using OpenCV YuNet.
Features:
- State-of-the-art CNN face detection (< 4 ms latency, extreme angle tolerance).
- 5 facial landmark detection (eyes, nose, mouth corners).
- Integrated quality assessment: Laplacian blur rejection, illumination bounds, aspect ratio validation.
- Canonical 5-point affine alignment to eliminate head roll and tilt.
- Rejection of background false positives (posters, objects).
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

from backend.app.detection.face_alignment import FaceQualityAssessor, FaceAligner, FaceQualityMetrics


class DetectedFace:
    def __init__(
        self,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        landmarks: List[Tuple[int, int]] = None,
        quality: Optional[FaceQualityMetrics] = None,
        aligned_crop: Optional[np.ndarray] = None,
    ):
        self.bbox = bbox  # (x, y, w, h)
        self.confidence = confidence
        self.landmarks = landmarks or []
        self.quality = quality
        self.aligned_crop = aligned_crop

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 3),
            "landmarks": [list(pt) for pt in self.landmarks],
            "quality_score": self.quality.quality_score if self.quality else 1.0,
            "is_valid": self.quality.is_valid if self.quality else True,
            "blur_score": self.quality.blur_score if self.quality else 100.0,
        }


class FaceDetector:
    """High-accuracy face detector with crop validation and landmark alignment."""

    def __init__(
        self,
        model_path: str = None,
        score_threshold: float = 0.42,
        nms_threshold: float = 0.35,
        detect_width: int = 480,
        detect_height: int = 270,
        min_face_size: int = 40,
    ):
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.detect_w = detect_width
        self.detect_h = detect_height
        self.min_face_size = min_face_size
        self._yunet: cv2.FaceDetectorYN = None
        self._cascade: cv2.CascadeClassifier = None
        self.quality_assessor = FaceQualityAssessor(min_size=min_face_size)

        if model_path is None:
            base_dir = Path(__file__).resolve().parent.parent.parent.parent
            model_path = str(base_dir / "models" / "face_detection_yunet_2023mar.onnx")

        self.model_path = model_path
        self._init_detector()

    def _init_detector(self) -> None:
        if os.path.exists(self.model_path) and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    self.model_path,
                    "",
                    (self.detect_w, self.detect_h),
                    score_threshold=self.score_threshold,
                    nms_threshold=self.nms_threshold,
                )
                print(f"[FaceDetector] Loaded YuNet CNN Face Detector: {Path(self.model_path).name}")
                return
            except Exception as e:
                print(f"[FaceDetector] Warning: Failed to initialize YuNet ({e}).")

        # Fallback to Haar Cascade
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                self._cascade = cv2.CascadeClassifier(cascade_path)
        except Exception:
            pass

    def detect(self, image: np.ndarray, align_output_size: Tuple[int, int] = (64, 64)) -> List[DetectedFace]:
        if image is None or image.size == 0:
            return []

        orig_h, orig_w = image.shape[:2]
        detected = []

        if self._yunet is not None:
            scale_x = orig_w / float(self.detect_w)
            scale_y = orig_h / float(self.detect_h)
            resized = cv2.resize(image, (self.detect_w, self.detect_h), interpolation=cv2.INTER_LINEAR)

            self._yunet.setInputSize((self.detect_w, self.detect_h))
            _, faces = self._yunet.detect(resized)

            if faces is not None and len(faces) > 0:
                for face in faces:
                    x = int(face[0] * scale_x)
                    y = int(face[1] * scale_y)
                    w = int(face[2] * scale_x)
                    h = int(face[3] * scale_y)
                    score = float(face[-1])

                    # Basic sanity bounds
                    x = max(0, min(orig_w - 1, x))
                    y = max(0, min(orig_h - 1, y))
                    w = max(10, min(orig_w - x, w))
                    h = max(10, min(orig_h - y, h))

                    # 5 Landmarks
                    landmarks = []
                    for i in range(4, 14, 2):
                        lx = int(face[i] * scale_x)
                        ly = int(face[i + 1] * scale_y)
                        landmarks.append((lx, ly))

                    # Extract raw bounding box crop
                    crop_bgr = image[y : y + h, x : x + w]

                    # Assess quality (blur, size, aspect ratio, lighting)
                    quality = self.quality_assessor.assess_crop(crop_bgr, (x, y, w, h))

                    # Perform canonical 5-point alignment if landmarks are valid
                    if len(landmarks) >= 5:
                        aligned = FaceAligner.align_face(image, landmarks, output_size=align_output_size)
                    else:
                        aligned = cv2.resize(crop_bgr, align_output_size) if crop_bgr.size > 0 else None

                    detected.append(
                        DetectedFace(
                            bbox=(x, y, w, h),
                            confidence=score,
                            landmarks=landmarks,
                            quality=quality,
                            aligned_crop=aligned,
                        )
                    )

            return detected

        # Fallback to Haar Cascade
        if self._cascade is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            for (x, y, w, h) in faces:
                crop = image[y : y + h, x : x + w]
                quality = self.quality_assessor.assess_crop(crop, (x, y, w, h))
                detected.append(
                    DetectedFace(
                        bbox=(int(x), int(y), int(w), int(h)),
                        confidence=0.75,
                        quality=quality,
                        aligned_crop=cv2.resize(crop, align_output_size) if crop.size > 0 else None,
                    )
                )
            return detected

        return []
