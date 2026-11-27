"""
MediaPipe Face Landmarker & Facial Kinematics Feature Extractor.
Extracts:
1. 478 3D Mesh Landmarks
2. 52 Facial Blendshape Coefficients (FACS Action Units)
3. Kinematic movement coefficients (smile intensity, brow furrow, eye widening, jaw opening)

Architectural Rule:
This module is strictly decoupled from the expression classifier and does NOT
directly map a single movement to a categorical emotion.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logger = logging.getLogger("DualCam.MediaPipe")


@dataclass
class FacialKinematicFeatures:
    face_count: int
    has_features: bool
    landmarks_3d: List[List[float]]       # (x, y, z) for 478 landmarks
    blendshapes: Dict[str, float]         # 52 blendshape coefficients [0.0, 1.0]
    # Kinematic Movement Indicators (FACS Action Units)
    smile_intensity: float                # AU12: Zygomaticus major
    brow_furrow_intensity: float          # AU4: Corrugator supercilii
    brow_raise_intensity: float           # AU1+AU2: Frontalis
    eye_widen_intensity: float            # AU5: Levator palpebrae superioris
    jaw_open_intensity: float             # AU26/AU27: Masseter / Pterygoid
    eye_blink_left: float                 # AU45: Orbicularis oculi
    eye_blink_right: float


class MediaPipeFeatureExtractor:
    """Extracts 478 landmarks and 52 Action Unit blendshapes via MediaPipe Face Landmarker."""

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            base_dir = Path(__file__).resolve().parent.parent.parent.parent
            model_path = str(base_dir / "models" / "face_landmarker.task")

        self.model_path = model_path
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._init_landmarker()

    def _init_landmarker(self) -> None:
        try:
            base_options = python.BaseOptions(model_asset_path=self.model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=2,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            logger.info("MediaPipe Face Landmarker initialized successfully with 52 blendshapes.")
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Face Landmarker: {e}")

    def extract_features(self, image_bgr: np.ndarray) -> FacialKinematicFeatures:
        empty = FacialKinematicFeatures(
            face_count=0,
            has_features=False,
            landmarks_3d=[],
            blendshapes={},
            smile_intensity=0.0,
            brow_furrow_intensity=0.0,
            brow_raise_intensity=0.0,
            eye_widen_intensity=0.0,
            jaw_open_intensity=0.0,
            eye_blink_left=0.0,
            eye_blink_right=0.0,
        )

        if self._landmarker is None or image_bgr is None or image_bgr.size == 0:
            return empty

        try:
            rgb_frame = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = self._landmarker.detect(mp_image)

            if not detection_result.face_landmarks:
                return empty

            # Extract 478 landmarks of first face
            first_face = detection_result.face_landmarks[0]
            landmarks_list = [[pt.x, pt.y, pt.z] for pt in first_face]

            # Extract 52 blendshapes
            blendshapes_dict = {}
            if detection_result.face_blendshapes and len(detection_result.face_blendshapes) > 0:
                for b in detection_result.face_blendshapes[0]:
                    blendshapes_dict[b.category_name] = round(float(b.score), 4)

            # Calculate composite movement intensities
            smile = 0.5 * (blendshapes_dict.get("mouthSmileLeft", 0.0) + blendshapes_dict.get("mouthSmileRight", 0.0))
            brow_furrow = 0.5 * (blendshapes_dict.get("browDownLeft", 0.0) + blendshapes_dict.get("browDownRight", 0.0))
            brow_raise = blendshapes_dict.get("browInnerUp", 0.0)
            eye_widen = 0.5 * (blendshapes_dict.get("eyeWideLeft", 0.0) + blendshapes_dict.get("eyeWideRight", 0.0))
            jaw_open = blendshapes_dict.get("jawOpen", 0.0)
            blink_l = blendshapes_dict.get("eyeBlinkLeft", 0.0)
            blink_r = blendshapes_dict.get("eyeBlinkRight", 0.0)

            return FacialKinematicFeatures(
                face_count=len(detection_result.face_landmarks),
                has_features=True,
                landmarks_3d=landmarks_list,
                blendshapes=blendshapes_dict,
                smile_intensity=round(smile, 3),
                brow_furrow_intensity=round(brow_furrow, 3),
                brow_raise_intensity=round(brow_raise, 3),
                eye_widen_intensity=round(eye_widen, 3),
                jaw_open_intensity=round(jaw_open, 3),
                eye_blink_left=round(blink_l, 3),
                eye_blink_right=round(blink_r, 3),
            )
        except Exception as e:
            logger.warning(f"Error during MediaPipe feature extraction: {e}")
            return empty

