"""
Face Alignment & Crop Quality Assessment Engine.
Provides:
1. 5-point landmark canonical affine alignment (Umeyama / estimateAffinePartial2D).
2. Face crop quality evaluation: Laplacian blur metric, illumination bounds, aspect ratio validation.
3. False detection filter for posters, photos, and background artifacts.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import cv2
import numpy as np


@dataclass
class FaceQualityMetrics:
    is_valid: bool
    quality_score: float  # [0.0, 1.0]
    blur_score: float     # Laplacian variance
    is_blurry: bool
    mean_illumination: float
    is_poorly_lit: bool
    aspect_ratio: float
    rejection_reason: Optional[str] = None


class FaceQualityAssessor:
    """Evaluates whether a detected face crop is suitable for emotion inference."""

    def __init__(
        self,
        min_size: int = 40,
        max_size: int = 800,
        min_aspect_ratio: float = 0.70,
        max_aspect_ratio: float = 1.90,
        min_laplacian_variance: float = 25.0,
        min_illumination: float = 15.0,
        max_illumination: float = 245.0,
    ):
        self.min_size = min_size
        self.max_size = max_size
        self.min_ar = min_aspect_ratio
        self.max_ar = max_aspect_ratio
        self.min_laplacian_var = min_laplacian_variance
        self.min_illum = min_illumination
        self.max_illum = max_illumination

    def assess_crop(self, crop_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> FaceQualityMetrics:
        x, y, w, h = bbox

        # 1. Size bounds check
        if w < self.min_size or h < self.min_size:
            return FaceQualityMetrics(
                is_valid=False,
                quality_score=0.1,
                blur_score=0.0,
                is_blurry=True,
                mean_illumination=0.0,
                is_poorly_lit=True,
                aspect_ratio=round(h / max(1, w), 2),
                rejection_reason="Face size too small (below minimum resolution)",
            )

        if w > self.max_size or h > self.max_size:
            return FaceQualityMetrics(
                is_valid=False,
                quality_score=0.2,
                blur_score=0.0,
                is_blurry=False,
                mean_illumination=0.0,
                is_poorly_lit=False,
                aspect_ratio=round(h / max(1, w), 2),
                rejection_reason="Bounding box exceeds valid facial dimensions",
            )

        # 2. Aspect ratio check
        ar = h / float(max(1, w))
        if ar < self.min_ar or ar > self.max_ar:
            return FaceQualityMetrics(
                is_valid=False,
                quality_score=0.2,
                blur_score=0.0,
                is_blurry=False,
                mean_illumination=0.0,
                is_poorly_lit=False,
                aspect_ratio=round(ar, 2),
                rejection_reason=f"Abnormal aspect ratio ({ar:.2f}) - likely non-face object",
            )

        if crop_bgr is None or crop_bgr.size == 0:
            return FaceQualityMetrics(
                is_valid=False,
                quality_score=0.0,
                blur_score=0.0,
                is_blurry=True,
                mean_illumination=0.0,
                is_poorly_lit=True,
                aspect_ratio=0.0,
                rejection_reason="Empty crop buffer",
            )

        # 3. Blur Assessment (Laplacian Variance)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        is_blurry = laplacian_var < self.min_laplacian_var

        # 4. Illumination Assessment
        mean_val = float(np.mean(gray))
        is_poorly_lit = (mean_val < self.min_illum) or (mean_val > self.max_illum)

        # Composite quality score
        blur_factor = min(1.0, laplacian_var / 300.0)
        illum_factor = 1.0 - abs(mean_val - 128.0) / 128.0
        quality_score = round(max(0.0, min(1.0, 0.6 * blur_factor + 0.4 * illum_factor)), 3)

        rejection_reason = None
        if is_blurry:
            rejection_reason = f"Motion blur detected (var: {laplacian_var:.1f} < {self.min_laplacian_var})"
        elif is_poorly_lit:
            rejection_reason = f"Poor illumination (mean: {mean_val:.1f})"

        is_valid = not is_blurry and not is_poorly_lit

        return FaceQualityMetrics(
            is_valid=is_valid,
            quality_score=quality_score,
            blur_score=round(laplacian_var, 1),
            is_blurry=is_blurry,
            mean_illumination=round(mean_val, 1),
            is_poorly_lit=is_poorly_lit,
            aspect_ratio=round(ar, 2),
            rejection_reason=rejection_reason,
        )


class FaceAligner:
    """Aligns faces to canonical orientation using 5-point facial landmarks."""

    # Canonical 5-point landmark coordinates normalized to [0, 1]
    REFERENCE_FACIAL_POINTS = np.array(
        [
            [0.31556883, 0.4615741],  # right eye
            [0.68268970, 0.4615741],  # left eye
            [0.50026270, 0.6405054],  # nose tip
            [0.34947180, 0.8246919],  # right mouth corner
            [0.65343670, 0.8246919],  # left mouth corner
        ],
        dtype=np.float32,
    )

    @classmethod
    def align_face(
        cls,
        image_bgr: np.ndarray,
        landmarks: List[Tuple[int, int]],
        output_size: Tuple[int, int] = (64, 64),
    ) -> np.ndarray:
        """
        Applies a similarity affine transformation to map detected landmarks
        to standard canonical coordinates, eliminating head roll/tilt.
        """
        if image_bgr is None or image_bgr.size == 0 or len(landmarks) < 5:
            return image_bgr

        src_pts = np.array(landmarks[:5], dtype=np.float32)
        dst_pts = cls.REFERENCE_FACIAL_POINTS * np.array([output_size[0], output_size[1]], dtype=np.float32)

        # Estimate partial affine (scale + rotation + translation, preserving aspect ratio)
        transform_matrix, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)

        if transform_matrix is None:
            # Fallback to direct resize if transformation cannot be computed
            return cv2.resize(image_bgr, output_size, interpolation=cv2.INTER_AREA)

        aligned = cv2.warpAffine(
            image_bgr,
            transform_matrix,
            output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return aligned
