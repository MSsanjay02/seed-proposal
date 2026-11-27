"""Unit tests for Face Detector, Quality Assessor and 5-Point Affine Alignment."""

import numpy as np
import pytest
from backend.app.detection.face_detector import FaceDetector, DetectedFace
from backend.app.detection.face_alignment import FaceQualityAssessor, FaceAligner, FaceQualityMetrics


def test_face_quality_assessor():
    assessor = FaceQualityAssessor(min_size=40, min_laplacian_variance=50.0)

    # 1. Test tiny box rejection
    metrics_tiny = assessor.assess_crop(np.zeros((20, 20, 3), dtype=np.uint8), (0, 0, 20, 20))
    assert metrics_tiny.is_valid is False
    assert "small" in metrics_tiny.rejection_reason.lower()

    # 2. Test abnormal aspect ratio rejection
    metrics_wide = assessor.assess_crop(np.zeros((50, 200, 3), dtype=np.uint8), (0, 0, 200, 50))
    assert metrics_wide.is_valid is False
    assert "aspect ratio" in metrics_wide.rejection_reason.lower()

    # 3. Test valid sharp face crop
    sharp_crop = np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)
    metrics_valid = assessor.assess_crop(sharp_crop, (50, 50, 100, 100))
    assert metrics_valid.is_valid is True
    assert metrics_valid.blur_score > 0.0


def test_face_aligner_canonical_transform():
    # Synthetic face with 5 landmarks
    dummy_img = np.full((300, 300, 3), 128, dtype=np.uint8)
    # Tilted eyes
    landmarks = [
        (100, 110),  # right eye
        (180, 130),  # left eye (tilted)
        (140, 160),  # nose
        (110, 210),  # mouth right
        (170, 220),  # mouth left
    ]

    aligned_64 = FaceAligner.align_face(dummy_img, landmarks, output_size=(64, 64))
    assert aligned_64.shape == (64, 64, 3)

    aligned_224 = FaceAligner.align_face(dummy_img, landmarks, output_size=(224, 224))
    assert aligned_224.shape == (224, 224, 3)

