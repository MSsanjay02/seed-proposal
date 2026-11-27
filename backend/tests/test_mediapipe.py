"""Unit tests for MediaPipe Feature Extractor and Kinematic Action Units."""

import numpy as np
import pytest
from backend.app.features.mediapipe_extractor import MediaPipeFeatureExtractor, FacialKinematicFeatures


def test_mediapipe_feature_extractor_init_and_extract():
    extractor = MediaPipeFeatureExtractor()
    assert extractor._landmarker is not None

    # Empty frame test
    empty_feat = extractor.extract_features(np.zeros((100, 100, 3), dtype=np.uint8))
    assert isinstance(empty_feat, FacialKinematicFeatures)
    assert empty_feat.face_count == 0
    assert empty_feat.has_features is False

    # Real synthetic face with eyes and mouth
    face_canvas = np.full((300, 300, 3), 140, dtype=np.uint8)
    import cv2
    cv2.circle(face_canvas, (100, 100), 15, (30, 30, 30), -1)
    cv2.circle(face_canvas, (200, 100), 15, (30, 30, 30), -1)
    cv2.line(face_canvas, (150, 120), (150, 160), (30, 30, 30), 4)
    cv2.ellipse(face_canvas, (150, 210), (45, 25), 0, 0, 180, (20, 20, 150), 5)

    feat = extractor.extract_features(face_canvas)
    assert isinstance(feat, FacialKinematicFeatures)

