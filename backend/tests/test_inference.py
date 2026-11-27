"""Unit tests for ONNX inference engine and emotion classifier."""

import numpy as np
import pytest
from backend.app.inference.expression_classifier import ExpressionClassifier, TARGET_EMOTIONS


def test_expression_classifier_loading_and_predict():
    classifier = ExpressionClassifier()
    assert classifier.engine is not None

    # Dummy test face
    test_face = np.full((100, 100, 3), 120, dtype=np.uint8)
    expr, conf, probs = classifier.classify_crop(test_face)

    assert expr in TARGET_EMOTIONS
    assert 0.0 <= conf <= 1.0
    assert len(probs) == len(TARGET_EMOTIONS)
    assert abs(sum(probs.values()) - 1.0) < 0.01


def test_temporal_smoothing():
    classifier = ExpressionClassifier(smoothing_alpha=0.5)
    test_face = np.full((80, 80, 3), 150, dtype=np.uint8)

    # First frame
    expr1, conf1, probs1 = classifier.classify_and_smooth(track_id=1, face_bgr=test_face)
    # Second frame with same track_id
    expr2, conf2, probs2 = classifier.classify_and_smooth(track_id=1, face_bgr=test_face)

    assert expr1 in TARGET_EMOTIONS
    assert expr2 in TARGET_EMOTIONS
