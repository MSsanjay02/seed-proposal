"""Integration test for PipelineService V2, AnalyticsEngine, and camera harmonization."""

import numpy as np
import pytest
from backend.app.analytics.engine import AnalyticsEngine, EMOTION_CLASSES
from backend.app.tracking.face_tracker import TrackedFace, TrackState


def test_analytics_engine_v2_metrics():
    engine = AnalyticsEngine()

    # Create dummy tracks for cam_0 and cam_1
    t0 = TrackedFace(camera_prefix="c0", numeric_id=1, bbox=(50, 50, 100, 100), confidence=0.92)
    t0.expression = "happy"
    t0.expression_confidence = 0.88
    t0.expression_probs = {
        "neutral": 0.05, "happy": 0.88, "sad": 0.01, "surprise": 0.02,
        "fear": 0.01, "disgust": 0.01, "anger": 0.01, "unknown": 0.01
    }
    t0.state = TrackState.CONFIRMED

    t1 = TrackedFace(camera_prefix="c1", numeric_id=1, bbox=(60, 60, 90, 90), confidence=0.85)
    t1.expression = "unknown"
    t1.expression_confidence = 0.70
    t1.expression_probs = {
        "neutral": 0.15, "happy": 0.10, "sad": 0.02, "surprise": 0.01,
        "fear": 0.01, "disgust": 0.01, "anger": 0.00, "unknown": 0.70
    }
    t1.state = TrackState.CONFIRMED

    camera_tracks = {
        "cam_0": [t0],
        "cam_1": [t1],
    }

    snapshot = engine.process_frame_tracks(camera_tracks)

    assert snapshot["total_faces"] == 2
    assert snapshot["unknown_count"] == 1
    assert snapshot["dominant_expression"] == "happy"
    assert 0.0 < snapshot["engagement_score"] <= 1.0
    assert len(snapshot["distribution"]) == len(EMOTION_CLASSES)
    assert "cam_0" in snapshot["cameras"]
    assert "cam_1" in snapshot["cameras"]
    assert snapshot["cameras"]["cam_0"]["active_faces"] == 1
    assert snapshot["cameras"]["cam_1"]["active_faces"] == 1


def test_analytics_prolonged_sadness_alerts():
    engine = AnalyticsEngine()
    t_sad = TrackedFace(camera_prefix="c0", numeric_id=1, bbox=(50, 50, 100, 100), confidence=0.92)
    t_sad.sad_duration_seconds = 12.5
    t_sad.is_prolonged_sad = True
    t_sad.expression = "sad"
    t_sad.expression_probs = {"sad": 0.80, "neutral": 0.20}

    snapshot = engine.process_frame_tracks({"cam_0": [t_sad]})
    assert len(snapshot["alerts"]) == 1
    alert = snapshot["alerts"][0]
    assert alert["type"] == "prolonged_sadness"
    assert alert["track_id"] == "c0_t1"
    assert alert["duration_seconds"] == 12.5
    assert "SAD" in alert["message"].upper()

