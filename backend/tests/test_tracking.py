"""Unit tests for Camera-Scoped Face Tracker and Lifecycle Management (Task 5)."""

import numpy as np
import pytest
from backend.app.detection.face_detector import DetectedFace
from backend.app.detection.face_alignment import FaceQualityMetrics
from backend.app.tracking.face_tracker import FaceTracker, TrackState, compute_iou


def test_camera_scoped_id_and_lifecycle():
    tracker = FaceTracker(camera_prefix="cam_0", max_lost=3)

    q = FaceQualityMetrics(
        is_valid=True,
        quality_score=0.9,
        blur_score=150.0,
        is_blurry=False,
        mean_illumination=120.0,
        is_poorly_lit=False,
        aspect_ratio=1.2,
    )
    det = DetectedFace(bbox=(100, 100, 80, 80), confidence=0.92, quality=q)

    # Frame 1: Tentative state
    tracks_f1 = tracker.update([det])
    assert len(tracks_f1) == 1
    t1 = tracks_f1[0]
    assert t1.track_id == "cam_0_t1"
    assert t1.state == TrackState.TENTATIVE

    # Frame 2: Confirmed state
    tracks_f2 = tracker.update([det])
    assert len(tracks_f2) == 1
    assert tracks_f2[0].track_id == "cam_0_t1"
    assert tracks_f2[0].state == TrackState.CONFIRMED

    # Miss frame: Occluded state
    tracks_f3 = tracker.update([])
    # After max_lost=3 consecutive misses, track expires
    tracker.update([])
    tracker.update([])
    tracks_expired = tracker.update([])
    assert len(tracks_expired) == 0


def test_duplicate_suppression():
    tracker = FaceTracker(camera_prefix="c1", duplicate_iou_threshold=0.55)
    q = FaceQualityMetrics(
        is_valid=True, quality_score=0.9, blur_score=150.0, is_blurry=False,
        mean_illumination=120.0, is_poorly_lit=False, aspect_ratio=1.2
    )

    # Two heavily overlapping detections (IoU > 0.8)
    det1 = DetectedFace(bbox=(100, 100, 80, 80), confidence=0.95, quality=q)
    det2 = DetectedFace(bbox=(105, 102, 78, 80), confidence=0.70, quality=q)

    tracks = tracker.update([det1, det2])
    # The redundant lower-confidence detection should be pruned
    assert len(tracks) == 1
    assert tracks[0].confidence == 0.95


def test_static_poster_detection():
    tracker = FaceTracker(camera_prefix="c0")
    q = FaceQualityMetrics(
        is_valid=True, quality_score=0.9, blur_score=150.0, is_blurry=False,
        mean_illumination=120.0, is_poorly_lit=False, aspect_ratio=1.2
    )

    det_static = DetectedFace(bbox=(100, 100, 80, 80), confidence=0.90, quality=q)
    for _ in range(20):
        tracker.update([det_static])

    track = list(tracker.tracks.values())[0]
    assert track.is_static_poster is True


def test_prolonged_sadness_tracking():
    tracker = FaceTracker(camera_prefix="c0")
    q = FaceQualityMetrics(
        is_valid=True, quality_score=0.9, blur_score=150.0, is_blurry=False,
        mean_illumination=120.0, is_poorly_lit=False, aspect_ratio=1.2
    )
    det = DetectedFace(bbox=(100, 100, 80, 80), confidence=0.90, quality=q)
    tracks = tracker.update([det])
    track = tracks[0]

    probs_sad = {"sad": 0.85, "neutral": 0.15}
    probs_happy = {"happy": 0.90, "neutral": 0.10}

    # At t = 1000s, starts being sad
    track.update_expression_state("sad", 0.85, probs_sad, now=1000.0)
    assert track.sad_duration_seconds == 0.0
    assert track.is_prolonged_sad is False

    # At t = 1005s, sad for 5 seconds (< 10s threshold)
    track.update_expression_state("sad", 0.85, probs_sad, now=1005.0)
    assert track.sad_duration_seconds == 5.0
    assert track.is_prolonged_sad is False

    # At t = 1011s, sad for 11 seconds (>= 10s threshold)
    track.update_expression_state("sad", 0.85, probs_sad, now=1011.0)
    assert track.sad_duration_seconds == 11.0
    assert track.is_prolonged_sad is True

    # At t = 1012s, switches to happy -> resets sadness
    track.update_expression_state("happy", 0.90, probs_happy, now=1012.0)
    assert track.sad_duration_seconds == 0.0
    assert track.is_prolonged_sad is False

