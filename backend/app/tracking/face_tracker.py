"""
Camera-Scoped Face Tracker with Lifecycle Management & Duplicate Suppression.
Adheres to Task 5:
- Independent camera-specific tracking with prefixed IDs (e.g. c0_t1, c1_t1).
- Lifecycle states: TENTATIVE -> CONFIRMED -> OCCLUDED -> EXPIRED.
- Duplicate suppression via intra-camera IoU non-maximum pruning.
- Temporary occlusion tolerance (up to 15 frames) without ID churn.
- No identity recognition or cross-camera matching.
"""

import time
from enum import Enum
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from backend.app.detection.face_detector import DetectedFace


class TrackState(str, Enum):
    TENTATIVE = "tentative"      # Seen 1 frame; awaiting confirmation
    CONFIRMED = "confirmed"      # Seen >= 2 frames; fully active
    OCCLUDED = "occluded"        # Temporarily lost (under 15 frames)
    EXPIRED = "expired"          # Purged


class TrackedFace:
    def __init__(
        self,
        camera_prefix: str,
        numeric_id: int,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        landmarks: List[Tuple[int, int]] = None,
    ):
        self.camera_prefix = camera_prefix
        self.numeric_id = numeric_id
        self.track_id = f"{camera_prefix}_t{numeric_id}"
        self.bbox = bbox  # (x, y, w, h)
        self.confidence = confidence
        self.landmarks = landmarks or []
        self.state = TrackState.TENTATIVE
        
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.hits = 1
        self.lost_frames = 0
        self.smoothed_bbox = list(bbox)
        
        # Centroid history for static poster detection
        cx, cy = bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0
        self.centroid_history = [(cx, cy)]

        # Emotion state
        self.expression: str = "unknown"
        self.expression_confidence: float = 0.0
        self.expression_probs: Dict[str, float] = {}

        # Prolonged sadness tracking (> 10s threshold)
        self.sad_start_time: Optional[float] = None
        self.sad_duration_seconds: float = 0.0
        self.is_prolonged_sad: bool = False

    def update_expression_state(
        self,
        expression: str,
        confidence: float,
        probs: Dict[str, float],
        now: Optional[float] = None,
    ) -> None:
        """Updates emotion classification and tracks sustained sadness duration."""
        self.expression = expression
        self.expression_confidence = confidence
        self.expression_probs = probs

        current_time = now if now is not None else time.time()

        if expression == "sad":
            if self.sad_start_time is None:
                self.sad_start_time = current_time
            self.sad_duration_seconds = round(current_time - self.sad_start_time, 1)
            if self.sad_duration_seconds >= 10.0:
                self.is_prolonged_sad = True
        else:
            self.sad_start_time = None
            self.sad_duration_seconds = 0.0
            self.is_prolonged_sad = False

    def update(
        self,
        new_bbox: Tuple[int, int, int, int],
        confidence: float,
        landmarks: List[Tuple[int, int]] = None,
    ):
        self.last_seen = time.time()
        self.hits += 1
        self.lost_frames = 0
        self.confidence = confidence

        # Transition to confirmed after 2 consecutive detections
        if self.hits >= 2 and self.state == TrackState.TENTATIVE:
            self.state = TrackState.CONFIRMED

        if self.state == TrackState.OCCLUDED:
            self.state = TrackState.CONFIRMED

        if landmarks:
            self.landmarks = landmarks

        # Smooth bbox jitter (alpha = 0.45)
        alpha = 0.45
        self.smoothed_bbox = [
            int(alpha * n + (1 - alpha) * s)
            for n, s in zip(new_bbox, self.smoothed_bbox)
        ]
        self.bbox = tuple(self.smoothed_bbox)

        # Track centroid history (keep last 20 frames)
        cx, cy = self.bbox[0] + self.bbox[2] / 2.0, self.bbox[1] + self.bbox[3] / 2.0
        self.centroid_history.append((cx, cy))
        if len(self.centroid_history) > 20:
            self.centroid_history.pop(0)

    def mark_missed(self):
        self.lost_frames += 1
        if self.lost_frames > 0:
            self.state = TrackState.OCCLUDED

    @property
    def is_static_poster(self) -> bool:
        """Flags static images/posters if centroid has zero movement over 15+ frames."""
        if len(self.centroid_history) < 15:
            return False
        xs = [pt[0] for pt in self.centroid_history]
        ys = [pt[1] for pt in self.centroid_history]
        std_x = np.std(xs)
        std_y = np.std(ys)
        return bool((std_x < 0.25) and (std_y < 0.25))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "state": self.state.value,
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 3),
            "duration_seconds": round(self.last_seen - self.first_seen, 1),
            "expression": self.expression,
            "expression_confidence": round(self.expression_confidence, 3),
            "expression_probabilities": {
                k: round(v, 3) for k, v in self.expression_probs.items()
            },
            "is_static": self.is_static_poster,
            "sad_duration_seconds": self.sad_duration_seconds,
            "is_prolonged_sad": self.is_prolonged_sad,
        }


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


class FaceTracker:
    """Manages tracking lifecycle for a single camera stream."""

    def __init__(
        self,
        camera_prefix: str = "c0",
        max_lost: int = 15,
        iou_threshold: float = 0.30,
        duplicate_iou_threshold: float = 0.55,
    ):
        self.camera_prefix = camera_prefix
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        self.dup_threshold = duplicate_iou_threshold
        self.tracks: Dict[str, TrackedFace] = {}
        self._next_numeric_id = 1

    def update(self, detections: List[DetectedFace]) -> List[TrackedFace]:
        # Track all confident detections; quality metric informs classification
        valid_detections = [d for d in detections if d.confidence >= 0.45]

        track_keys = list(self.tracks.keys())
        matched_tracks = set()
        matched_detections = set()

        if valid_detections and track_keys:
            iou_matrix = np.zeros((len(track_keys), len(valid_detections)))
            for t_idx, t_key in enumerate(track_keys):
                for d_idx, det in enumerate(valid_detections):
                    iou_matrix[t_idx, d_idx] = compute_iou(self.tracks[t_key].bbox, det.bbox)

            while True:
                max_iou = np.max(iou_matrix)
                if max_iou < self.iou_threshold:
                    break
                t_idx, d_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                t_key = track_keys[t_idx]
                det = valid_detections[d_idx]

                self.tracks[t_key].update(det.bbox, det.confidence, det.landmarks)
                matched_tracks.add(t_key)
                matched_detections.add(d_idx)
                iou_matrix[t_idx, :] = -1.0
                iou_matrix[:, d_idx] = -1.0

        # Mark unmatched tracks as missed/occluded
        for t_key in track_keys:
            if t_key not in matched_tracks:
                self.tracks[t_key].mark_missed()

        # Register unmatched valid detections as new tentative tracks
        for d_idx, det in enumerate(valid_detections):
            if d_idx not in matched_detections:
                track = TrackedFace(
                    self.camera_prefix,
                    self._next_numeric_id,
                    det.bbox,
                    det.confidence,
                    det.landmarks,
                )
                self.tracks[track.track_id] = track
                self._next_numeric_id += 1

        # Intra-camera duplicate suppression
        self._suppress_duplicates()

        # Expire dead tracks
        expired_keys = [
            k for k, t in self.tracks.items()
            if t.lost_frames > self.max_lost or (t.state == TrackState.TENTATIVE and t.lost_frames > 1)
        ]
        for k in expired_keys:
            del self.tracks[k]

        # Return active tracks (confirmed or tentative with 0 lost frames)
        return [
            t for t in self.tracks.values()
            if t.state == TrackState.CONFIRMED or (t.state == TrackState.TENTATIVE and t.lost_frames == 0)
        ]

    def _suppress_duplicates(self):
        """Prunes overlapping redundant tracks within the same camera feed."""
        track_list = list(self.tracks.values())
        to_remove = set()

        for i in range(len(track_list)):
            for j in range(i + 1, len(track_list)):
                t1, t2 = track_list[i], track_list[j]
                if t1.track_id in to_remove or t2.track_id in to_remove:
                    continue

                iou = compute_iou(t1.bbox, t2.bbox)
                if iou > self.dup_threshold:
                    # Remove the track with fewer hits or lower confidence
                    if t1.hits < t2.hits or t1.confidence < t2.confidence:
                        to_remove.add(t1.track_id)
                    else:
                        to_remove.add(t2.track_id)

        for tid in to_remove:
            if tid in self.tracks:
                del self.tracks[tid]
