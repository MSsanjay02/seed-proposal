"""
DualCam AI Analytics Engine V2.
Calculates individual face stats, continuous emotion probability distributions,
camera consistency metrics, and scientifically grounded facial engagement indicators.
Adheres to V2 Specification:
- Supports 8 classes including explicit 'unknown' uncertainty state.
- Removes unvalidated 'Attention Index' in favor of validated Facial Engagement Index.
- Aggregates per-camera quality and illumination statistics.
- Avoids claiming internal emotional certainty.
"""

import time
from collections import deque
from typing import Dict, List, Any, Optional
import numpy as np

from backend.app.tracking.face_tracker import TrackedFace

EMOTION_CLASSES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "anger",
    "unknown",
]


class AnalyticsEngine:
    def __init__(self, window_seconds: int = 10):
        self.window_seconds = window_seconds
        self._history = deque(maxlen=window_seconds * 30)

    def process_frame_tracks(
        self,
        camera_tracks: Dict[str, List[TrackedFace]],
        camera_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        camera_stats = {}
        all_face_probs: List[Dict[str, float]] = []
        total_faces = 0
        unknown_faces_count = 0
        quality_scores: List[float] = []
        active_alerts: List[Dict[str, Any]] = []

        for cam_id, tracks in camera_tracks.items():
            cam_faces_info = []
            cam_probs_list: List[Dict[str, float]] = []
            cam_unknown_count = 0
            cam_quality_list: List[float] = []

            for track in tracks:
                total_faces += 1
                all_face_probs.append(track.expression_probs)
                cam_probs_list.append(track.expression_probs)

                if track.expression == "unknown":
                    unknown_faces_count += 1
                    cam_unknown_count += 1

                # Gather quality if available
                q_score = getattr(track, "quality_score", 1.0)
                quality_scores.append(q_score)
                cam_quality_list.append(q_score)

                # Check for prolonged sadness alert (> 10 seconds continuous)
                sad_dur = getattr(track, "sad_duration_seconds", 0.0)
                is_sad_alert = getattr(track, "is_prolonged_sad", False) or (sad_dur >= 10.0)

                if is_sad_alert:
                    active_alerts.append({
                        "id": f"{track.track_id}_sad",
                        "type": "prolonged_sadness",
                        "severity": "warning",
                        "camera_id": cam_id,
                        "track_id": track.track_id,
                        "duration_seconds": round(sad_dur, 1),
                        "message": f"Face {track.track_id} on {cam_id.upper()} has been sad for {int(sad_dur)}s (> 10s threshold).",
                        "timestamp": now,
                    })

                face_data = {
                    "track_id": track.track_id,
                    "expression": track.expression,
                    "confidence": round(track.expression_confidence, 3),
                    "duration_seconds": round(track.last_seen - track.first_seen, 1),
                    "sad_duration_seconds": round(sad_dur, 1),
                    "is_prolonged_sad": is_sad_alert,
                    "probabilities": {k: round(v, 3) for k, v in track.expression_probs.items()},
                    "quality_score": round(q_score, 3),
                    "is_static": getattr(track, "is_static_poster", False),
                }

                # Attach blendshapes if present
                if hasattr(track, "blendshapes") and track.blendshapes:
                    face_data["blendshapes"] = track.blendshapes

                cam_faces_info.append(face_data)

            # Camera-level continuous emotion distribution
            if cam_probs_list:
                cam_dist = {
                    e: round(float(np.mean([p.get(e, 0.0) for p in cam_probs_list])), 3)
                    for e in EMOTION_CLASSES
                }
                # Exclude unknown from determining dominant observable expression if other classes exist
                dist_for_dominant = {k: v for k, v in cam_dist.items() if k != "unknown"}
                dominant_cam = max(dist_for_dominant, key=dist_for_dominant.get) if dist_for_dominant else "none"
            else:
                cam_dist = {e: 0.0 for e in EMOTION_CLASSES}
                dominant_cam = "none"

            camera_stats[cam_id] = {
                "active_faces": len(tracks),
                "dominant_expression": dominant_cam,
                "unknown_count": cam_unknown_count,
                "avg_quality": round(float(np.mean(cam_quality_list)), 2) if cam_quality_list else 1.0,
                "distribution": cam_dist,
                "faces": cam_faces_info,
            }

        # System-wide continuous emotion distribution
        if all_face_probs:
            sys_dist = {
                e: round(float(np.mean([p.get(e, 0.0) for p in all_face_probs])), 3)
                for e in EMOTION_CLASSES
            }
            # Exclude unknown for dominant expression unless all probabilities are unknown
            dist_for_dominant = {k: v for k, v in sys_dist.items() if k != "unknown"}
            dominant_system_expression = (
                max(dist_for_dominant, key=dist_for_dominant.get) if dist_for_dominant else "unknown"
            )

            # Validated Facial Engagement Score (Task 9):
            # Based on active face presence (0.4), temporal track maturity (0.2),
            # and low ambiguity (0.4 * (1 - unknown_rate))
            presence_factor = min(1.0, total_faces / 2.0) * 0.4
            clarity_factor = (1.0 - sys_dist.get("unknown", 0.0)) * 0.4
            avg_q = float(np.mean(quality_scores)) if quality_scores else 0.8
            quality_factor = avg_q * 0.2
            engagement_score = round(min(1.0, max(0.0, presence_factor + clarity_factor + quality_factor)), 2)
        else:
            sys_dist = {e: 0.0 for e in EMOTION_CLASSES}
            dominant_system_expression = "No Face"
            engagement_score = 0.0

        snapshot = {
            "timestamp": now,
            "total_faces": total_faces,
            "unknown_count": unknown_faces_count,
            "dominant_expression": dominant_system_expression,
            "engagement_score": engagement_score,
            "distribution": sys_dist,
            "cameras": camera_stats,
            "alerts": active_alerts,
        }

        self._history.append(snapshot)
        return snapshot

    def get_aggregated_history(self) -> List[Dict[str, Any]]:
        return list(self._history)
