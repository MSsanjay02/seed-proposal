# DualCam AI API Specification

## Protocol Overview
DualCam AI exposes REST endpoints for camera status, configuration, and analytics history, as well as a high-frequency WebSocket stream for live frame annotations, expressions, and telemetry.

## REST Endpoints

### 1. Health & Telemetry
- **`GET /api/health`**
  - Response: System health, CPU/GPU temperature, memory usage.
- **`GET /api/cameras/status`**
  - Response: Status, resolution, and current measured FPS for both `cam_0` and `cam_1`.

### 2. Analytics
- **`GET /api/analytics/realtime`**
  - Response: Latest facial expression distribution across both camera feeds.
- **`GET /api/analytics/history`**
  - Query Params: `start_time`, `end_time`, `window_seconds`.
  - Response: Aggregated temporal emotion trends and engagement scores.

## WebSocket API
- **Endpoint**: `/ws/stream`
- **Data format**: JSON
- **Frequency**: Configurable (10 Hz - 30 Hz)
- **Payload Schema**:
```json
{
  "timestamp": 1718000000.123,
  "cameras": {
    "cam_0": {
      "status": "connected",
      "fps": 30.0,
      "faces": [
        {
          "track_id": 1,
          "bbox": [120, 80, 240, 200],
          "expression": "happy",
          "confidence": 0.94,
          "probabilities": {
            "happy": 0.94,
            "neutral": 0.04,
            "surprise": 0.02
          }
        }
      ]
    },
    "cam_1": {
      "status": "connected",
      "fps": 30.0,
      "faces": []
    }
  },
  "aggregated": {
    "dominant_expression": "happy",
    "total_faces_detected": 1,
    "attention_score": 0.88
  }
}
```
