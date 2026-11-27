# DualCam AI – System Audit Report (V2 Expression Engine Upgrade)

**Document Version:** 2.0  
**Target Architecture:** Windows Development & NVIDIA Jetson Orin Nano Production  
**Date:** November 2026  

---

## Executive Summary

An exhaustive engineering audit was performed on the existing DualCam AI pipeline across camera capture, face detection, face crop extraction, facial expression classification, temporal tracking, analytics aggregation, and system resource utilization.

The audit pinpointed the concrete technical root causes behind the 6 user-reported issues:
1. **Neutral Predicted Too Frequently (Neutral Bias)**
2. **Happy, Sad, and Other Expressions Misclassified**
3. **Rapid Prediction Fluctuation (Flicker)**
4. **Unreliable Multiple-Person Tracking**
5. **Camera 1 vs Camera 2 Output Discrepancies**
6. **Excessively High CPU Utilization (315% / ~96.5% System Total) and RAM Saturation**

---

## 1. Deep Component-by-Component Audit

### 1.1 Face Detection & Validation Audit
* **Current State:** OpenCV YuNet (`face_detection_yunet_2023mar.onnx`) downscaled to 640x360.
* **Findings & Failure Points:**
  - **No Face Quality Check:** Does not assess blurriness (Laplacian variance), contrast, or occlusion. Unclear or motion-blurred face crops are passed directly to inference.
  - **No Scale Bounds:** Faces smaller than 40x40 px or larger than 600x600 px are processed without validation. Tiny face crops lack facial detail, degrading into noise.
  - **No Landmark-Based Alignment:** Faces are extracted as axis-aligned bounding boxes with an arbitrary 15% margin padding. When the user tilts their head or turns slightly, eyes and mouth rotate out of canonical alignment. Because CNN facial emotion models are sensitive to spatial orientation, unaligned crops cause feature mismatch and collapse to the prior (Neutral).
  - **False Detections:** Background objects, posters, or clothing folds with face-like patterns pass detection if detection confidence crosses 0.5.

### 1.2 Image Preprocessing & Normalization Audit
* **Current State:** Grayscale conversion -> bilinear resize to 64x64 -> cast to `float32` in range [0, 255].
* **Findings & Failure Points:**
  - **Anamorphic Distortion:** Cropping non-square boxes and resizing directly to 64x64 squashes the face geometry, altering mouth-to-eye ratios.
  - **Zero Photometric Normalization:** No Contrast Limited Adaptive Histogram Equalization (CLAHE) or standardized z-score illumination normalization ((x - mean) / std). Logitech C920 provides crisp, auto-exposed frames, while the Acer built-in webcam outputs washed-out, high-noise frames. The neural network receives vastly different pixel distributions from the two cameras.

### 1.3 Expression Classifier & Neural Network Bias Audit
* **Current State:** Microsoft Emotion FERPlus ONNX model (`emotion_ferplus.onnx`).
* **Findings & Failure Points:**
  - **Training Set Imbalance:** FERPlus was trained on FER2013 annotations where Neutral and Happiness make up over 65% of the dataset, while Disgust and Fear are underrepresented (<3%).
  - **Neutral Dominance in Ambiguity:** When the network receives suboptimal crops (unaligned, low contrast, or squashed), intermediate feature activations fail to cross activation thresholds for nuanced classes (Sad, Fear, Disgust). The final dense layer defaults to the highest prior probability: Neutral.
  - **No Uncertainty / "Unknown" Class:** The classification simply executes `argmax(probabilities)`. If the top prediction is 28% Neutral, 26% Sad, and 24% Happy, the system announces "Neutral" with zero indication of uncertainty.

### 1.4 Face Tracking Implementation Audit
* **Current State:** Centroid and IoU tracker (`FaceTracker`) with `max_lost = 12` frames and greedy bipartite matching.
* **Findings & Failure Points:**
  - **Track ID Churn:** Simple IoU matching fails during rapid head movement or partial occlusions (e.g. hand touching face). The tracker loses the face, assigns a new `track_id`, and wipes out temporal smoothing history.
  - **No Track Lifecycle States:** Tracks are either active or dropped. There is no `tentative` confirmation state, allowing transient false detections (1-frame false positives from posters or background) to create phantom tracks.
  - **Lack of Camera Scoping:** Track IDs across `cam_0` and `cam_1` are plain integers (`1, 2, ...`), creating confusion when correlating multi-camera telemetry.

### 1.5 Temporal Smoothing & Prediction Fluctuations
* **Current State:** Exponential Moving Average (EMA) with fixed alpha = 0.35:
  $$P_{\text{smoothed}} = 0.35 \cdot P_{\text{raw}} + 0.65 \cdot P_{\text{prev}}$$
* **Findings & Failure Points:**
  - **Smoothing Inertia vs. Flicker Paradox:** A fixed alpha = 0.35 creates sluggish transitions from Neutral to a smile, yet if a tracker loses an ID and resets, the new track starts fresh with raw probabilities, causing visible prediction jumps.
  - **Stale Memory Retention:** The classifier stores track history in memory even if the tracker has reassigned or pruned the track, causing memory leakage.

### 1.6 Camera Consistency Audit (Hardware & Environmental Disparity)
* **Current State:** Cam 0 (`HD Pro Webcam C920`) vs Cam 1 (`ACER HD User Facing`).
* **Discrepancies Measured:**
  - **Resolution:** Cam 0 defaults to 1280x720; Cam 1 defaults to 640x480.
  - **Optics & Focal Length:** C920 has a wide-angle glass lens with autofocus; the laptop camera has a fixed-focus pinhole lens with heavy chromatic aberration and digital noise.
  - **Exposure & Color Balance:** Under indoor LED lighting, Cam 0 delivers high dynamic range with deep blacks; Cam 1 blows out highlights and crushes shadows.
  - **Result:** Identical facial expressions appear markedly different in pixel space to the model.

### 1.7 CPU & RAM Utilization Audit
* **Measured Benchmark (PID 296632):**
  - **CPU Usage:** **315.4%** (3+ full CPU cores pegged at 100%).
  - **RAM Usage:** **261.67 MB** process RSS (System RAM at 86.8%).
* **Bottlenecks Identified:**
  1. **Unthrottled In-Loop Detection:** YuNet face detection runs on **every single frame** across **both cameras** (30 + 30 = 60 CNN passes/sec ≈ 28.3 ms CPU time).
  2. **Unthrottled Inference:** FERPlus runs forward passes on every detected face in every frame (60 x 18.4 ms = 1104 ms of compute per second -> CPU bottleneck).
  3. **Continuous JPEG Compression:** `cv2.imencode('.jpg')` is executed for both camera feeds on every iteration (2 x 7.4 ms = 14.8 ms) regardless of whether any WebSocket or web client is actively viewing the stream.
  4. **Tight While Loop:** `time.sleep(max(0.005, frame_interval - elapsed))` starves when processing latency exceeds `frame_interval`, causing zero sleep and 100% thread spin.

---

## 2. Root Cause Mapping

| Problem Reported | Concrete Technical Root Cause |
|---|---|
| **1. Neutral predicted too frequently** | Lack of facial alignment; raw [0, 255] unnormalized input; FERPlus prior distribution bias; no contrast equalization (CLAHE). |
| **2. Happy/Sad misclassified** | Tight unaligned crop chops off mouth corners and brow furrows; aspect ratio distortion squashes features. |
| **3. Predictions fluctuate rapidly** | Tracker ID churn resets EMA smoothing; fixed EMA alpha lacks adaptive confidence weighting. |
| **4. Unreliable multi-person tracking** | Pure IoU matching without spatial motion tracking or tentative state verification; dead tracks lingering. |
| **5. Camera 1 vs Camera 2 inconsistent** | Cam 0 (720p C920) vs Cam 1 (480p Acer) have mismatched resolution, exposure, dynamic range, and noise profiles. |
| **6. High CPU & RAM utilization** | 60 CNN detection passes/sec + 60-120 CNN emotion passes/sec + 60 full JPEG compressions/sec on an unthrottled CPU loop. |

---

## 3. Remediation Architecture & Engineering Roadmap

```text
       RAW CAMERA STREAMS (Cam 0 & Cam 1)
                     |
            DECOUPLED FRAME QUEUE (Bounded, Latest-Only)
                     |
       PREPROCESSING & ILLUMINATION HARMONIZATION
             - CLAHE / Gamma Equalization
             - Exposure Mismatch Compensation
                     |
       FACE DETECTION & VALIDATION (Every N frames)
             - YuNet / SCRFD CNN
             - Minimum size (>48x48) & Bounding-box Validation
             - Laplacian Blur Rejection (var < 100)
             - 5-Point Affine Landmark Alignment (Canonical Pose)
                     |
       TRACKING WITH LIFECYCLE (Camera-Scoped IDs: c0_t1, c1_t1)
             - Tentative -> Confirmed -> Lost -> Expired
                     |
       BENCHMARKED PRODUCTION CLASSIFIER (Selected via Empirical Benchmark)
             - Benchmark: FERPlus vs EmotiEffLib MobileNet vs EfficientNet-B0
             - Softmax + Entropy-based "Unknown" Thresholding
             - Adaptive EMA Smoothing
                     |
       MEDIAPIPE COMPLEMENTARY FEATURE EXTRACTION
             - 478 Mesh Landmarks & 52 Facial Blendshapes (Action Units)
             - Decoupled from Primary Emotion Classifier
                     |
       AGGREGATED REAL-TIME ANALYTICS & DASHBOARD
             - Removed Flawed "Attention Index"
             - Real-time Latency, Quality, & Unknown Metrics
```

---

## 4. Next Action Steps
1. **Task 2:** Implement face validation (size, blur, aspect ratio) and 5-point landmark affine alignment.
2. **Task 3:** Run empirical benchmark comparing ONNX FERPlus vs MobileNet-based vs EfficientNet-B0 models on identical aligned validation data.
3. **Task 4:** Integrate MediaPipe Face Landmarker for 52 action unit blendshapes.
4. **Task 5 & 6:** Build robust camera-scoped tracking lifecycle and entropy-based temporal smoothing with Unknown classification.
5. **Task 7 & 8:** Implement CLAHE camera harmonization, inference decimation, and thread decoupling to drop CPU usage from 315% to <25%.
6. **Task 9:** Upgrade dashboard UI with model comparison, per-class metrics, quality badges, and clean telemetry.

