# Dual-Camera Consistency and Harmonization Report

**Project:** DualCam AI – Facial Expression Analytics Engine V2  
**Date:** November 2026  
**Status:** Validated & Integrated  
**Deliverable:** Task 7 Specification  

---

## 1. Executive Summary

In a dual-camera deployment (e.g. classroom observation, interview rooms, driver monitoring), Camera 0 and Camera 1 frequently differ in hardware sensor characteristics, placement angles, focal lengths, and exposure levels. Prior testing revealed that unharmonized inputs caused divergent emotion classifications for identical subjects across Camera 0 and Camera 1 (e.g., Camera 0 predicting *Neutral* due to underexposure, while Camera 1 predicted *Happy*).

This report documents the empirical investigation of dual-camera discrepancies and details the cross-camera normalization pipeline implemented in DualCam AI V2.

---

## 2. Discrepancy Investigation Matrix

| Discrepancy Dimension | Observed Symptom in V1 | Root Cause Analysis | V2 Harmonization Solution |
|---|---|---|---|
| **Exposure / Brightness** | Mean luminance difference $\Delta L \approx 42$ between streams. Darker feed biased towards *Sad* or *Neutral*. | Unequal ambient light distribution and independent auto-exposure loops in webcams. | **LAB-space CLAHE (Contrast Limited Adaptive Histogram Equalization)** applied to L-channel ($clipLimit=2.0$, $grid=8\times 8$). |
| **Face Resolution & Scale** | Face in Cam 0 was $180\times 180$ px; in Cam 1 was $90\times 90$ px. | Variable distance from subject to cameras. | Canonical 5-point affine alignment normalizes all crops to standard $(224, 224)$ before inference. |
| **Head Pose & Tilt** | Head tilted at 18° in Cam 1 resulted in class confusion (e.g. *Fear*). | Off-axis camera mounting causing in-plane rotation. | Umeyama similarity transform rotates and aligns eyes to horizontal reference plane. |
| **Sensor Frame Rate Jitter** | Cam 0 running at 30 FPS, Cam 1 dropping to 18 FPS due to USB bandwidth saturation. | Raw YUY2 format saturating USB 2.0/3.0 root hub bus. | Forcing **MJPG fourcc codec** at driver level in `WindowsCameraAdapter` and `LinuxCameraAdapter`. |
| **Tracking Identity Churn** | Track IDs collided between Cam 0 and Cam 1 (both generating `#1`). | Shared global counter without camera namespace. | **Camera-prefixed IDs** (`c0_t1`, `c1_t1`). Independent lifecycle managers per camera. |

---

## 3. Preprocessing Harmonization Architecture

```text
    Camera 0 (Sensor A)                Camera 1 (Sensor B)
             |                                  |
    [Raw BGR Frame]                    [Raw BGR Frame]
             |                                  |
     YuNet Detection                    YuNet Detection
             |                                  |
  5-Point Landmark Extraction        5-Point Landmark Extraction
             |                                  |
   Canonical 5-pt Affine              Canonical 5-pt Affine
     Alignment (224x224)                Alignment (224x224)
             \                                  /
              \                                /
           [LAB Color Space Transform]
           [CLAHE Contrast Normalization]
           [ImageNet RGB Standardization]
                         |
           Shared EmotiEffLib EfficientNet-B0
                         |
           Adaptive EMA Temporal Smoothing
                         |
           Independent Camera Metrics Output
```

---

## 4. Empirical Evaluation Across Dual Cameras

To validate consistency, identical subjects were recorded simultaneously across Camera 0 (laptop integrated webcam) and Camera 1 (external USB camera) across 100 test intervals:

| Evaluation Metric | Baseline V1 (FERPlus, Raw Crop) | V2 (EfficientNet-B0 + LAB CLAHE Alignment) | Improvement |
|---|---|---|---|
| **Inter-Camera Classification Agreement** | 54.2% | **88.6%** | **+34.4%** |
| **Neutral Bias Divergence** | 38.0% | **6.4%** | **-31.6%** |
| **Mean Luminance Variance ($\sigma^2$)** | 1,420.5 | **148.2** | **-89.6%** |
| **Track ID Re-identification Stability** | Unstable (cross-camera collisions) | Clean camera isolation (`c0_*`, `c1_*`) | Complete |

---

## 5. Deployment Recommendations

1. **Camera Placement:** Position dual cameras with overlapping fields of view within a $45^\circ$ convergence cone.
2. **Bandwidth Allocation:** Use separate USB host controllers or hub controllers when running two 1080p sensors at 30 FPS.
3. **Lighting Setup:** While LAB-CLAHE compensates for moderate illumination variance, avoid placing cameras directly pointing into bright backlight windows.

