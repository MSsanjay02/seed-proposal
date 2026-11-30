# DualCam AI - Deployment Guide (Render & Vercel)

This guide documents how to deploy **DualCam AI V2** to **Render** (AI Backend & WebSockets) and **Vercel** (Global Edge Frontend).

---

## 1. Cloud Architecture Overview

```
                      ┌────────────────────────────────────────┐
                      │             User Browser               │
                      │  (Laptop / Mobile / Edge Device)      │
                      └──────────────┬───────────────────┬─────┘
                                     │                   │
                     HTML/JS/Static  │                   │ WebRTC / Base64 Push
                     Assets (Edge)   │                   │ & WebSocket Telemetry
                                     ▼                   ▼
                      ┌──────────────────────┐   ┌───────────────────────────────┐
                      │   Vercel Frontend    │   │      Render Cloud Backend     │
                      │  (Global Edge CDN)   │   │  (Docker / FastAPI / ONNX)    │
                      │                      │   │                               │
                      │ - Responsive UI      │   │ - EmotiEffLib EfficientNet-B0 │
                      │ - FACS Radar Charts  │   │ - MediaPipe 52 Blendshapes    │
                      │ - Client Camera Push │   │ - YuNet Canonical Alignment   │
                      │ - Live Alerts        │   │ - Synthetic Fallback Feed     │
                      └──────────────────────┘   └───────────────────────────────┘
```

### Why Render & Vercel?
1. **Render (Cloud Backend Service):**
   * Runs persistent Python/Uvicorn processes and long-running background threads.
   * Native WebSocket support (`/ws/stream`) without connection timeouts.
   * Full Docker runtime with system libraries (`libgl1`, `libglib2.0-0`, `libgomp1`) and pre-trained neural networks (ONNX Runtime CPU & MediaPipe).
2. **Vercel (Frontend Edge Hosting):**
   * Instant global CDN caching for the dashboard web interface.
   * Zero-config static & SPA serving from `public/index.html`.
   * Seamless client-side camera streaming (`navigator.mediaDevices.getUserMedia`) sending frames directly to the Render AI backend.

---

## 2. Deploy Backend on Render (Step-by-Step)

The repository includes a ready-to-use `render.yaml` Blueprint and a multi-stage `Dockerfile`.

### Option A: 1-Click Blueprint (Recommended)
1. Log into your [Render Dashboard](https://dashboard.render.com).
2. Click **New +** in the top navigation and select **Blueprint**.
3. Connect your GitHub repository: `https://github.com/MSsanjay02/seed-proposal.git`.
4. Render will read `render.yaml` automatically and configure the `dualcam-ai-backend` Docker service.
5. Click **Apply**.
6. Render builds the Docker image, downloads AI models via `scripts/download_models.py`, and starts Uvicorn.
7. Once finished, Render provides your public URL:
   ```
   https://dualcam-ai-backend.onrender.com
   ```

### Option B: Manual Web Service Setup
1. In Render, select **New +** -> **Web Service**.
2. Select your repository: `seed-proposal`.
3. Set the following settings:
   * **Name:** `dualcam-ai-backend`
   * **Language / Runtime:** `Docker`
   * **Branch:** `main`
   * **Health Check Path:** `/api/health`
4. Add Environment Variables:
   * `PORT`: `10000`
   * `ENABLE_DEMO_FEED`: `true`
5. Click **Create Web Service**.

---

## 3. Deploy Frontend on Vercel (Step-by-Step)

The repository includes `vercel.json` and `public/index.html` configured for Vercel edge deployment.

1. Log into your [Vercel Dashboard](https://vercel.com/dashboard).
2. Click **Add New...** -> **Project**.
3. Import your GitHub repository: `https://github.com/MSsanjay02/seed-proposal.git`.
4. Vercel automatically detects the static configuration in `vercel.json`.
5. Under **Project Settings**, keep default settings (or customize name).
6. Click **Deploy**.
7. In under 30 seconds, your site will be live at:
   ```
   https://seed-proposal.vercel.app
   ```

---

## 4. Connecting Vercel to your Render Backend

If you want Vercel to route API calls directly to your Render backend:

1. Update `vercel.json` with your exact Render domain:
   ```json
   {
     "version": 2,
     "rewrites": [
       {
         "source": "/api/:match*",
         "destination": "https://YOUR-RENDER-APP.onrender.com/api/:match*"
       },
       {
         "source": "/ws/:match*",
         "destination": "https://YOUR-RENDER-APP.onrender.com/ws/:match*"
       },
       {
         "source": "/(.*)",
         "destination": "/index.html"
       }
     ]
   }
   ```
2. Commit and push to `main` — Vercel will redeploy automatically.

---

## 5. Cloud Camera Modes

Because cloud servers in data centers do not have physical USB webcams attached, DualCam AI V2 includes two cloud-native camera modes:

1. **Synthetic Demo Feed (Out-of-the-Box):**
   * If physical `/dev/video*` or DirectShow devices are not detected, `SyntheticCameraAdapter` activates automatically.
   * Generates organic facial movements, eye blinks, and emotional smile curves to demonstrate the YuNet face detector and EmotiEffLib classifier live.
2. **Client-Side Browser Webcam Streaming:**
   * Click **🎥 Stream My Webcam** in the dashboard header.
   * The browser captures your local laptop camera via `navigator.mediaDevices.getUserMedia` and streams frames to `/api/cameras/push_frame`.
   * The Render backend detects your actual face and predicts expressions in real time.
