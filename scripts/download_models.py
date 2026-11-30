"""
DualCam AI - Model Assets Downloader
Automates downloading required ONNX and MediaPipe model files for cloud deployment (Render/Docker)
or local setups without committing large weights to git.
"""

import os
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_ASSETS = {
    "face_detection_yunet_2023mar.onnx": {
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "min_size": 200_000,
    },
    "enet_b0_8_best_afew.onnx": {
        "url": "https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx?raw=true",
        "min_size": 15_000_000,
    },
    "face_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "min_size": 3_500_000,
    },
}


def download_all_models(dest_dir: Path = MODELS_DIR) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    all_success = True

    for filename, info in MODEL_ASSETS.items():
        filepath = dest_dir / filename
        min_size = info["min_size"]
        url = info["url"]

        if filepath.exists() and filepath.stat().st_size >= min_size:
            print(f"[ModelDownloader] {filename} is present and valid ({filepath.stat().st_size:,} bytes).")
            continue

        print(f"[ModelDownloader] Downloading {filename} from {url}...")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(filepath, "wb") as f:
                f.write(resp.read())

            downloaded_size = filepath.stat().st_size
            if downloaded_size < min_size:
                print(f"[ModelDownloader] Warning: {filename} size {downloaded_size} < expected {min_size}.")
                all_success = False
            else:
                print(f"[ModelDownloader] Successfully downloaded {filename} ({downloaded_size:,} bytes).")
        except Exception as e:
            print(f"[ModelDownloader] Error downloading {filename}: {e}")
            all_success = False

    return all_success


if __name__ == "__main__":
    success = download_all_models()
    sys.exit(0 if success else 1)
