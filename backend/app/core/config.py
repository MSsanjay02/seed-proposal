"""
Unified cross-platform configuration manager for DualCam AI.
Merges base configuration with platform-specific and environment-specific configs.
"""

import os
from pathlib import Path
from typing import Any, Dict
import yaml
from pydantic import BaseModel, Field

from backend.app.core.platform import PlatformDetector, PlatformType


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class AppConfig:
    """Manages loading and merging base, platform-specific, and environment configs."""

    def __init__(self, root_dir: Path | None = None, forced_platform: str | None = None):
        if root_dir is None:
            # Assume repo root is two levels up from backend/app/core/
            self.root_dir = Path(__file__).resolve().parent.parent.parent.parent
        else:
            self.root_dir = root_dir

        self.config_dir = self.root_dir / "config"
        self.detected_platform = PlatformDetector.detect_platform()
        
        if forced_platform:
            self.platform_name = forced_platform
        else:
            self.platform_name = (
                "windows" if self.detected_platform == PlatformType.WINDOWS else "jetson"
            )

        self._raw_config: Dict[str, Any] = self._load_and_merge()

    def _load_yaml(self, file_path: Path) -> Dict[str, Any]:
        if not file_path.exists():
            return {}
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = yaml.safe_load(f)
                return content or {}
        except Exception as e:
            print(f"[Config] Warning: Failed to load {file_path}: {e}")
            return {}

    def _load_and_merge(self) -> Dict[str, Any]:
        # 1. Base config
        base_path = self.config_dir / "base.yaml"
        config = self._load_yaml(base_path)

        # 2. Platform config (windows.yaml or jetson.yaml)
        platform_file = f"{self.platform_name}.yaml"
        platform_path = self.config_dir / platform_file
        if platform_path.exists():
            platform_override = self._load_yaml(platform_path)
            config = deep_merge(config, platform_override)

        # 3. Environment config (development.yaml or production.yaml)
        env_name = os.getenv("DUALCAM_ENV", "development").lower()
        env_path = self.config_dir / f"{env_name}.yaml"
        if env_path.exists():
            env_override = self._load_yaml(env_path)
            config = deep_merge(config, env_override)

        # 4. Environment variable overrides
        if "DUALCAM_CAM0_INDEX" in os.environ:
            try:
                config.setdefault("camera", {}).setdefault("cameras", {}).setdefault("camera_0", {})["index"] = int(os.environ["DUALCAM_CAM0_INDEX"])
            except ValueError:
                pass
        if "DUALCAM_CAM1_INDEX" in os.environ:
            try:
                config.setdefault("camera", {}).setdefault("cameras", {}).setdefault("camera_1", {})["index"] = int(os.environ["DUALCAM_CAM1_INDEX"])
            except ValueError:
                pass

        return config

    def get(self, key_path: str, default: Any = None) -> Any:
        """Lookup configuration using dot-notation: e.g. 'camera.width'"""
        keys = key_path.split(".")
        current = self._raw_config
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        return current

    @property
    def raw(self) -> Dict[str, Any]:
        return self._raw_config


# Global config instance helper
_global_config: AppConfig | None = None


def get_config(reload: bool = False) -> AppConfig:
    global _global_config
    if _global_config is None or reload:
        _global_config = AppConfig()
    return _global_config
