"""Backend capability checks; no model is downloaded or loaded here."""

from __future__ import annotations

import importlib.util
from typing import Any, Dict


def _has(name: str) -> bool:
    return bool(importlib.util.find_spec(name))


def backend_status() -> Dict[str, Any]:
    face_model = _has("face_recognition")
    camera = _has("cv2")
    mic = _has("sounddevice")
    return {
        "vision": {
            "backend": "face_recognition" if face_model else "image-fallback",
            "face_recognition": face_model,
            "opencv_camera": camera,
            "production_ready": face_model,
        },
        "audio": {
            "backend": "spectral-fallback",
            "microphone": mic,
            "production_ready": False,
            "asr": "external-command",
        },
        "storage": {"sqlite": True},
        "notes": [
            "image-fallback is an image descriptor, not face recognition",
            "spectral-fallback is a spectral descriptor, not speaker identification",
            "install requirements-optional.txt for camera/microphone support",
        ],
    }
