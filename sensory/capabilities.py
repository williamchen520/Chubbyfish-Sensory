"""Backend capability checks; no model is downloaded or loaded here."""

from __future__ import annotations

import importlib.util
from typing import Any, Dict

from .asr import available as asr_available


def _has(name: str) -> bool:
    return bool(importlib.util.find_spec(name))


def backend_status() -> Dict[str, Any]:
    face_model = _has("face_recognition")
    insightface = _has("insightface")
    camera = _has("cv2")
    mic = _has("sounddevice")
    resemblyzer = _has("resemblyzer")
    return {
        "vision": {
            "backend": ("insightface" if insightface else
                        ("face_recognition" if face_model else "image-fallback")),
            "insightface": insightface,
            "face_recognition": face_model,
            "opencv_camera": camera,
            "production_ready": bool(face_model or insightface),
        },
        "audio": {
            "backend": "resemblyzer" if resemblyzer else "spectral-fallback",
            "resemblyzer": resemblyzer,
            "microphone": mic,
            "production_ready": resemblyzer,
            "asr": "faster-whisper" if asr_available() else "external-command",
        },
        "storage": {"sqlite": True},
        "notes": [
            "InsightFace and Resemblyzer run locally; models are cached outside the repo",
            "image-fallback and spectral-fallback remain for missing models or no-face images",
            "ASR: local faster-whisper when installed; otherwise pass an external command",
        ],
    }
