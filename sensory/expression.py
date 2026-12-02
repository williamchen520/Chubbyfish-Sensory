"""Low-level facial-expression evidence.

Uses InsightFace 5 keypoints for a weak smile/mouth-width heuristic.  This is
NOT a facial-action-unit or emotion classifier; it is deliberately marked as
low confidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_APP = None
_ERROR = ""


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _app():
    global _APP, _ERROR
    try:
        import cv2  # type: ignore
        from insightface.app import FaceAnalysis  # type: ignore
    except ImportError:
        return None
    try:
        if _APP is None:
            _APP = FaceAnalysis(
                name="buffalo_s",
                allowed_modules=["detection", "landmark_2d_106"],
                providers=["CPUExecutionProvider"],
            )
            _APP.prepare(ctx_id=-1, det_size=(640, 640))
        return _APP
    except Exception as exc:
        _ERROR = str(exc)[:200]
        return None


def analyze_image(path: str | Path, baseline: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    app = _app()
    if app is None:
        return {"available": False, "kind": "expression", "reason": _ERROR or "insightface unavailable"}
    try:
        import cv2  # type: ignore
        frame = cv2.imread(str(path))
        if frame is None:
            return {"available": False, "kind": "expression", "reason": "image unreadable"}
        faces = app.get(frame)
        if not faces:
            return {"available": False, "kind": "expression", "reason": "no face detected"}
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        kps = np.asarray(face.kps, dtype=np.float32)
        left_eye, right_eye, nose, mouth_left, mouth_right = kps[:5]
        eye_dist = float(np.linalg.norm(left_eye - right_eye))
        mouth_width = float(np.linalg.norm(mouth_left - mouth_right))
        face_width = float(face.bbox[2] - face.bbox[0])
        if eye_dist <= 1e-6 or face_width <= 1e-6:
            return {"available": False, "kind": "expression", "reason": "invalid landmarks"}
        mouth_eye = mouth_width / eye_dist
        mouth_face = mouth_width / face_width
        if baseline:
            base = float(baseline.get("mouth_eye_ratio", 0.95))
            delta = mouth_eye - base
            smile = _clamp(0.5 + delta * 2.2)
        else:
            delta = mouth_eye - 0.95
            smile = _clamp(delta / 0.35)
        quality = _clamp(face_width / max(1.0, frame.shape[1]) * 2.0, 0.2, 0.9)
        return {
            "available": True,
            "kind": "expression",
            "backend": "insightface:kps-heuristic",
            "features": {
                "mouth_eye_ratio": round(mouth_eye, 4),
                "mouth_face_ratio": round(mouth_face, 4),
                "face_width_px": round(face_width, 1),
            },
            "smile_hint": round(smile, 3),
            "expression_hint": "smile" if smile >= 0.55 else "neutral",
            "confidence": round(_clamp(0.25 + 0.25 * quality, 0.2, 0.5), 3),
            "quality": round(quality, 3),
            "baseline_used": bool(baseline),
            "baseline_delta": {"mouth_eye_ratio": round(delta, 4)},
            "notes": ["5-keypoint heuristic; not AU detection", "not an emotion ground truth"],
        }
    except Exception as exc:
        return {"available": False, "kind": "expression", "reason": str(exc)[:200]}


def summary(row: Dict[str, Any]) -> str:
    if not row.get("available"):
        return "表情：不可用"
    hint = row.get("expression_hint", "neutral")
    smile = float(row.get("smile_hint", 0.0))
    return f"表情：{hint}；嘴角宽度线索 {smile:.2f}（仅弱证据）"
