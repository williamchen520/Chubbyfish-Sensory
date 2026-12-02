"""Low-level facial-expression evidence.

Uses InsightFace 5 keypoints for a weak smile/mouth-width heuristic.  This is
NOT a facial-action-unit or emotion classifier; it is deliberately marked as
low confidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import os
from pathlib import Path as _Path

import numpy as np

_APP = None
_ERROR = ""
_MP = None
_MP_ERROR = ""


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _mediapipe_model() -> _Path:
    return _Path(os.environ.get(
        "SENSORY_MEDIAPIPE_MODEL",
        str(_Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"),
    ))


def _mediapipe():
    global _MP, _MP_ERROR
    try:
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks import python as mp_python  # type: ignore
        from mediapipe.tasks.python import vision  # type: ignore
    except Exception as exc:
        _MP_ERROR = str(exc)[:200]
        return None
    model = _mediapipe_model()
    if not model.exists():
        _MP_ERROR = f"model missing: {model}"
        return None
    try:
        if _MP is None:
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
            )
            _MP = vision.FaceLandmarker.create_from_options(options)
        return _MP
    except Exception as exc:
        _MP_ERROR = str(exc)[:200]
        return None


def _mediapipe_analyze(path: str | Path, baseline: Optional[Dict[str, float]]) -> Optional[Dict[str, Any]]:
    landmarker = _mediapipe()
    if landmarker is None:
        return None
    try:
        import mediapipe as mp  # type: ignore
        image = mp.Image.create_from_file(str(path))
        result = landmarker.detect(image)
        if not result.face_blendshapes:
            return None
        scores = {item.category_name: float(item.score)
                  for item in result.face_blendshapes[0]}
        smile = (scores.get("mouthSmileLeft", 0.0) + scores.get("mouthSmileRight", 0.0)) / 2.0
        frown = (scores.get("mouthFrownLeft", 0.0) + scores.get("mouthFrownRight", 0.0)) / 2.0
        jaw = scores.get("jawOpen", 0.0)
        brow = scores.get("browInnerUp", 0.0)
        blink = (scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0)) / 2.0
        if baseline:
            base = float(baseline.get("smile", 0.0))
            smile_hint = _clamp(0.5 + (smile - base) * 2.0)
        else:
            smile_hint = _clamp(smile)
        landmarks = result.face_landmarks[0] if result.face_landmarks else []
        mouth_eye = 0.0
        if landmarks:
            def dist(i, j):
                return ((landmarks[i].x - landmarks[j].x) ** 2 +
                        (landmarks[i].y - landmarks[j].y) ** 2) ** 0.5
            eye = dist(33, 263)
            if eye > 1e-6:
                mouth_eye = dist(61, 291) / eye
        return {
            "available": True,
            "kind": "expression",
            "backend": "mediapipe:face_landmarker",
            "features": {
                "smile": round(smile, 4),
                "frown": round(frown, 4),
                "jaw_open": round(jaw, 4),
                "brow_inner_up": round(brow, 4),
                "eye_blink": round(blink, 4),
                "mouth_eye_ratio": round(mouth_eye, 4),
            },
            "smile_hint": round(smile_hint, 3),
            "expression_hint": "smile" if smile_hint >= 0.55 else "neutral",
            "confidence": round(_clamp(0.42 + 0.2 * smile, 0.3, 0.65), 3),
            "quality": 0.75,
            "baseline_used": bool(baseline),
            "baseline_delta": {"smile": round(smile - float((baseline or {}).get("smile", smile)), 4)},
            "notes": ["blendshape geometry; not emotion ground truth"],
        }
    except Exception as exc:
        global _MP_ERROR
        _MP_ERROR = str(exc)[:200]
        return None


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
    mp_result = _mediapipe_analyze(path, baseline)
    if mp_result is not None:
        return mp_result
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
