"""Optional local ASR via faster-whisper.

No model is bundled.  The first call downloads the requested Whisper model into
the HuggingFace cache.  If faster-whisper is unavailable, callers must fall back
to an external --asr-command.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

_MODEL = None
_MODEL_NAME = ""


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def _model(model_size: str):
    global _MODEL, _MODEL_NAME
    from faster_whisper import WhisperModel  # type: ignore
    name = model_size or os.environ.get("SENSORY_WHISPER_MODEL", "tiny")
    if _MODEL is None or _MODEL_NAME != name:
        _MODEL = WhisperModel(name, device="cpu", compute_type="int8")
        _MODEL_NAME = name
    return _MODEL


def transcribe(path: str | Path, model_size: str = "tiny",
               language: str = "zh") -> Dict[str, Any]:
    if not available():
        raise RuntimeError("faster-whisper is not installed")
    model = _model(model_size)
    segments, info = model.transcribe(
        str(path), language=language or None, vad_filter=True,
    )
    rows = []
    for segment in segments:
        rows.append({
            "start": round(float(segment.start), 2),
            "end": round(float(segment.end), 2),
            "text": str(segment.text).strip(),
            "avg_logprob": round(float(getattr(segment, "avg_logprob", 0.0)), 3),
        })
    text = " ".join(row["text"] for row in rows if row["text"]).strip()
    avg = (sum(row["avg_logprob"] for row in rows) / len(rows)) if rows else -2.0
    confidence = max(0.2, min(0.9, 2.718 ** avg))
    return {
        "available": True,
        "kind": "asr",
        "backend": f"faster-whisper:{_MODEL_NAME}",
        "language": str(getattr(info, "language", language or "")),
        "duration_s": round(float(getattr(info, "duration", 0.0)), 2),
        "text": text,
        "confidence": round(confidence, 3),
        "segments": rows[:32],
    }


def summary(row: Dict[str, Any]) -> str:
    if not row.get("available"):
        return "转写：不可用"
    return f"说：{row.get('text', '')[:300]}"
