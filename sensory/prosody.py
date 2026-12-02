"""Low-level prosody / tone evidence.

No emotion classifier is bundled.  This module reports measurable voice
features and weak hints with explicit confidence.  It must not be described as
"reading" the user's emotion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .audio import TARGET_RATE, read_wav, vad_segments


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _frames(samples: np.ndarray, rate: int, size_ms: int = 40, hop_ms: int = 20):
    size = max(1, int(rate * size_ms / 1000))
    hop = max(1, int(rate * hop_ms / 1000))
    for start in range(0, max(1, len(samples) - size + 1), hop):
        yield samples[start:start + size]


def _pitch(frame: np.ndarray, rate: int) -> float:
    if len(frame) < 64:
        return 0.0
    centered = frame - float(np.mean(frame))
    energy = float(np.sqrt(np.mean(centered * centered)))
    if energy < 0.005:
        return 0.0
    corr = np.correlate(centered, centered, mode="full")[len(centered) - 1:]
    low = max(1, int(rate / 400))
    high = min(len(corr) - 1, int(rate / 60))
    if high <= low:
        return 0.0
    lag = int(np.argmax(corr[low:high]) + low)
    if corr[lag] < 0.25 * corr[0]:
        return 0.0
    return rate / lag


def analyze_wav(path: str | Path, baseline: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    samples, rate = read_wav(path)
    if len(samples) < rate * 0.2:
        raise ValueError("audio too short for prosody")
    energies: List[float] = []
    pitches: List[float] = []
    centroids: List[float] = []
    zcr: List[float] = []
    for frame in _frames(samples, rate):
        if len(frame) < 64:
            continue
        centered = frame - float(np.mean(frame))
        energies.append(float(np.sqrt(np.mean(centered * centered))))
        zcr.append(float(np.mean(np.abs(np.diff(np.signbit(frame).astype(np.int8))))))
        pitch = _pitch(frame, rate)
        if pitch:
            pitches.append(pitch)
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
        freqs = np.fft.rfftfreq(len(frame), 1.0 / rate)
        total = float(np.sum(spectrum))
        if total > 1e-9:
            centroids.append(float(np.sum(freqs * spectrum) / total))
    if not energies:
        raise ValueError("no frames")
    segments = vad_segments(samples, rate)
    duration = len(samples) / float(rate)
    speech_seconds = sum(end - start for start, end in segments)
    speech_ratio = _clamp(speech_seconds / duration if duration else 0.0)
    energy = np.asarray(energies)
    e_cv = float(np.std(energy) / max(1e-9, np.mean(energy)))
    pitch_mean = float(np.mean(pitches)) if pitches else 0.0
    pitch_cv = float(np.std(pitches) / max(1e-9, np.mean(pitches))) if pitches else 0.0
    centroid = float(np.mean(centroids)) if centroids else 0.0
    rate_proxy = len(segments) / max(0.1, speech_seconds or duration)
    # These are weak, uncalibrated hints; valence is deliberately not claimed.
    if baseline:
        base_pitch = max(0.02, float(baseline.get("pitch_cv", 0.15)))
        base_energy = max(0.1, float(baseline.get("energy_cv", 0.6)))
        base_rate = float(baseline.get("rate_proxy", 2.0))
        z_pitch = (pitch_cv - base_pitch) / max(0.05, base_pitch * 0.6)
        z_energy = (e_cv - base_energy) / max(0.1, base_energy * 0.6)
        z_rate = (rate_proxy - base_rate) / 2.0
        tension = _clamp(0.5 + 0.22 * z_pitch + 0.18 * z_energy)
        arousal = _clamp(0.5 + 0.15 * z_energy + 0.2 * z_pitch + 0.1 * z_rate)
        confidence = _clamp(0.32 + 0.3 * speech_ratio + 0.1 * min(1.0, len(pitches) / 50), 0.2, 0.62)
    else:
        z_pitch = z_energy = z_rate = 0.0
        tension = _clamp(0.5 + 0.25 * ((pitch_cv - 0.15) / 0.35)
                         + 0.15 * ((e_cv - 0.6) / 0.6))
        arousal = _clamp(0.45 + 0.2 * ((e_cv - 0.6) / 0.6)
                         + 0.2 * ((pitch_cv - 0.15) / 0.35)
                         + 0.1 * ((rate_proxy - 2.0) / 4.0))
        confidence = _clamp(0.25 + 0.3 * speech_ratio + 0.1 * min(1.0, len(pitches) / 50), 0.15, 0.55)
    return {
        "available": True,
        "kind": "prosody",
        "backend": "numpy-autocorrelation",
        "duration_s": round(duration, 3),
        "speech_ratio": round(speech_ratio, 3),
        "segments": len(segments),
        "features": {
            "energy_mean": round(float(np.mean(energy)), 4),
            "energy_cv": round(e_cv, 4),
            "pitch_mean_hz": round(pitch_mean, 1),
            "pitch_cv": round(pitch_cv, 4),
            "spectral_centroid_hz": round(centroid, 1),
            "zcr_mean": round(float(np.mean(zcr)), 4),
            "rate_proxy": round(rate_proxy, 3),
        },
        "tension_hint": round(tension, 3),
        "arousal_hint": round(arousal, 3),
        "valence_hint": 0.0,
        "confidence": round(confidence, 3),
        "quality": round(confidence, 3),
        "baseline_used": bool(baseline),
        "baseline_delta": {
            "pitch_cv_z": round(z_pitch, 3),
            "energy_cv_z": round(z_energy, 3),
            "rate_z": round(z_rate, 3),
        },
        "notes": [
            "hints are not emotion ground truth",
            "valence is not estimated by this backend",
        ],
    }


def summary(row: Dict[str, Any]) -> str:
    if not row.get("available"):
        return "语气：不可用"
    features = row.get("features") or {}
    tension = float(row.get("tension_hint", 0.0))
    label = "偏紧" if tension >= 0.6 else ("平稳" if tension >= 0.4 else "偏低")
    return (f"语气：{label}；音高 {features.get('pitch_mean_hz', 0)} Hz；"
            f"能量波动 {features.get('energy_cv', 0)}；语速代理 {features.get('rate_proxy', 0)}")
