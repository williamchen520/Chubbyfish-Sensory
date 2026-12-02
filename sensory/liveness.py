"""Weak blink-challenge liveness evidence.

This is not a secure anti-spoof system.  It checks for an eye-blink transient
across a short frame sequence using MediaPipe eyeBlink blendshapes.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List


def assess_blinks(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    values = []
    for row in rows:
        if not row.get("available"):
            continue
        blink = (row.get("features") or {}).get("eye_blink")
        if blink is not None:
            values.append(float(blink))
    if len(values) < 3:
        return {"available": False, "passed": False,
                "reason": "insufficient blink samples", "samples": values}
    baseline = statistics.median(values[:2])
    peak = max(values)
    peak_index = values.index(peak)
    recovered = any(value <= baseline + 0.15 for value in values[peak_index + 1:])
    passed = peak >= 0.5 and peak - baseline >= 0.3 and recovered
    confidence = 0.0
    if passed:
        confidence = min(0.7, 0.35 + (peak - baseline) * 0.4)
    elif peak >= 0.5:
        confidence = 0.25
    return {
        "available": True,
        "passed": passed,
        "baseline": round(baseline, 3),
        "peak": round(peak, 3),
        "recovered": recovered,
        "confidence": round(confidence, 3),
        "samples": [round(v, 3) for v in values],
        "notes": ["blink challenge only; not a secure anti-spoof classifier"],
    }


def summary(row: Dict[str, Any]) -> str:
    if not row.get("available"):
        return "活体：不可用"
    return "活体：通过" if row.get("passed") else "活体：未通过"
