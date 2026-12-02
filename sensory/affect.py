"""Weak-evidence text sentiment and multimodal late fusion.

This is not an emotion classifier.  The text backend is a small lexicon and the
fusion is a transparent weighted rule with conflict detection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

POSITIVE = ("开心", "高兴", "喜欢", "谢谢", "感谢", "爱", "期待", "舒服", "轻松",
            "成功", "不错", "棒", "可爱", "温暖", "放心", "满意", "好")
NEGATIVE = ("难过", "伤心", "生气", "讨厌", "烦", "累", "焦虑", "害怕", "担心",
            "失望", "痛", "不舒服", "糟糕", "失败", "孤独", "委屈", "疲惫", "难过")
NEGATIONS = ("不", "没", "别", "无", "未")
INTENSIFIERS = ("很", "太", "非常", "特别", "超级", "真的")


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def analyze_text(text: str) -> Dict[str, Any]:
    value = " ".join(str(text or "").split()).strip()
    if not value:
        return {"available": False, "kind": "text", "reason": "empty transcript"}
    score = 0.0
    hits: List[Dict[str, Any]] = []
    for word in POSITIVE + NEGATIVE:
        start = 0
        while True:
            index = value.find(word, start)
            if index < 0:
                break
            polarity = 1.0 if word in POSITIVE else -1.0
            prefix = value[max(0, index - 3):index]
            if any(neg in prefix for neg in NEGATIONS):
                polarity *= -1.0
            weight = 2.0 if any(x in prefix for x in INTENSIFIERS) else 1.0
            score += polarity * weight
            hits.append({"word": word, "polarity": polarity, "weight": weight})
            start = index + len(word)
    if not hits:
        return {
            "available": True, "kind": "text", "backend": "lexicon-v1",
            "valence_hint": 0.0, "arousal_hint": 0.0, "confidence": 0.15,
            "hits": [], "notes": ["no lexicon hits"],
        }
    valence = _clamp(score / max(2.0, len(hits) * 1.5))
    arousal = _clamp(0.15 + (0.1 * value.count("!") + 0.1 * value.count("！")))
    confidence = _clamp(0.25 + 0.06 * len(hits), 0.2, 0.5)
    return {
        "available": True,
        "kind": "text",
        "backend": "lexicon-v1",
        "valence_hint": round(valence, 3),
        "arousal_hint": round(arousal, 3),
        "confidence": round(confidence, 3),
        "hits": hits[:12],
        "notes": ["small Chinese lexicon; negation is prefix-based"],
    }


def fuse(text: Optional[Dict[str, Any]] = None,
         prosody: Optional[Dict[str, Any]] = None,
         expression: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    text = text if text and text.get("available") else None
    prosody = prosody if prosody and prosody.get("available") else None
    expression = expression if expression and expression.get("available") else None
    evidence: List[Dict[str, Any]] = []
    valence_parts = []
    arousal_parts = []
    tension_parts = []
    if text:
        valence_parts.append((float(text.get("valence_hint", 0.0)), 0.55))
        arousal_parts.append((float(text.get("arousal_hint", 0.0)), 0.2))
        evidence.append({"modality": "text", "confidence": text.get("confidence", 0.0)})
    if expression:
        smile = float(expression.get("smile_hint", 0.0))
        frown = float((expression.get("features") or {}).get("frown", 0.0))
        expression_valence = (smile - 0.5) * 1.4 - frown * 0.6
        valence_parts.append((_clamp(expression_valence), 0.25))
        jaw = float((expression.get("features") or {}).get("jaw_open", 0.0))
        arousal_parts.append((_clamp(jaw), 0.15))
        tension_parts.append((frown, 0.2))
        evidence.append({"modality": "expression", "confidence": expression.get("confidence", 0.0)})
    if prosody:
        arousal_parts.append((float(prosody.get("arousal_hint", 0.0)), 0.6))
        tension_parts.append((float(prosody.get("tension_hint", 0.0)), 0.6))
        evidence.append({"modality": "prosody", "confidence": prosody.get("confidence", 0.0)})
    if not evidence:
        return {
            "available": False, "kind": "affect_fusion",
            "valence_hint": 0.0, "arousal_hint": 0.0, "tension_hint": 0.0,
            "confidence": 0.0, "conflict": False, "evidence": [],
            "reason": "no available modality",
        }

    def weighted(parts):
        total = sum(weight for _, weight in parts)
        return (sum(value * weight for value, weight in parts) / total) if total else 0.0

    valence = _clamp(weighted(valence_parts), -1.0, 1.0)
    arousal = _clamp(weighted(arousal_parts), 0.0, 1.0)
    tension = _clamp(weighted(tension_parts), 0.0, 1.0)
    conflict = False
    reason = ""
    smile = float((expression or {}).get("smile_hint", 0.0))
    frown = float(((expression or {}).get("features") or {}).get("frown", 0.0))
    if text:
        text_valence = float(text.get("valence_hint", 0.0))
        if text_valence <= -0.2 and smile >= 0.65:
            conflict = True
            reason = "negative text with smile"
        elif text_valence >= 0.2 and frown >= 0.45:
            conflict = True
            reason = "positive text with frown"
    coverage = len(evidence) / 3.0
    mean_conf = sum(float(row.get("confidence", 0.0)) for row in evidence) / len(evidence)
    confidence = _clamp(mean_conf * (0.55 + 0.45 * coverage), 0.0, 0.6)
    return {
        "available": True,
        "kind": "affect_fusion",
        "valence_hint": round(valence, 3),
        "arousal_hint": round(arousal, 3),
        "tension_hint": round(tension, 3),
        "confidence": round(confidence, 3),
        "conflict": conflict,
        "conflict_reason": reason,
        "evidence": evidence,
        "notes": ["late fusion is weak evidence, not an emotion ground truth"],
    }


def summary(row: Dict[str, Any]) -> str:
    if not row.get("available"):
        return "综合：不可用"
    parts = []
    valence = float(row.get("valence_hint", 0.0))
    parts.append("文本/表情偏正" if valence > 0.2 else ("文本/表情偏负" if valence < -0.2 else "文本/表情中性"))
    if float(row.get("tension_hint", 0.0)) >= 0.6:
        parts.append("语气偏紧")
    if row.get("conflict"):
        parts.append("模态冲突：" + str(row.get("conflict_reason", "")))
    return "综合：" + "；".join(parts) + f"（置信度 {row.get('confidence', 0.0)}）"
