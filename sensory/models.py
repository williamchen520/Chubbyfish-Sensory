"""Core data types for the standalone sensory world."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass
class Person:
    person_id: str
    display_name: str
    aliases: List[str] = field(default_factory=list)
    relationship: str = ""
    notes: str = ""
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_id": self.person_id,
            "display_name": self.display_name,
            "aliases": list(self.aliases),
            "relationship": self.relationship,
            "notes": self.notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class EmbeddingSample:
    sample_id: str
    person_id: str
    modality: str                 # face | voice
    vector: List[float]
    backend: str
    quality: float
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "person_id": self.person_id,
            "modality": self.modality,
            "vector": list(self.vector),
            "backend": self.backend,
            "quality": round(float(self.quality), 4),
            "created_at": self.created_at,
        }


@dataclass
class IdentityClaim:
    person_id: Optional[str]
    confidence: float
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    unknown: bool = True
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_id": self.person_id,
            "confidence": round(float(self.confidence), 4),
            "evidence": list(self.evidence),
            "unknown": bool(self.unknown),
            "reason": self.reason,
        }


@dataclass
class Observation:
    observation_id: str
    modality: str                 # face | voice | fusion
    started_at: str
    ended_at: str
    person_id: Optional[str]
    confidence: float
    unknown: bool
    content: Dict[str, Any] = field(default_factory=dict)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    consent: str = "explicit"
    untrusted: bool = True
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "modality": self.modality,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "person_id": self.person_id,
            "confidence": round(float(self.confidence), 4),
            "unknown": bool(self.unknown),
            "content": dict(self.content),
            "evidence": list(self.evidence),
            "consent": self.consent,
            "untrusted": True,
            "created_at": self.created_at,
        }


@dataclass
class Baseline:
    person_id: str
    modality: str                 # prosody | expression
    features: Dict[str, float]
    updated_at: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_id": self.person_id,
            "modality": self.modality,
            "features": dict(self.features),
            "updated_at": self.updated_at,
        }


@dataclass
class Consent:
    scope: str                    # audio | vision | identity
    mode: str = "off"             # off | ptt | explicit | ambient
    updated_at: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {"scope": self.scope, "mode": self.mode, "updated_at": self.updated_at}
