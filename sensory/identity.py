"""Identity graph: face/voice evidence, no automatic merging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .models import IdentityClaim
from .store import SensoryStore
from .vectors import cosine


@dataclass
class IdentityPolicy:
    face_threshold: float = 0.82
    voice_threshold: float = 0.78
    fallback_threshold: float = 0.55
    margin: float = 0.025
    fusion_threshold: float = 0.70


class IdentityEngine:
    def __init__(self, store: SensoryStore, policy: Optional[IdentityPolicy] = None):
        self.store = store
        self.policy = policy or IdentityPolicy()

    def _threshold(self, modality: str, backend: str) -> float:
        if "fallback" in backend:
            return self.policy.fallback_threshold
        return self.policy.face_threshold if modality == "face" else self.policy.voice_threshold

    def identify(self, modality: str, vector: List[float],
                 backend: str = "unknown") -> IdentityClaim:
        samples = self.store.samples(modality)
        if not samples:
            return IdentityClaim(None, 0.0, [], True, "no enrolled samples")
        best: Dict[str, float] = {}
        best_sample: Dict[str, Any] = {}
        for sample in samples:
            score = cosine(vector, sample.vector)
            if score > best.get(sample.person_id, -1.0):
                best[sample.person_id] = score
                best_sample[sample.person_id] = {
                    "sample_id": sample.sample_id,
                    "backend": sample.backend,
                    "quality": sample.quality,
                    "similarity": round(score, 4),
                }
        ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)
        person_id, score = ranked[0]
        threshold = self._threshold(modality, backend)
        if score < threshold:
            return IdentityClaim(
                None, max(0.0, score), [{"modality": modality, "similarity": round(score, 4),
                                          "threshold": threshold, **best_sample[person_id]}],
                True, "below threshold",
            )
        if len(ranked) > 1:
            second_id, second = ranked[1]
            if person_id != second_id and second >= score - self.policy.margin:
                return IdentityClaim(
                    None, score,
                    [{"modality": modality, "reason": "ambiguous",
                      "first": person_id, "second": second_id,
                      "first_score": round(score, 4), "second_score": round(second, 4)}],
                    True, "ambiguous between enrolled people",
                )
        return IdentityClaim(
            person_id, min(0.99, score),
            [{"modality": modality, "similarity": round(score, 4),
              "threshold": threshold, **best_sample[person_id]}],
            False, "matched",
        )

    def fuse(self, face: Optional[IdentityClaim] = None,
             voice: Optional[IdentityClaim] = None,
             temporal_overlap: bool = True) -> IdentityClaim:
        face = face or IdentityClaim(None, 0.0, [], True, "missing")
        voice = voice or IdentityClaim(None, 0.0, [], True, "missing")
        evidence = list(face.evidence) + list(voice.evidence)
        if not face.unknown and not voice.unknown and face.person_id == voice.person_id:
            confidence = 0.6 * face.confidence + 0.4 * voice.confidence
            if temporal_overlap:
                confidence = min(0.99, confidence + 0.03)
            return IdentityClaim(face.person_id, confidence,
                                 evidence + [{"fusion": "face+voice", "overlap": temporal_overlap}],
                                 False, "face and voice agree")
        if not face.unknown and not voice.unknown and face.person_id != voice.person_id:
            return IdentityClaim(None, 0.0,
                                 evidence + [{"fusion": "conflict",
                                             "face": face.person_id, "voice": voice.person_id}],
                                 True, "face/voice conflict")
        known = face if not face.unknown else (voice if not voice.unknown else None)
        if known is None:
            return IdentityClaim(None, 0.0, evidence, True, "no modality matched")
        confidence = known.confidence * (0.72 if temporal_overlap else 0.65)
        if confidence < self.policy.fusion_threshold:
            return IdentityClaim(None, confidence, evidence, True, "single evidence too weak")
        return IdentityClaim(known.person_id, confidence,
                             evidence + [{"fusion": "single-evidence"}],
                             False, "single modality matched")

    def enroll_sample(self, person_id: str, modality: str, vector: List[float],
                      backend: str, quality: float) -> None:
        from .models import EmbeddingSample, new_id
        self.store.add_sample(EmbeddingSample(
            sample_id=new_id("s"), person_id=person_id, modality=modality,
            vector=vector, backend=backend, quality=quality,
        ))
