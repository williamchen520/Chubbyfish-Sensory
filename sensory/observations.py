"""Build and persist observations from descriptors/claims."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .consent import ConsentManager
from .identity import IdentityEngine
from .models import IdentityClaim, Observation, new_id, now_iso
from .store import SensoryStore


def _times(started_at: Optional[str], ended_at: Optional[str]):
    return started_at or now_iso(), ended_at or now_iso()


def face_observation(store: SensoryStore, consent: ConsentManager,
                     descriptor: Dict[str, Any], claim: IdentityClaim,
                     captured_at: Optional[str] = None) -> Observation:
    consent.require("vision")
    started, ended = _times(captured_at, captured_at)
    observation = Observation(
        observation_id=new_id("obs"), modality="face",
        started_at=started, ended_at=ended,
        person_id=claim.person_id, confidence=claim.confidence,
        unknown=claim.unknown,
        content={
            "backend": descriptor.get("backend"),
            "quality": descriptor.get("quality"),
            "width": descriptor.get("width"),
            "height": descriptor.get("height"),
        },
        evidence=claim.evidence, consent="explicit",
    )
    store.save_observation(observation)
    return observation


def voice_observation(store: SensoryStore, consent: ConsentManager,
                      descriptor: Dict[str, Any], claim: IdentityClaim,
                      transcript: str = "", started_at: Optional[str] = None,
                      ended_at: Optional[str] = None) -> Observation:
    consent.require("audio")
    started, ended = _times(started_at, ended_at)
    observation = Observation(
        observation_id=new_id("obs"), modality="voice",
        started_at=started, ended_at=ended,
        person_id=claim.person_id, confidence=claim.confidence,
        unknown=claim.unknown,
        content={
            "backend": descriptor.get("backend"),
            "quality": descriptor.get("quality"),
            "duration_s": descriptor.get("duration_s"),
            "speech_ratio": descriptor.get("speech_ratio"),
            "segments": descriptor.get("segments"),
            "transcript": str(transcript or "")[:2000],
        },
        evidence=claim.evidence, consent="explicit",
    )
    store.save_observation(observation)
    return observation


def fusion_observation(store: SensoryStore, consent: ConsentManager,
                       claim: IdentityClaim, face: Optional[Dict[str, Any]] = None,
                       voice: Optional[Dict[str, Any]] = None,
                       transcript: str = "", temporal_overlap: bool = True,
                       started_at: Optional[str] = None,
                       ended_at: Optional[str] = None) -> Observation:
    consent.require("vision")
    consent.require("audio")
    started, ended = _times(started_at, ended_at)
    observation = Observation(
        observation_id=new_id("obs"), modality="fusion",
        started_at=started, ended_at=ended,
        person_id=claim.person_id, confidence=claim.confidence,
        unknown=claim.unknown,
        content={
            "face_backend": (face or {}).get("backend"),
            "voice_backend": (voice or {}).get("backend"),
            "face_quality": (face or {}).get("quality"),
            "voice_quality": (voice or {}).get("quality"),
            "transcript": str(transcript or "")[:2000],
            "temporal_overlap": bool(temporal_overlap),
        },
        evidence=claim.evidence, consent="explicit",
    )
    store.save_observation(observation)
    return observation


def observe_face(store: SensoryStore, consent: ConsentManager, identity: IdentityEngine,
                 descriptor: Dict[str, Any]) -> Observation:
    claim = identity.identify("face", descriptor["vector"], descriptor.get("backend", "unknown"))
    return face_observation(store, consent, descriptor, claim)


def observe_voice(store: SensoryStore, consent: ConsentManager, identity: IdentityEngine,
                  descriptor: Dict[str, Any], transcript: str = "") -> Observation:
    claim = identity.identify("voice", descriptor["vector"], descriptor.get("backend", "unknown"))
    return voice_observation(store, consent, descriptor, claim, transcript)


def observe_fusion(store: SensoryStore, consent: ConsentManager, identity: IdentityEngine,
                   face: Optional[Dict[str, Any]], voice: Optional[Dict[str, Any]],
                   transcript: str = "", temporal_overlap: bool = True) -> Observation:
    face_claim = (identity.identify("face", face["vector"], face.get("backend", "unknown"))
                  if face else None)
    voice_claim = (identity.identify("voice", voice["vector"], voice.get("backend", "unknown"))
                   if voice else None)
    claim = identity.fuse(face_claim, voice_claim, temporal_overlap=temporal_overlap)
    return fusion_observation(store, consent, claim, face, voice, transcript, temporal_overlap)
