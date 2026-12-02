"""Consent gates for sensory capture.

Default is off.  ``ambient`` is never accepted unless explicitly configured;
``explicit`` and ``ptt`` are one-shot gates.
"""

from __future__ import annotations

from typing import Dict

from .models import Consent, now_iso
from .store import SensoryStore

MODES = ("off", "ptt", "explicit", "ambient")
SCOPES = ("audio", "vision", "identity")


class ConsentError(RuntimeError):
    pass


class ConsentManager:
    def __init__(self, store: SensoryStore):
        self.store = store

    def set(self, scope: str, mode: str) -> Consent:
        if scope not in SCOPES:
            raise ConsentError(f"unknown consent scope: {scope}")
        if mode not in MODES:
            raise ConsentError(f"unknown consent mode: {mode}")
        consent = Consent(scope=scope, mode=mode, updated_at=now_iso())
        self.store.set_consent(consent)
        return consent

    def get(self, scope: str) -> Consent:
        return self.store.get_consent(scope)

    def allowed(self, scope: str, *, ambient: bool = False) -> bool:
        mode = self.get(scope).mode
        if mode == "off":
            return False
        if ambient:
            return mode == "ambient"
        return mode in ("ptt", "explicit", "ambient")

    def require(self, scope: str, *, ambient: bool = False) -> None:
        if not self.allowed(scope, ambient=ambient):
            raise ConsentError(f"{scope} consent is not enabled")
