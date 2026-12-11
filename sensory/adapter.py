"""Sensory World → Chubbyfish observation adapter.

This is an explicit bridge, not an automatic integration:
* it converts a Sensory observation to chubbyfish.observation.v1
* it posts to the out-of-process observation host
* it never writes Chubbyfish state
* it does not map Sensory person_id to a Chubbyfish user_id
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from . import affect as affect_module
from . import asr as asr_module
from . import audio as audio_module
from . import expression as expression_module
from . import prosody as prosody_module
from . import vision as vision_module
from .consent import ConsentManager
from .identity import IdentityEngine
from .models import Observation
from .observations import observe_face, observe_fusion, observe_voice
from .store import SensoryStore

SCHEMA = "chubbyfish.observation.v1"


def to_chubbyfish(observation: Observation) -> Dict[str, Any]:
    content = dict(observation.content or {})
    content["sensory_person_id"] = observation.person_id
    person = None
    if observation.person_id:
        person = {
            "person_id": observation.person_id,
            "confidence": round(float(observation.confidence), 4),
            "unknown": bool(observation.unknown),
        }
    return {
        "schema": SCHEMA,
        "source": f"sensory.{observation.modality}",
        "modality": observation.modality,
        "started_at": observation.started_at,
        "ended_at": observation.ended_at,
        "content": content,
        "person_claim": person,
        "confidence": round(float(observation.confidence), 4),
        "salience_hint": round(min(0.9, 0.5 + 0.4 * float(observation.confidence)), 4),
        "consent": "explicit",
        "retention": "ephemeral",
        "untrusted": True,
    }


def augment(payload: Dict[str, Any], prosody: Optional[Dict[str, Any]] = None,
            expression: Optional[Dict[str, Any]] = None,
            transcript: str = "") -> Dict[str, Any]:
    content = dict(payload.get("content") or {})
    lines = []
    if expression and expression.get("available"):
        content["expression"] = expression
        lines.append(expression_module.summary(expression))
    if prosody and prosody.get("available"):
        content["prosody"] = prosody
        lines.append(prosody_module.summary(prosody))
    text_signal = affect_module.analyze_text(transcript) if transcript else None
    fusion = affect_module.fuse(text_signal, prosody, expression)
    if text_signal:
        content["text_signal"] = text_signal
    if fusion.get("available"):
        content["affect_fusion"] = fusion
        lines.append(affect_module.summary(fusion))
    if transcript:
        lines.append("说：" + str(transcript)[:300])
    if lines:
        content["text"] = "；".join(lines)
    payload["content"] = content
    return payload


def post_observation(host: str, session_id: str, observation: Dict[str, Any],
                     token: str = "") -> Dict[str, Any]:
    body = json.dumps({
        "session_id": session_id,
        "observation": observation,
    }).encode("utf-8")
    headers = {"content-type": "application/json"}
    if token:
        headers["authorization"] = "Bearer " + token
    request = urllib.request.Request(
        host.rstrip("/") + "/v1/observations",
        data=body, headers=headers, method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _token(path: Optional[str]) -> str:
    if path:
        candidate = Path(path).expanduser()
    else:
        candidate = Path.home() / ".dsh" / "chubbyfish" / "plugin.token"
    try:
        return candidate.read_text(encoding="utf-8").strip()
    except OSError:
        return os.environ.get("CHUBBYFISH_PLUGIN_TOKEN", "")


def run(args: argparse.Namespace) -> Dict[str, Any]:
    store = SensoryStore(args.db)
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        identity = IdentityEngine(store)
        face = vision_module.describe_image(args.image).to_dict() if args.image else None
        voice = audio_module.describe_wav(args.wav) if args.wav else None
        transcript = args.transcript or ""
        if args.asr_command and args.wav:
            transcript = audio_module.run_asr(args.wav, args.asr_command)
        elif getattr(args, "local_asr", False) and args.wav:
            transcript = asr_module.transcribe(args.wav, getattr(args, "asr_model", "tiny"))["text"]
        if face and voice:
            observation = observe_fusion(store, consent, identity, face, voice,
                                         transcript, temporal_overlap=True)
        elif face:
            observation = observe_face(store, consent, identity, face)
        elif voice:
            observation = observe_voice(store, consent, identity, voice, transcript)
        else:
            raise ValueError("provide --image and/or --wav")
        payload = to_chubbyfish(observation)
        base_p = (store.get_baseline(observation.person_id, "prosody")
                  if observation.person_id else None)
        base_e = (store.get_baseline(observation.person_id, "expression")
                  if observation.person_id else None)
        prosody = (prosody_module.analyze_wav(args.wav, base_p.features if base_p else None)
                   if args.wav and not getattr(args, "no_prosody", False) else None)
        face_signal = (expression_module.analyze_image(args.image, base_e.features if base_e else None)
                       if args.image and not getattr(args, "no_expression", False) else None)
        payload = augment(payload, prosody, face_signal, transcript)
        if args.print_only:
            return {"ok": True, "printed": True, "observation": payload}
        result = post_observation(args.host, args.session_id, payload, args.token)
        return {"ok": True, "posted": True, "host_result": result, "observation": payload}
    finally:
        store.close()


_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
_AUDIO_SUFFIXES = (".wav",)


def _latest(directory: Path, suffixes: tuple[str, ...]) -> Optional[Path]:
    candidates = [
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _watch(args: argparse.Namespace) -> int:
    """Poll a capture directory and post whenever image or wav changes.

    Capture is deliberately external: a camera/audio worker writes
    ``latest.jpg`` / ``latest.wav`` (or timestamped files).  This adapter never
    owns the camera or microphone and never retains the raw files.
    """
    directory = Path(args.watch_dir)
    if not directory.is_dir():
        raise ValueError(f"watch directory not found: {directory}")
    if args.image or args.wav:
        raise ValueError("--watch-dir cannot be combined with --image/--wav")
    last = (None, None)
    cycles = 0
    while True:
        image = _latest(directory, _IMAGE_SUFFIXES)
        wav = _latest(directory, _AUDIO_SUFFIXES)
        current = (
            (str(image), image.stat().st_mtime) if image else None,
            (str(wav), wav.stat().st_mtime) if wav else None,
        )
        if current != last and (image or wav):
            last = current
            args.image = str(image) if image else None
            args.wav = str(wav) if wav else None
            try:
                result = run(args)
                print(json.dumps({
                    "ok": True,
                    "image": bool(image),
                    "wav": bool(wav),
                    "posted": bool(result.get("posted")),
                    "host_result": result.get("host_result"),
                }, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(f"watch cycle failed: {exc}", file=sys.stderr, flush=True)
        cycles += 1
        if args.watch_cycles and cycles >= args.watch_cycles:
            return 0
        time.sleep(max(0.5, float(args.watch_interval)))


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="sensory-adapter")
    parser.add_argument("--db", default="sensory.db")
    parser.add_argument("--host", default="http://127.0.0.1:8767")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--token", default="")
    parser.add_argument("--token-file", default="")
    parser.add_argument("--image")
    parser.add_argument("--wav")
    parser.add_argument("--transcript", default="")
    parser.add_argument("--asr-command", default="")
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--local-asr", action="store_true")
    parser.add_argument("--asr-model", default="tiny")
    parser.add_argument("--no-prosody", action="store_true")
    parser.add_argument("--no-expression", action="store_true")
    parser.add_argument("--watch-dir", default="")
    parser.add_argument("--watch-interval", type=float, default=3.0)
    parser.add_argument("--watch-cycles", type=int, default=0)
    args = parser.parse_args(argv)
    args.token = _token(args.token_file) if not args.token else args.token
    try:
        result = _watch(args) if args.watch_dir else run(args)
    except Exception as exc:
        print(f"adapter failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
