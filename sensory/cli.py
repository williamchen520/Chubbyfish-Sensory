"""CLI for the standalone sensory world."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import asr as asr_module
from . import audio as audio_module
from . import capabilities as capabilities_module
from . import expression as expression_module
from . import prosody as prosody_module
from . import vision as vision_module
from .consent import ConsentError, ConsentManager
from .identity import IdentityEngine
from .models import Baseline, Person, new_id
from .observations import observe_face, observe_fusion, observe_voice
from .store import SensoryStore


def _json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _store(args) -> SensoryStore:
    return SensoryStore(Path(args.db))


def cmd_init(args) -> int:
    store = _store(args)
    store.close()
    _json({"ok": True, "db": str(args.db)})
    return 0


def cmd_consent(args) -> int:
    store = _store(args)
    try:
        manager = ConsentManager(store)
        consent = manager.set(args.scope, args.mode)
        _json(consent.to_dict())
        return 0
    finally:
        store.close()


def cmd_enroll(args) -> int:
    store = _store(args)
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        person = store.find_person(args.name)
        if person is None:
            person = Person(person_id=new_id("p"), display_name=args.name,
                            aliases=list(args.alias or []), relationship=args.relationship)
            store.add_person(person)
        engine = IdentityEngine(store)
        faces = 0
        voices = 0
        for path in args.face or []:
            descriptor = vision_module.describe_image(path)
            engine.enroll_sample(person.person_id, "face", descriptor.vector,
                                 descriptor.backend, descriptor.quality)
            faces += 1
        for path in args.voice or []:
            descriptor = audio_module.describe_wav(path)
            engine.enroll_sample(person.person_id, "voice", descriptor["vector"],
                                 descriptor["backend"], descriptor["quality"])
            voices += 1
        if not faces and not voices:
            raise ValueError("provide at least one --face or --voice sample")
        _json({"person": person.to_dict(), "face_samples": faces, "voice_samples": voices})
        return 0
    finally:
        store.close()


def cmd_look(args) -> int:
    store = _store(args)
    temp = ""
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        source = args.image
        if args.camera is not None:
            source = vision_module.capture_camera(args.camera)
            temp = source
        descriptor = vision_module.describe_image(source).to_dict()
        observation = observe_face(store, consent, IdentityEngine(store), descriptor)
        _json({"observation": observation.to_dict()})
        return 0
    finally:
        if temp:
            Path(temp).unlink(missing_ok=True)
        store.close()


def cmd_hear(args) -> int:
    store = _store(args)
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        descriptor = audio_module.describe_wav(args.wav)
        transcript = args.transcript or ""
        if args.asr_command:
            transcript = audio_module.run_asr(args.wav, args.asr_command)
        elif getattr(args, "local_asr", False):
            transcript = asr_module.transcribe(args.wav, getattr(args, "asr_model", "tiny"))["text"]
        observation = observe_voice(store, consent, IdentityEngine(store), descriptor, transcript)
        _json({"observation": observation.to_dict()})
        return 0
    finally:
        store.close()


def cmd_record(args) -> int:
    store = _store(args)
    try:
        consent = ConsentManager(store)
        consent.require("audio")
        path = audio_module.record_microphone(args.seconds)
        if args.out:
            Path(args.out).write_bytes(Path(path).read_bytes())
            Path(path).unlink(missing_ok=True)
            path = args.out
        _json({"ok": True, "wav": str(path), "seconds": args.seconds})
        return 0
    finally:
        store.close()


def cmd_fusion(args) -> int:
    store = _store(args)
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        face = vision_module.describe_image(args.image).to_dict() if args.image else None
        voice = audio_module.describe_wav(args.wav) if args.wav else None
        transcript = args.transcript or ""
        if args.asr_command and args.wav:
            transcript = audio_module.run_asr(args.wav, args.asr_command)
        observation = observe_fusion(store, consent, IdentityEngine(store),
                                     face, voice, transcript)
        _json({"observation": observation.to_dict()})
        return 0
    finally:
        store.close()


def cmd_listen(args) -> int:
    store = _store(args)
    temp = ""
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        temp = audio_module.record_microphone(args.seconds)
        descriptor = audio_module.describe_wav(temp)
        transcript = args.transcript or ""
        if args.asr_command:
            transcript = audio_module.run_asr(temp, args.asr_command)
        elif getattr(args, "local_asr", False):
            transcript = asr_module.transcribe(temp, getattr(args, "asr_model", "tiny"))["text"]
        observation = observe_voice(store, consent, IdentityEngine(store), descriptor, transcript)
        _json({"observation": observation.to_dict()})
        return 0
    finally:
        if temp:
            Path(temp).unlink(missing_ok=True)
        store.close()


def cmd_baseline(args) -> int:
    store = _store(args)
    try:
        consent = ConsentManager(store)
        consent.require("identity")
        person = store.find_person(args.name)
        if person is None:
            raise ValueError(f"person not found: {args.name}")
        if args.wav:
            rows = [prosody_module.analyze_wav(path) for path in args.wav]
            features = {
                key: round(float(sum(float(row["features"].get(key, 0.0)) for row in rows) / len(rows)), 4)
                for key in ("pitch_cv", "energy_cv", "rate_proxy")
            }
            store.set_baseline(Baseline(person.person_id, "prosody", features))
        if args.image:
            rows = [expression_module.analyze_image(path) for path in args.image]
            available = [row for row in rows if row.get("available")]
            if not available:
                raise ValueError("no face detected for expression baseline")
            mouth = sum(float(row["features"].get("mouth_eye_ratio", 0.0)) for row in available) / len(available)
            smile = sum(float(row["features"].get("smile", 0.0)) for row in available) / len(available)
            store.set_baseline(Baseline(person.person_id, "expression", {
                "mouth_eye_ratio": round(mouth, 4),
                "smile": round(smile, 4),
            }))
        _json({"ok": True, "person": person.to_dict(),
               "prosody": (store.get_baseline(person.person_id, "prosody").to_dict()
                           if store.get_baseline(person.person_id, "prosody") else None),
               "expression": (store.get_baseline(person.person_id, "expression").to_dict()
                              if store.get_baseline(person.person_id, "expression") else None)})
        return 0
    finally:
        store.close()


def cmd_prosody(args) -> int:
    _json(prosody_module.analyze_wav(args.wav))
    return 0


def cmd_expression(args) -> int:
    _json(expression_module.analyze_image(args.image))
    return 0


def cmd_doctor(args) -> int:
    _json(capabilities_module.backend_status())
    return 0


def cmd_persons(args) -> int:
    store = _store(args)
    try:
        _json({"persons": [person.to_dict() for person in store.list_persons()]})
        return 0
    finally:
        store.close()


def cmd_observations(args) -> int:
    store = _store(args)
    try:
        rows = store.observations(limit=args.limit, modality=args.modality)
        _json({"observations": [row.to_dict() for row in rows]})
        return 0
    finally:
        store.close()


def cmd_delete_person(args) -> int:
    store = _store(args)
    try:
        person = store.find_person(args.name)
        if person is None:
            raise ValueError(f"person not found: {args.name}")
        deleted = store.delete_person(person.person_id)
        store.delete_observations(person.person_id)
        _json({"ok": deleted, "person_id": person.person_id})
        return 0
    finally:
        store.close()


def cmd_export(args) -> int:
    store = _store(args)
    try:
        payload = {
            "persons": [p.to_dict() for p in store.list_persons()],
            "observations": [o.to_dict() for o in store.observations(limit=100000)],
            "consents": [c.to_dict() for c in store.consents()],
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        _json({"ok": True, "out": str(args.out)})
        return 0
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sensory")
    parser.add_argument("--db", default="sensory.db")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("consent")
    p.add_argument("--scope", choices=["audio", "vision", "identity"], required=True)
    p.add_argument("--mode", choices=["off", "ptt", "explicit", "ambient"], required=True)
    p.set_defaults(func=cmd_consent)

    p = sub.add_parser("enroll")
    p.add_argument("--name", required=True)
    p.add_argument("--relationship", default="")
    p.add_argument("--alias", action="append")
    p.add_argument("--face", action="append")
    p.add_argument("--voice", action="append")
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("look")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--camera", type=int, nargs="?", const=0)
    p.set_defaults(func=cmd_look)

    p = sub.add_parser("hear")
    p.add_argument("--wav", required=True)
    p.add_argument("--transcript", default="")
    p.add_argument("--asr-command", default="")
    p.add_argument("--local-asr", action="store_true")
    p.add_argument("--asr-model", default="tiny")
    p.set_defaults(func=cmd_hear)

    p = sub.add_parser("record")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("fusion")
    p.add_argument("--image")
    p.add_argument("--wav")
    p.add_argument("--transcript", default="")
    p.add_argument("--asr-command", default="")
    p.set_defaults(func=cmd_fusion)

    p = sub.add_parser("baseline")
    p.add_argument("--name", required=True)
    p.add_argument("--wav", action="append")
    p.add_argument("--image", action="append")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("prosody")
    p.add_argument("--wav", required=True)
    p.set_defaults(func=cmd_prosody)

    p = sub.add_parser("expression")
    p.add_argument("--image", required=True)
    p.set_defaults(func=cmd_expression)

    p = sub.add_parser("listen")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--transcript", default="")
    p.add_argument("--asr-command", default="")
    p.add_argument("--local-asr", action="store_true")
    p.add_argument("--asr-model", default="tiny")
    p.set_defaults(func=cmd_listen)

    p = sub.add_parser("doctor")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("persons")
    p.set_defaults(func=cmd_persons)

    p = sub.add_parser("observations")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--modality", choices=["face", "voice", "fusion"])
    p.set_defaults(func=cmd_observations)

    p = sub.add_parser("delete-person")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_delete_person)

    p = sub.add_parser("export")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConsentError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
