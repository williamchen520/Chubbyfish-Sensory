"""Evaluation harness for identity and weak affect signals.

Manifest example:
{
  "persons": {"Alice": {"face": ["alice1.jpg"], "voice": ["alice1.wav"]}},
  "identity_probes": [
    {"modality": "face", "path": "probe.jpg", "expected": "Alice"},
    {"modality": "face", "path": "stranger.jpg", "expected": "unknown"}
  ],
  "text_cases": [{"text": "我很开心", "label": "positive"}],
  "expression_cases": [{"path": "smile.jpg", "label": "smile"}]
}
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import affect, audio, expression, vision
from .identity import IdentityEngine
from .models import Person
from .store import SensoryStore


def identity_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    known = [row for row in rows if row["expected"] != "unknown"]
    unknown = [row for row in rows if row["expected"] == "unknown"]
    correct = sum(1 for row in rows if row["correct"])
    wrong = sum(1 for row in known if row["predicted"] not in ("unknown", row["expected"]))
    false_reject = sum(1 for row in known if row["predicted"] == "unknown")
    false_accept = sum(1 for row in unknown if row["predicted"] != "unknown")
    return {
        "total": len(rows),
        "accuracy": round(correct / len(rows), 4) if rows else 0.0,
        "known_total": len(known),
        "unknown_total": len(unknown),
        "correct": correct,
        "wrong_person": wrong,
        "false_reject": false_reject,
        "false_accept": false_accept,
        "frr": round(false_reject / len(known), 4) if known else 0.0,
        "far": round(false_accept / len(unknown), 4) if unknown else 0.0,
    }


def evaluate_identity(persons: Dict[str, Dict[str, List[str]]],
                      probes: List[Dict[str, Any]],
                      db_path: Optional[str | Path] = None) -> Dict[str, Any]:
    temp = tempfile.TemporaryDirectory() if db_path is None else None
    root = Path(temp.name) if temp else Path(db_path).parent
    db = Path(db_path) if db_path else root / "eval.db"
    store = SensoryStore(db)
    try:
        names = {}
        for name, media in persons.items():
            person = Person(person_id=f"eval_{len(names)}", display_name=name)
            store.add_person(person)
            names[name] = person.person_id
            engine = IdentityEngine(store)
            for path in media.get("face", []):
                descriptor = vision.describe_image(path).to_dict()
                engine.enroll_sample(person.person_id, "face", descriptor["vector"],
                                     descriptor["backend"], descriptor["quality"])
            for path in media.get("voice", []):
                descriptor = audio.describe_wav(path)
                engine.enroll_sample(person.person_id, "voice", descriptor["vector"],
                                     descriptor["backend"], descriptor["quality"])
        engine = IdentityEngine(store)
        rows = []
        for probe in probes:
            started = time.perf_counter()
            modality = str(probe.get("modality") or "face")
            descriptor = (vision.describe_image(probe["path"]).to_dict()
                          if modality == "face" else audio.describe_wav(probe["path"]))
            claim = engine.identify(modality, descriptor["vector"], descriptor.get("backend", "unknown"))
            predicted = "unknown"
            if not claim.unknown and claim.person_id:
                predicted = next((name for name, pid in names.items() if pid == claim.person_id), "unknown")
            expected = str(probe.get("expected") or "unknown")
            rows.append({
                "modality": modality,
                "expected": expected,
                "predicted": predicted,
                "confidence": round(claim.confidence, 4),
                "unknown": claim.unknown,
                "correct": predicted == expected,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            })
        return {"metrics": identity_metrics(rows), "probes": rows}
    finally:
        store.close()
        if temp:
            temp.cleanup()


def evaluate_text(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = []
    for case in cases:
        signal = affect.analyze_text(case.get("text", ""))
        valence = float(signal.get("valence_hint", 0.0))
        predicted = "positive" if valence >= 0.15 else ("negative" if valence <= -0.15 else "neutral")
        rows.append({"label": case.get("label"), "predicted": predicted,
                     "valence": valence, "correct": predicted == case.get("label")})
    return {"accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else 0.0,
            "rows": rows}


def evaluate_expression(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = []
    for case in cases:
        signal = expression.analyze_image(case["path"])
        predicted = (signal.get("expression_hint") if signal.get("available") else "unavailable")
        rows.append({"label": case.get("label"), "predicted": predicted,
                     "smile_hint": signal.get("smile_hint"),
                     "correct": predicted == case.get("label")})
    return {"accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else 0.0,
            "rows": rows}


def evaluate_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if manifest.get("persons") and manifest.get("identity_probes"):
        result["identity"] = evaluate_identity(
            manifest["persons"], manifest["identity_probes"], manifest.get("db_path"))
    if manifest.get("text_cases"):
        result["text"] = evaluate_text(manifest["text_cases"])
    if manifest.get("expression_cases"):
        result["expression"] = evaluate_expression(manifest["expression_cases"])
    return result


def main(argv: Optional[list] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="sensory-eval")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = evaluate_manifest(manifest)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
