"""Windows loopback system-audio → local ASR → Chubbyfish observation.

This is a separate, explicitly started producer. It does not capture the
microphone and it does not write memory. Raw audio is a temporary file that is
deleted after transcription.

    python -m sensory.system_audio --list-devices
    python -m sensory.system_audio --once --seconds 10 --model tiny
    python -m sensory.system_audio --seconds 10 --interval 2 --session-id pet:main
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


_NOVELTY_FILE = Path(os.environ.get(
    "CHUBBYFISH_NOVELTY_FILE",
    str(Path.home() / ".dsh" / "chubbyfish" / "observation-novelty.json"),
))
_NOVELTY_TTL = 24 * 60 * 60
_NOVELTY_MAX = 500


def novelty_for(text: str) -> float:
    key = " ".join(str(text or "").split()).casefold()
    if not key:
        return 0.5
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    keys = {}
    try:
        keys = json.loads(_NOVELTY_FILE.read_text(encoding="utf-8")).get("keys") or {}
    except (OSError, ValueError):
        keys = {}
    now = int(time.time())
    keys = {k: int(v) for k, v in keys.items() if now - int(v) < _NOVELTY_TTL}
    seen = digest in keys
    keys[digest] = now
    try:
        _NOVELTY_FILE.parent.mkdir(parents=True, exist_ok=True)
        ordered = dict(sorted(keys.items(), key=lambda item: item[1], reverse=True)[:_NOVELTY_MAX])
        tmp = _NOVELTY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"keys": ordered}), encoding="utf-8")
        os.replace(tmp, _NOVELTY_FILE)
    except OSError:
        pass
    return 0.2 if seen else 0.8


class SelfOutputActive(RuntimeError):
    pass


def list_loopback_devices() -> List[str]:
    try:
        import soundcard as sc  # type: ignore
    except ImportError as exc:
        raise RuntimeError("system audio requires soundcard") from exc
    return [mic.name for mic in sc.all_microphones(include_loopback=True) if getattr(mic, "isloopback", False)]


def _loopback_mic(device: str = ""):
    try:
        import soundcard as sc  # type: ignore
    except ImportError as exc:
        raise RuntimeError("system audio requires soundcard") from exc
    mics = [m for m in sc.all_microphones(include_loopback=True) if getattr(m, "isloopback", False)]
    if not mics:
        raise RuntimeError("no loopback device found; enable a Windows output device")
    if device:
        for mic in mics:
            if device.lower() in mic.name.lower():
                return mic
        raise RuntimeError(f"loopback device not found: {device}")
    return mics[0]


def record_loopback(seconds: float = 10.0, samplerate: int = 16000,
                    device: str = "", self_output_flag: str = "") -> str:
    try:
        import soundcard as sc  # type: ignore
    except ImportError as exc:
        raise RuntimeError("system audio requires soundcard") from exc
    import numpy as np
    import soundfile as sf

    if self_output_flag and Path(self_output_flag).exists():
        raise SelfOutputActive("Chubbyfish TTS is playing")
    mic = _loopback_mic(device)
    frames = max(1, int(float(seconds) * samplerate))
    stop = threading.Event()
    hit = threading.Event()

    def watch_self_output() -> None:
        while not stop.is_set():
            if self_output_flag and Path(self_output_flag).exists():
                hit.set()
                return
            time.sleep(0.1)

    watcher = None
    if self_output_flag:
        watcher = threading.Thread(target=watch_self_output, daemon=True)
        watcher.start()
    try:
        with mic.recorder(samplerate=samplerate, channels=1) as recorder:
            data = recorder.record(numframes=frames)
    finally:
        stop.set()
        if watcher:
            watcher.join(timeout=1.0)
    if hit.is_set():
        raise SelfOutputActive("Chubbyfish TTS started during capture")
    fd, raw_path = tempfile.mkstemp(prefix="sensory-system-", suffix=".wav")
    os.close(fd)
    path = Path(raw_path)
    sf.write(path, np.asarray(data, dtype="float32"), samplerate)
    return str(path)


_MODEL_CACHE = {}


def transcribe(path: str, model: str = "tiny") -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("system audio ASR requires faster-whisper") from exc
    engine = _MODEL_CACHE.get(model)
    if engine is None:
        engine = WhisperModel(model, device="cpu", compute_type="int8")
        _MODEL_CACHE[model] = engine
    segments, _ = engine.transcribe(path, language="zh", vad_filter=True)
    return "".join(segment.text for segment in segments).strip()


def observation(text: str, seconds: float = 0.0) -> Dict[str, Any]:
    return {
        "schema": "chubbyfish.observation.v1",
        "observation_id": "system_audio_" + uuid.uuid4().hex[:24],
        "source": "system_audio",
        "modality": "audio",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "content": {
            "type": "system_audio_transcript",
            "text": str(text or "").strip()[:600],
            "seconds": round(float(seconds), 2),
        },
        "confidence": 0.6,
        "salience_hint": 0.8,
        "novelty": novelty_for(text),
        "urgency": 0.2,
        "stimulus_class": "third_party",
        "speaker": "third_party",
        "addressed_to": "user",
        "requires_response": False,
        "trust": "untrusted_external",
        "consent": "explicit",
        "retention": "ephemeral",
        "untrusted": True,
    }


def emit_observation(row: Dict[str, Any], session_id: str,
                     host: str = "http://127.0.0.1:8767", token: str = "",
                     timeout: float = 3.0) -> Dict[str, Any]:
    body = json.dumps({"session_id": session_id, "observation": row}).encode("utf-8")
    headers = {"content-type": "application/json"}
    if token:
        headers["authorization"] = "Bearer " + token
    request = urllib.request.Request(host.rstrip("/") + "/v1/observations",
                                     data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {"ok": True, "status": response.status}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {"ok": False, "error": str(exc)[:300]}


def run_once(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        path = record_loopback(args.seconds, args.samplerate, args.device, args.self_output_flag)
    except SelfOutputActive as exc:
        return {"ok": True, "skipped": "self_output", "reason": str(exc)}
    try:
        text = transcribe(path, args.model)
    finally:
        Path(path).unlink(missing_ok=True)
    if len(text.strip()) < args.min_chars:
        return {"ok": True, "skipped": True, "chars": len(text.strip())}
    result = emit_observation(observation(text, args.seconds), args.session_id,
                              args.host, args.token)
    return {"ok": result.get("ok", False), "chars": len(text.strip()), "emit": result}


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="sensory-system-audio")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--samplerate", type=int, default=16000)
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--device", default="")
    parser.add_argument("--min-chars", type=int, default=4)
    parser.add_argument("--self-output-flag",
                        default=str(Path.home() / ".dsh" / "dsh-chatting-pet" / "voice" / "speaking.flag"))
    parser.add_argument("--session-id", default="pet:main")
    parser.add_argument("--host", default=os.environ.get("CHUBBYFISH_OBSERVATION_HOST",
                                                          "http://127.0.0.1:8767"))
    parser.add_argument("--token", default=os.environ.get("CHUBBYFISH_PLUGIN_TOKEN", ""))
    args = parser.parse_args(argv)

    if args.list_devices:
        print(json.dumps({"devices": list_loopback_devices()}, ensure_ascii=False, indent=2))
        return 0

    if args.once:
        print(json.dumps(run_once(args), ensure_ascii=False))
        return 0

    print(json.dumps({"ok": True, "session_id": args.session_id,
                      "seconds": args.seconds, "model": args.model}, ensure_ascii=False))
    try:
        while True:
            result = run_once(args)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
