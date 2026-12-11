"""Independent capture worker: camera + microphone -> latest.jpg / latest.wav.

The adapter and Chubbyfish never own the camera or microphone.  This worker is
the explicit capture boundary:

    camera/mic -> capture worker -> latest.jpg / latest.wav
               -> sensory.adapter --watch-dir
               -> 8767 Observation Host
               -> /v1/decide

It writes only the latest frame and latest short audio segment; it does not
keep history.  Consent for vision/audio must already be enabled.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from . import audio as audio_module
from . import vision as vision_module
from .consent import ConsentError, ConsentManager
from .store import SensoryStore


def _publish(source: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def capture_once(out_dir: Path, *, camera: int, audio: bool,
                 seconds: float, keep_raw: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"ok": True, "image": None, "wav": None}
    image_path = None
    wav_path = None
    try:
        if camera >= 0:
            image_path = vision_module.capture_camera(camera)
            _publish(image_path, out_dir / "latest.jpg")
            result["image"] = str(out_dir / "latest.jpg")
        if audio:
            wav_path = audio_module.record_microphone(seconds)
            _publish(wav_path, out_dir / "latest.wav")
            result["wav"] = str(out_dir / "latest.wav")
    finally:
        if not keep_raw:
            for path in (image_path, wav_path):
                if path:
                    try:
                        Path(path).unlink(missing_ok=True)
                    except OSError:
                        pass
    return result


def run(args: argparse.Namespace) -> int:
    store = SensoryStore(args.db)
    try:
        consent = ConsentManager(store)
        if args.camera >= 0:
            consent.require("vision")
        if args.audio:
            consent.require("audio")
        cycles = 0
        while True:
            try:
                result = capture_once(
                    Path(args.out_dir), camera=args.camera, audio=args.audio,
                    seconds=args.seconds,
                )
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(f"capture failed: {exc}", file=sys.stderr, flush=True)
                if args.once:
                    return 1
            cycles += 1
            if args.once or (args.max_cycles and cycles >= args.max_cycles):
                return 0
            time.sleep(max(0.5, float(args.interval)))
    finally:
        store.close()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="sensory-capture")
    parser.add_argument("--db", default="sensory.db")
    parser.add_argument("--out-dir", default="capture")
    parser.add_argument("--camera", type=int, default=0,
                        help="camera index; use -1 to disable")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--seconds", type=float, default=1.5)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--max-cycles", type=int, default=0)
    args = parser.parse_args(argv)
    args.audio = not args.no_audio
    try:
        return run(args)
    except ConsentError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
