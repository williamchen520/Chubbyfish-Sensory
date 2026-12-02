"""Local plugin HTTP service for Sensory World.

The plugin does not capture media itself.  It accepts local file paths confined
to --media-root, runs the existing Sensory analysis, and posts observations to
the Chubbyfish observation host.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

from . import adapter, asr, capabilities
from .consent import ConsentError
from .store import SensoryStore


class SensoryPlugin:
    def __init__(self, db: str, media_root: str, observation_host: str,
                 host_token: str = "", token: str = ""):
        self.db = str(db)
        self.media_root = Path(media_root).resolve()
        self.observation_host = observation_host
        self.host_token = host_token
        self.token = token

    def _path(self, value: Any) -> Optional[str]:
        if not value:
            return None
        path = Path(str(value)).expanduser().resolve()
        try:
            path.relative_to(self.media_root)
        except ValueError as exc:
            raise ValueError("media path outside media_root") from exc
        if not path.is_file():
            raise ValueError(f"media file not found: {path}")
        return str(path)

    def health(self) -> Dict[str, Any]:
        caps = capabilities.backend_status()
        caps["asr"] = {"available": asr.available()}
        caps["plugin"] = {"media_root": str(self.media_root),
                          "observation_host": self.observation_host}
        return {"ok": True, **caps}

    def observe(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session_id = str(payload.get("session_id") or "")
        if not session_id:
            raise ValueError("session_id is required")
        image = self._path(payload.get("image"))
        wav = self._path(payload.get("wav"))
        if not image and not wav:
            raise ValueError("provide image and/or wav")
        args = SimpleNamespace(
            db=self.db,
            host=self.observation_host,
            session_id=session_id,
            token=self.host_token,
            token_file="",
            image=image,
            wav=wav,
            transcript=str(payload.get("transcript") or ""),
            asr_command=str(payload.get("asr_command") or ""),
            local_asr=bool(payload.get("local_asr", False)),
            asr_model=str(payload.get("asr_model") or "tiny"),
            print_only=False,
            no_prosody=bool(payload.get("no_prosody", False)),
            no_expression=bool(payload.get("no_expression", False)),
        )
        return adapter.run(args)


class _Handler(BaseHTTPRequestHandler):
    plugin: SensoryPlugin

    def log_message(self, fmt: str, *args) -> None:
        return

    def _authorized(self) -> bool:
        if not self.plugin.token:
            return True
        return secrets.compare_digest(
            self.headers.get("authorization", ""), "Bearer " + self.plugin.token
        )

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        if length <= 0 or length > 65536:
            raise ValueError("invalid body size")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("body must be an object")
        return data

    def do_GET(self) -> None:
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        if self.path == "/health":
            self._send(200, self.plugin.health())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        if self.path != "/v1/observe":
            self._send(404, {"error": "not found"})
            return
        try:
            result = self.plugin.observe(self._body())
            self._send(200, result)
        except (ValueError, ConsentError, FileNotFoundError, RuntimeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._send(500, {"error": str(exc)[:300]})


def make_server(host: str, port: int, plugin: SensoryPlugin):
    handler = type("BoundHandler", (_Handler,), {"plugin": plugin})
    return ThreadingHTTPServer((host, port), handler)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--db", default="sensory.db")
    parser.add_argument("--media-root", default="media")
    parser.add_argument("--observation-host", default="http://127.0.0.1:8767")
    parser.add_argument("--host-token", default=os.environ.get("CHUBBYFISH_PLUGIN_TOKEN", ""))
    parser.add_argument("--token", default=os.environ.get("SENSORY_PLUGIN_TOKEN", ""))
    args = parser.parse_args(argv)
    plugin = SensoryPlugin(args.db, args.media_root, args.observation_host,
                           args.host_token, args.token)
    server = make_server(args.host, args.port, plugin)
    print(json.dumps({"ok": True, "host": args.host, "port": args.port,
                      **plugin.health()}, ensure_ascii=False))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
