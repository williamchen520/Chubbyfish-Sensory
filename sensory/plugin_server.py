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
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
import urllib.parse
from typing import Any, Dict, Optional

from . import adapter, asr, audio, capabilities, expression, liveness, vision
from .consent import ConsentError, ConsentManager
from .store import SensoryStore


class PluginPaused(RuntimeError):
    pass


class SensoryPlugin:
    def __init__(self, db: str, media_root: str, observation_host: str,
                 host_token: str = "", token: str = ""):
        self.db = str(db)
        self.media_root = Path(media_root).resolve()
        self.observation_host = observation_host
        self.host_token = host_token
        self.token = token
        self.paused = threading.Event()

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

    def _store(self) -> SensoryStore:
        return SensoryStore(self.db)

    def health(self) -> Dict[str, Any]:
        caps = capabilities.backend_status()
        caps["asr"] = {"available": asr.available()}
        caps["plugin"] = {"media_root": str(self.media_root),
                          "observation_host": self.observation_host,
                          "paused": self.paused.is_set()}
        return {"ok": True, **caps}

    def consents(self) -> Dict[str, Any]:
        store = self._store()
        try:
            return {"consents": [row.to_dict() for row in ConsentManager(store).store.consents()]}
        finally:
            store.close()

    def set_consent(self, scope: str, mode: str) -> Dict[str, Any]:
        store = self._store()
        try:
            return ConsentManager(store).set(scope, mode).to_dict()
        finally:
            store.close()

    def status(self) -> Dict[str, Any]:
        store = self._store()
        try:
            rows = store.observations(limit=10)
            return {
                "paused": self.paused.is_set(),
                "capture_active": False,
                "media_root": str(self.media_root),
                "observation_host": self.observation_host,
                "consents": [row.to_dict() for row in ConsentManager(store).store.consents()],
                "recent_observations": [row.to_dict() for row in rows],
            }
        finally:
            store.close()

    def pause(self) -> Dict[str, Any]:
        self.paused.set()
        return {"ok": True, "paused": True}

    def resume(self) -> Dict[str, Any]:
        self.paused.clear()
        return {"ok": True, "paused": False}

    def observations(self, limit: int = 50) -> Dict[str, Any]:
        store = self._store()
        try:
            return {"observations": [row.to_dict() for row in store.observations(limit=limit)]}
        finally:
            store.close()

    def delete_observation(self, observation_id: str) -> Dict[str, Any]:
        store = self._store()
        try:
            return {"ok": store.delete_observation(observation_id)}
        finally:
            store.close()

    def capture(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.paused.is_set():
            raise PluginPaused("sensory plugin is paused")
        session_id = str(payload.get("session_id") or "")
        if not session_id:
            raise ValueError("session_id is required")
        mode = str(payload.get("mode") or "face")
        if mode not in ("face", "voice", "both"):
            raise ValueError("mode must be face, voice or both")
        seconds = max(1.0, min(10.0, float(payload.get("seconds", 3.0))))
        self.media_root.mkdir(parents=True, exist_ok=True)
        store = self._store()
        try:
            consent = ConsentManager(store)
            consent.require("identity")
            if mode in ("face", "both"):
                consent.require("vision")
            if mode in ("voice", "both"):
                consent.require("audio")
        finally:
            store.close()
        image_path = ""
        wav_path = ""
        try:
            if mode in ("face", "both"):
                image_path = vision.capture_camera(0, out_dir=str(self.media_root))
            if mode in ("voice", "both"):
                raw = audio.record_microphone(seconds)
                wav_path = str(self.media_root / f"capture-{int(time.time() * 1000)}.wav")
                shutil.move(raw, wav_path)
            result = self.observe({
                "session_id": session_id,
                "image": image_path or None,
                "wav": wav_path or None,
                "transcript": payload.get("transcript", ""),
                "local_asr": payload.get("local_asr", False),
                "asr_model": payload.get("asr_model", "tiny"),
            })
            result["captured"] = {"mode": mode, "image": bool(image_path),
                                  "wav": bool(wav_path), "seconds": seconds}
            return result
        finally:
            for path in (image_path, wav_path):
                if path:
                    Path(path).unlink(missing_ok=True)

    def liveness_check(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.paused.is_set():
            raise PluginPaused("sensory plugin is paused")
        store = self._store()
        try:
            consent = ConsentManager(store)
            consent.require("identity")
            consent.require("vision")
        finally:
            store.close()
        self.media_root.mkdir(parents=True, exist_ok=True)
        paths = []
        try:
            paths = vision.capture_camera_sequence(
                count=int(payload.get("frames", 6)),
                interval_s=float(payload.get("interval", 0.35)),
                out_dir=str(self.media_root),
            )
            rows = [expression.analyze_image(path) for path in paths]
            result = liveness.assess_blinks(rows)
            return {"ok": True, "liveness": result, "frames": len(rows),
                    "summary": liveness.summary(result)}
        finally:
            for path in paths:
                Path(path).unlink(missing_ok=True)

    def observe(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.paused.is_set():
            raise PluginPaused("sensory plugin is paused")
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


DASHBOARD = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>Sensory World</title>
<style>body{font-family:system-ui;margin:2rem;background:#0f172a;color:#e2e8f0}
.card{background:#1e293b;padding:1rem;border-radius:12px;margin:1rem 0}
button{padding:.5rem 1rem;margin-right:.5rem;border-radius:8px;border:0;cursor:pointer}
.bad{background:#dc2626;color:#fff}.good{background:#16a34a;color:#fff}
table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #334155;padding:.4rem;text-align:left}
#status{font-weight:700}</style></head><body>
<h1>Sensory World</h1><p id="status">loading...</p>
<div class="card"><button class="bad" onclick="act('/v1/pause')">暂停</button>
<button class="good" onclick="act('/v1/resume')">恢复</button></div>
<div class="card"><h3>显式采集</h3>
<button onclick="capture('face')">拍一帧</button>
<button onclick="capture('voice')">录 3 秒</button>
<button onclick="capture('both')">都来</button>
<button onclick="liveness()">眨眼活体</button></div>
<div class="card" id="consent"></div>
<div class="card"><h3>最近观察</h3><table><thead><tr><th>时间</th><th>模态</th><th>人</th><th>文本</th><th></th></tr></thead><tbody id="obs"></tbody></table></div>
<script>
let token=sessionStorage.getItem('sensory_token')||'';
function h(){return token?{'authorization':'Bearer '+token}:{}}
async function api(path,opt={}){let r=await fetch(path,{...opt,headers:{'content-type':'application/json',...h(),...(opt.headers||{})}});
if(r.status===401){token=prompt('token')||'';sessionStorage.setItem('sensory_token',token);return api(path,opt)}
return r.json()}
async function act(path){await api(path,{method:'POST',body:'{}'});refresh()}
async function liveness(){let r=await api('/v1/liveness',{method:'POST',body:JSON.stringify({})});alert(r.summary||'liveness done');refresh()}
async function capture(mode){try{let r=await api('/v1/capture',{method:'POST',body:JSON.stringify({session_id:'dashboard',mode:mode,seconds:3})});if(!r.ok)throw new Error(r.error||'capture failed');alert('captured: '+mode)}catch(e){alert(e.message)}refresh()}
async function refresh(){let s=await api('/v1/status');document.getElementById('status').textContent=(s.paused?'PAUSED':'ACTIVE')+' · capture='+s.capture_active;
document.getElementById('consent').textContent='consent: '+JSON.stringify((s.consents||[]).map(c=>c.scope+'='+c.mode));
let body=document.getElementById('obs');body.innerHTML='';(s.recent_observations||[]).forEach(o=>{let tr=document.createElement('tr');
tr.innerHTML='<td>'+o.created_at+'</td><td>'+o.modality+'</td><td>'+(o.person_id||'unknown')+'</td><td>'+((o.content||{}).text||'').slice(0,80)+'</td>';
let b=document.createElement('button');b.textContent='删除';b.onclick=async()=>{await api('/v1/observations?observation_id='+encodeURIComponent(o.observation_id),{method:'DELETE'});refresh()};
let td=document.createElement('td');td.appendChild(b);tr.appendChild(td);body.appendChild(tr)})}
refresh();setInterval(refresh,5000)
</script></body></html>"""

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

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send_html(DASHBOARD)
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        if self.path == "/health":
            self._send(200, self.plugin.health())
        elif self.path == "/v1/status":
            self._send(200, self.plugin.status())
        elif self.path == "/v1/consent":
            self._send(200, self.plugin.consents())
        elif self.path.startswith("/v1/observations"):
            self._send(200, self.plugin.observations())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        try:
            if self.path == "/v1/liveness":
                self._send(200, self.plugin.liveness_check(self._body()))
            elif self.path == "/v1/capture":
                self._send(200, self.plugin.capture(self._body()))
            elif self.path == "/v1/observe":
                self._send(200, self.plugin.observe(self._body()))
            elif self.path == "/v1/pause":
                self._send(200, self.plugin.pause())
            elif self.path == "/v1/resume":
                self._send(200, self.plugin.resume())
            elif self.path == "/v1/consent":
                body = self._body()
                self._send(200, self.plugin.set_consent(
                    str(body.get("scope") or ""), str(body.get("mode") or "")))
            else:
                self._send(404, {"error": "not found"})
        except PluginPaused as exc:
            self._send(423, {"error": str(exc)})
        except (ValueError, ConsentError, FileNotFoundError, RuntimeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._send(500, {"error": str(exc)[:300]})

    def do_DELETE(self) -> None:
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        if self.path.startswith("/v1/observations"):
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            observation_id = (query.get("observation_id") or [""])[0]
            self._send(200, self.plugin.delete_observation(observation_id))
        else:
            self._send(404, {"error": "not found"})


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
