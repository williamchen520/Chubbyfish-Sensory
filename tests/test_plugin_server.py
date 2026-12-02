import json
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image
from skimage import data

from sensory.consent import ConsentManager
from sensory.plugin_server import PluginPaused, SensoryPlugin, make_server
from sensory.store import SensoryStore


class _Host(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        self.rfile.read(length)
        body = b'{"ok": true, "queued": 1}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PluginServerTest(unittest.TestCase):
    def test_health_and_media_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plugin = SensoryPlugin(str(root / "s.db"), str(root), "http://127.0.0.1:1")
            self.assertTrue(plugin.health()["ok"])
            with self.assertRaises(ValueError):
                plugin._path(str(root.parent / "outside.txt"))
            inside = root / "x.txt"
            inside.write_text("x", encoding="utf-8")
            self.assertEqual(plugin._path(str(inside)), str(inside.resolve()))

    def test_pause_blocks_observe(self):
        with tempfile.TemporaryDirectory() as td:
            plugin = SensoryPlugin(str(Path(td) / "s.db"), td, "http://127.0.0.1:1")
            plugin.pause()
            with self.assertRaises(PluginPaused):
                plugin.observe({"session_id": "s", "image": "missing.jpg"})
            plugin.resume()
            self.assertFalse(plugin.status()["paused"])

    def test_dashboard_and_consent_routes(self):
        with tempfile.TemporaryDirectory() as td:
            plugin = SensoryPlugin(str(Path(td) / "s.db"), td, "http://127.0.0.1:1")
            server = make_server("127.0.0.1", 0, plugin)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
                self.assertIn("Sensory World", page)
                status = json.loads(urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/status", timeout=5).read())
                self.assertFalse(status["paused"])
                body = json.dumps({"scope": "vision", "mode": "off"}).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/consent", data=body,
                    headers={"content-type": "application/json"}, method="POST")
                self.assertEqual(json.loads(urllib.request.urlopen(req, timeout=5).read())["mode"], "off")
            finally:
                server.shutdown()
                server.server_close()

    def test_http_auth(self):
        with tempfile.TemporaryDirectory() as td:
            plugin = SensoryPlugin(str(Path(td) / "s.db"), td, "http://127.0.0.1:1", token="secret")
            server = make_server("127.0.0.1", 0, plugin)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/health",
                                             headers={"authorization": "Bearer secret"})
                with urllib.request.urlopen(req, timeout=5) as response:
                    self.assertTrue(json.loads(response.read())["ok"])
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            finally:
                server.shutdown()
                server.server_close()

    def test_capture_requires_consent(self):
        with tempfile.TemporaryDirectory() as td:
            plugin = SensoryPlugin(str(Path(td) / "s.db"), td, "http://127.0.0.1:1")
            with self.assertRaises(Exception):
                plugin.capture({"session_id": "s", "mode": "face"})

    def test_capture_face_is_temporary(self):
        host = ThreadingHTTPServer(("127.0.0.1", 0), _Host)
        threading.Thread(target=host.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = str(root / "s.db")
            store = SensoryStore(db)
            consent = ConsentManager(store)
            for scope in ("identity", "vision", "audio"):
                consent.set(scope, "explicit")
            store.close()
            plugin = SensoryPlugin(db, str(root), f"http://127.0.0.1:{host.server_address[1]}")

            def fake_capture(index=0, out_dir=None):
                path = Path(out_dir) / "frame.jpg"
                Image.fromarray(data.astronaut()).save(path)
                return str(path)

            with mock.patch("sensory.plugin_server.vision.capture_camera", side_effect=fake_capture):
                result = plugin.capture({"session_id": "s", "mode": "face"})
            self.assertTrue(result["captured"]["image"])
            self.assertFalse((root / "frame.jpg").exists())
        host.shutdown()
        host.server_close()

    def test_observe_posts_to_host(self):
        host = ThreadingHTTPServer(("127.0.0.1", 0), _Host)
        threading.Thread(target=host.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = str(root / "s.db")
            store = SensoryStore(db)
            consent = ConsentManager(store)
            for scope in ("identity", "vision", "audio"):
                consent.set(scope, "explicit")
            store.close()
            image = root / "face.png"
            Image.fromarray(data.astronaut()).save(image)
            plugin = SensoryPlugin(db, str(root), f"http://127.0.0.1:{host.server_address[1]}")
            result = plugin.observe({"session_id": "s", "image": str(image)})
            self.assertTrue(result["posted"])
            self.assertEqual(result["host_result"]["queued"], 1)
        host.shutdown()
        host.server_close()


if __name__ == "__main__":
    unittest.main()
