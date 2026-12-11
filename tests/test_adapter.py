import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sensory.adapter import _latest, post_observation, to_chubbyfish
from sensory.models import Observation


class _Host(BaseHTTPRequestHandler):
    received = []

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        type(self).received.append({
            "path": self.path,
            "auth": self.headers.get("authorization", ""),
            "body": json.loads(self.rfile.read(length).decode()),
        })
        body = b'{"ok": true, "queued": 1}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class AdapterTest(unittest.TestCase):
    def test_conversion_has_no_core_state(self):
        row = Observation(
            observation_id="obs_1", modality="fusion",
            started_at="2026-12-02T11:00:00+08:00",
            ended_at="2026-12-02T11:00:01+08:00",
            person_id="p_1", confidence=0.9, unknown=False,
            content={"transcript": "你好", "face_backend": "insightface"},
            evidence=[{"modality": "face"}],
        )
        payload = to_chubbyfish(row)
        self.assertEqual(payload["schema"], "chubbyfish.observation.v1")
        self.assertEqual(payload["source"], "sensory.fusion")
        self.assertEqual(payload["person_claim"]["person_id"], "p_1")
        self.assertEqual(payload["content"]["sensory_person_id"], "p_1")
        self.assertTrue(payload["untrusted"])

    def test_post_to_plugin_host(self):
        _Host.received = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Host)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = post_observation(
                f"http://127.0.0.1:{port}", "s",
                to_chubbyfish(Observation(
                    observation_id="obs_1", modality="voice",
                    started_at="2026-12-02T11:00:00+08:00",
                    ended_at="2026-12-02T11:00:01+08:00",
                    person_id=None, confidence=0.2, unknown=True,
                    content={"transcript": "你好"},
                )),
                token="secret",
            )
            self.assertTrue(result["ok"])
            self.assertEqual(_Host.received[0]["path"], "/v1/observations")
            self.assertEqual(_Host.received[0]["auth"], "Bearer secret")
            self.assertEqual(_Host.received[0]["body"]["session_id"], "s")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_latest_capture_file(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old = root / "old.jpg"
            new = root / "new.png"
            old.write_bytes(b"x")
            new.write_bytes(b"y")
            old.touch()
            new.touch()
            self.assertEqual(_latest(root, (".jpg", ".png")), new)
            self.assertIsNone(_latest(root, (".wav",)))



if __name__ == "__main__":
    unittest.main()
