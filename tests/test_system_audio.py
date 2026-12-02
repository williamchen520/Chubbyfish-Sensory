import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sensory import system_audio


class SystemAudioTest(unittest.TestCase):
    def test_observation_is_untrusted_audio(self):
        row = system_audio.observation("视频里在说话", 3.5)
        self.assertEqual(row["source"], "system_audio")
        self.assertEqual(row["modality"], "audio")
        self.assertTrue(row["untrusted"])
        self.assertEqual(row["retention"], "ephemeral")
        self.assertEqual(row["content"]["seconds"], 3.5)
        self.assertEqual(row["content"]["text"], "视频里在说话")

    def test_emit_posts_to_host(self):
        captured = {}

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(request, timeout=0):
            captured["url"] = request.full_url
            captured["body"] = request.data
            return Response()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = system_audio.emit_observation(
                system_audio.observation("hello"), "pet:main",
                host="http://127.0.0.1:8767", token="t")
        self.assertTrue(result["ok"])
        self.assertEqual(captured["url"], "http://127.0.0.1:8767/v1/observations")
        self.assertIn(b"pet:main", captured["body"])

    def test_observation_is_third_party(self):
        row = system_audio.observation("视频台词")
        self.assertEqual(row["stimulus_class"], "third_party")
        self.assertEqual(row["speaker"], "third_party")
        self.assertFalse(row["requires_response"])
        self.assertEqual(row["urgency"], 0.2)

    def test_novelty_decreases_for_repeat(self):
        unique = "nova-" + str(__import__("time").time_ns())
        first = system_audio.observation(unique)
        second = system_audio.observation(unique)
        self.assertEqual(first["novelty"], 0.8)
        self.assertEqual(second["novelty"], 0.2)

    def test_self_output_flag_skips_capture(self):
        with tempfile.TemporaryDirectory() as td:
            flag = Path(td) / "speaking.flag"
            flag.write_text("1", encoding="utf-8")
            with self.assertRaises(system_audio.SelfOutputActive):
                system_audio.record_loopback(1.0, 16000, "", str(flag))


if __name__ == "__main__":
    unittest.main()
