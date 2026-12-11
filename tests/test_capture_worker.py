import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sensory import capture_worker


class CaptureWorkerTest(unittest.TestCase):
    def test_publish_atomic_copy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source.jpg"
            source.write_bytes(b"image")
            destination = root / "latest.jpg"
            capture_worker._publish(str(source), destination)
            self.assertEqual(destination.read_bytes(), b"image")
            self.assertFalse((root / "latest.jpg.tmp").exists())

    def test_capture_once_publishes_and_removes_raw(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            image = root / "raw.jpg"
            wav = root / "raw.wav"
            image.write_bytes(b"image")
            wav.write_bytes(b"wav")
            out = root / "capture"
            with mock.patch.object(capture_worker.vision_module, "capture_camera", return_value=str(image)), \
                    mock.patch.object(capture_worker.audio_module, "record_microphone", return_value=str(wav)):
                result = capture_worker.capture_once(
                    out, camera=0, audio=True, seconds=1.0,
                )
            self.assertTrue((out / "latest.jpg").exists())
            self.assertTrue((out / "latest.wav").exists())
            self.assertFalse(image.exists())
            self.assertFalse(wav.exists())
            self.assertEqual(result["image"], str(out / "latest.jpg"))

    def test_camera_disabled_still_captures_audio(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav = root / "raw.wav"
            wav.write_bytes(b"wav")
            out = root / "capture"
            with mock.patch.object(capture_worker.audio_module, "record_microphone", return_value=str(wav)):
                result = capture_worker.capture_once(
                    out, camera=-1, audio=True, seconds=1.0,
                )
            self.assertIsNone(result["image"])
            self.assertTrue((out / "latest.wav").exists())


if __name__ == "__main__":
    unittest.main()
