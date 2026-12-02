import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image
from skimage import data

from sensory import liveness
from sensory.consent import ConsentManager
from sensory.plugin_server import SensoryPlugin
from sensory.store import SensoryStore


class LivenessTest(unittest.TestCase):
    def test_blink_sequence_passes(self):
        rows = [{"available": True, "features": {"eye_blink": v}}
                for v in (0.05, 0.08, 0.65, 0.1, 0.06)]
        result = liveness.assess_blinks(rows)
        self.assertTrue(result["passed"])

    def test_no_blink_does_not_pass(self):
        rows = [{"available": True, "features": {"eye_blink": 0.05}} for _ in range(5)]
        self.assertFalse(liveness.assess_blinks(rows)["passed"])

    def test_plugin_liveness_cleans_frames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = str(root / "s.db")
            store = SensoryStore(db)
            manager = ConsentManager(store)
            for scope in ("identity", "vision", "audio"):
                manager.set(scope, "explicit")
            store.close()
            plugin = SensoryPlugin(db, str(root), "http://127.0.0.1:1")

            def fake_sequence(count=6, interval_s=0.35, out_dir=None):
                paths = []
                for i in range(6):
                    path = Path(out_dir) / f"f{i}.jpg"
                    Image.fromarray(data.astronaut()).save(path)
                    paths.append(str(path))
                return paths

            values = (0.05, 0.08, 0.65, 0.1, 0.06, 0.05)
            rows = [{"available": True, "features": {"eye_blink": v}} for v in values]
            with mock.patch("sensory.plugin_server.vision.capture_camera_sequence",
                            side_effect=fake_sequence), \
                 mock.patch("sensory.plugin_server.expression.analyze_image",
                            side_effect=rows):
                result = plugin.liveness_check({})
            self.assertTrue(result["liveness"]["passed"])
            self.assertEqual(list(root.glob("f*.jpg")), [])


if __name__ == "__main__":
    unittest.main()
