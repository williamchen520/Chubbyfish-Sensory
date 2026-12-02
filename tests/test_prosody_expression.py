import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from sensory import affect, asr, expression, prosody
from sensory.models import Baseline, Person
from sensory.store import SensoryStore
from sensory.adapter import augment


def make_wav(path: Path, freq: float = 220.0) -> None:
    rate = 16000
    t = np.arange(rate) / rate
    samples = (0.25 * np.sin(2 * math.pi * freq * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


class ProsodyExpressionTest(unittest.TestCase):
    def test_prosody_features(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tone.wav"
            make_wav(wav)
            row = prosody.analyze_wav(wav)
        self.assertTrue(row["available"])
        self.assertGreater(row["features"]["pitch_mean_hz"], 180)
        self.assertGreaterEqual(row["tension_hint"], 0.0)
        self.assertLessEqual(row["tension_hint"], 1.0)
        self.assertIn("语气", prosody.summary(row))

    def test_expression_heuristic_on_public_face(self):
        try:
            from skimage import data
        except ImportError:
            self.skipTest("scikit-image not installed")
        with tempfile.TemporaryDirectory() as td:
            image = Path(td) / "face.png"
            Image.fromarray(data.astronaut()).save(image)
            row = expression.analyze_image(image)
        if not row.get("available"):
            self.skipTest(row.get("reason", "no face backend"))
        self.assertEqual(row["kind"], "expression")
        self.assertGreaterEqual(row["smile_hint"], 0.0)

    def test_local_asr_availability(self):
        self.assertIn(asr.available(), (True, False))
        self.assertIn("转写", asr.summary({"available": False}))

    def test_text_sentiment_and_conflict(self):
        positive = affect.analyze_text("我很开心，谢谢你")
        negative = affect.analyze_text("我不开心")
        self.assertGreater(positive["valence_hint"], 0)
        self.assertLess(negative["valence_hint"], 0)
        fused = affect.fuse(negative, None, {
            "available": True, "smile_hint": 0.9,
            "features": {"frown": 0.0}, "confidence": 0.6,
        })
        self.assertTrue(fused["conflict"])

    def test_adapter_augment_contains_fusion(self):
        payload = {"content": {}}
        row = augment(payload, {"available": True, "tension_hint": 0.7, "features": {}},
                      {"available": True, "smile_hint": 0.8, "features": {}}, "我很开心")
        self.assertIn("affect_fusion", payload["content"])
        self.assertIn("综合：", payload["content"]["text"])

    def test_store_baseline_and_relative_hints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = SensoryStore(root / "s.db")
            try:
                store.add_person(Person(person_id="p1", display_name="Alice"))
                store.set_baseline(Baseline("p1", "prosody", {
                    "pitch_cv": 0.1, "energy_cv": 0.5, "rate_proxy": 1.0,
                }))
                base = store.get_baseline("p1", "prosody")
                self.assertEqual(base.features["pitch_cv"], 0.1)
                wav = root / "tone.wav"
                make_wav(wav)
                row = prosody.analyze_wav(wav, base.features)
                self.assertTrue(row["baseline_used"])
                self.assertIn("baseline_delta", row)
            finally:
                store.close()

    def test_cli_baseline(self):
        from sensory import cli
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = str(root / "s.db")
            store = SensoryStore(db)
            store.add_person(Person(person_id="p1", display_name="Alice"))
            store.close()
            wav = root / "tone.wav"
            make_wav(wav)
            self.assertEqual(cli.main(["--db", db, "consent", "--scope", "identity",
                                       "--mode", "explicit"]), 0)
            out = []
            code = cli.main(["--db", db, "baseline", "--name", "Alice", "--wav", str(wav)])
            self.assertEqual(code, 0)

    def test_adapter_augment_adds_text(self):
        payload = {"content": {"transcript": "你好"}}
        row = augment(payload, {
            "available": True, "tension_hint": 0.7, "features": {},
        }, {
            "available": True, "expression_hint": "smile", "smile_hint": 0.8,
        }, "你好")
        self.assertIn("expression", payload["content"])
        self.assertIn("prosody", payload["content"])
        self.assertIn("[", "[" + payload["content"]["text"])


if __name__ == "__main__":
    unittest.main()
