import io
import math
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from sensory import audio, vision
from sensory.consent import ConsentError, ConsentManager
from sensory.identity import IdentityEngine
from sensory.models import EmbeddingSample, Person, new_id
from sensory.observations import observe_face, observe_voice
from sensory.store import SensoryStore
from sensory.vectors import cosine, normalize


def make_image(path: Path, variant: int = 0) -> None:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :32] = (200, 30, 30) if variant == 0 else (30, 30, 200)
    arr[:, 32:] = (240, 240, 240) if variant == 0 else (20, 20, 20)
    Image.fromarray(arr).save(path)


def make_wav(path: Path, freq: float = 220.0, seconds: float = 1.0) -> None:
    rate = 16000
    t = np.arange(int(rate * seconds)) / rate
    samples = (0.25 * np.sin(2 * math.pi * freq * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


class SensoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = SensoryStore(self.root / "sensory.db")
        self.consent = ConsentManager(self.store)
        for scope in ("audio", "vision", "identity"):
            self.consent.set(scope, "explicit")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_vectors_and_consent(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(normalize([3, 4]), [0.6, 0.8])
        self.consent.set("vision", "off")
        with self.assertRaises(ConsentError):
            self.consent.require("vision")

    def test_store_person_and_sample(self):
        person = Person(person_id="p1", display_name="Alice")
        self.store.add_person(person)
        self.assertEqual(self.store.find_person("Alice").person_id, "p1")
        self.store.add_sample(EmbeddingSample(
            sample_id="s1", person_id="p1", modality="face",
            vector=[1, 0], backend="test", quality=1.0,
        ))
        self.assertEqual(len(self.store.samples("face")), 1)
        self.assertTrue(self.store.delete_person("p1"))
        self.assertEqual(self.store.samples("face"), [])

    def test_identity_known_unknown_and_conflict(self):
        self.store.add_person(Person(person_id="p1", display_name="Alice"))
        engine = IdentityEngine(self.store)
        engine.enroll_sample("p1", "face", [1, 0], "test", 1.0)
        engine.enroll_sample("p1", "voice", [1, 0], "test", 1.0)
        self.assertEqual(engine.identify("face", [1, 0], "test").person_id, "p1")
        unknown = engine.identify("face", [0, 1], "test")
        self.assertTrue(unknown.unknown)
        face = engine.identify("face", [1, 0], "test")
        voice = engine.identify("voice", [1, 0], "test")
        fused = engine.fuse(face, voice)
        self.assertEqual(fused.person_id, "p1")
        self.assertFalse(fused.unknown)

    def test_face_and_voice_observations(self):
        self.store.add_person(Person(person_id="p1", display_name="Alice"))
        engine = IdentityEngine(self.store)
        image = self.root / "a.png"
        wav = self.root / "a.wav"
        make_image(image)
        make_wav(wav)
        face = vision.describe_image(image).to_dict()
        voice = audio.describe_wav(wav)
        engine.enroll_sample("p1", "face", face["vector"], face["backend"], face["quality"])
        engine.enroll_sample("p1", "voice", voice["vector"], voice["backend"], voice["quality"])
        obs_face = observe_face(self.store, self.consent, engine, face)
        obs_voice = observe_voice(self.store, self.consent, engine, voice, "hello")
        self.assertEqual(obs_face.person_id, "p1")
        self.assertEqual(obs_voice.person_id, "p1")
        self.assertEqual(len(self.store.observations()), 2)

    def test_doctor_reports_fallbacks(self):
        from sensory import cli
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["doctor"]), 0)
        self.assertIn('"backend":', out.getvalue())
        self.assertIn('"insightface":', out.getvalue())
        self.assertIn('"resemblyzer":', out.getvalue())

    def test_fusion_conflict_is_unknown(self):
        self.store.add_person(Person(person_id="p1", display_name="Alice"))
        self.store.add_person(Person(person_id="p2", display_name="Bob"))
        engine = IdentityEngine(self.store)
        engine.enroll_sample("p1", "face", [1, 0], "test", 1.0)
        engine.enroll_sample("p2", "voice", [1, 0], "test", 1.0)
        face = engine.identify("face", [1, 0], "test")
        voice = engine.identify("voice", [1, 0], "test")
        fused = engine.fuse(face, voice)
        self.assertTrue(fused.unknown)
        self.assertEqual(fused.reason, "face/voice conflict")

    def test_cli_end_to_end(self):
        from sensory import cli
        db = str(self.root / "cli.db")
        image = self.root / "cli.png"
        wav = self.root / "cli.wav"
        make_image(image)
        make_wav(wav)
        for scope in ("identity", "vision", "audio"):
            self.assertEqual(cli.main(["--db", db, "consent", "--scope", scope,
                                       "--mode", "explicit"]), 0)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["--db", db, "enroll", "--name", "Alice",
                                       "--face", str(image), "--voice", str(wav)]), 0)
            self.assertEqual(cli.main(["--db", db, "look", "--image", str(image)]), 0)
            self.assertEqual(cli.main(["--db", db, "persons"]), 0)
        self.assertIn('"display_name": "Alice"', out.getvalue())

    def test_fallback_vision_is_deterministic(self):
        image = self.root / "a.png"
        other = self.root / "b.png"
        make_image(image, 0)
        make_image(other, 1)
        a = vision.describe_image(image)
        b = vision.describe_image(image)
        c = vision.describe_image(other)
        self.assertEqual(a.vector, b.vector)
        self.assertLess(cosine(a.vector, c.vector), 0.9)


if __name__ == "__main__":
    unittest.main()
