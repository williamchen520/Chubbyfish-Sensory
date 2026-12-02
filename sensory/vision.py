"""Visual descriptors.

Primary backend: ``face_recognition`` if installed (128-d face embedding).
Fallback: a deterministic image descriptor for demos/tests.  The fallback is
NOT face recognition and is marked as such in every result.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .vectors import normalize


@dataclass
class VisualDescriptor:
    vector: List[float]
    backend: str
    quality: float
    width: int
    height: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vector": list(self.vector),
            "backend": self.backend,
            "quality": round(float(self.quality), 4),
            "width": self.width,
            "height": self.height,
            "face": self.backend == "face_recognition",
        }


def _fallback_descriptor(image: Image.Image) -> VisualDescriptor:
    width, height = image.size
    small = image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
    # Add coarse color layout so different scenes do not collapse to one vector.
    rgb = image.convert("RGB").resize((8, 8), Image.Resampling.BILINEAR)
    color = np.asarray(rgb, dtype=np.float32).reshape(-1) / 255.0
    vector = normalize(np.concatenate([arr, color]).tolist())
    return VisualDescriptor(vector=vector, backend="image-fallback",
                            quality=0.25, width=width, height=height)


def describe_image(path: str | Path) -> VisualDescriptor:
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    image = Image.open(image_path)
    try:
        try:
            import face_recognition  # type: ignore

            rgb = np.asarray(image.convert("RGB"))
            locations = face_recognition.face_locations(rgb)
            if locations:
                encodings = face_recognition.face_encodings(rgb, locations)
                if encodings:
                    return VisualDescriptor(
                        vector=normalize([float(x) for x in encodings[0]]),
                        backend="face_recognition",
                        quality=0.9,
                        width=image.width,
                        height=image.height,
                    )
        except ImportError:
            pass
        return _fallback_descriptor(image)
    finally:
        image.close()


def capture_camera(index: int = 0, out_dir: Optional[str] = None) -> str:
    """Capture one frame if OpenCV is installed; caller must delete the file."""
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("camera capture requires opencv-python") from exc
    camera = cv2.VideoCapture(index)
    try:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("camera returned no frame")
        target_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="sensory-camera-"))
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / "frame.jpg"
        cv2.imwrite(str(path), frame)
        return str(path)
    finally:
        camera.release()
