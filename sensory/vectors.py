"""Small vector helpers; no model dependency."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence


def normalize(vector: Sequence[float]) -> List[float]:
    values = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 1e-12:
        return values
    return [x / norm for x in values]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def mean_vector(vectors: Iterable[Sequence[float]]) -> Optional[List[float]]:
    rows = [normalize(v) for v in vectors if v]
    if not rows:
        return None
    size = len(rows[0])
    if any(len(row) != size for row in rows):
        return None
    return normalize([sum(row[i] for row in rows) / len(rows) for i in range(size)])
