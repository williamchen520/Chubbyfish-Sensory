"""SQLite storage for the sensory world.

Only metadata and embeddings are stored. Raw frames/audio never enter this DB.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import Baseline, Consent, EmbeddingSample, Observation, Person, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    person_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    relationship TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    sample_id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    modality TEXT NOT NULL,
    vector TEXT NOT NULL,
    backend TEXT NOT NULL,
    quality REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_person ON samples(person_id);
CREATE INDEX IF NOT EXISTS idx_samples_modality ON samples(modality);
CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    modality TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    person_id TEXT,
    confidence REAL NOT NULL,
    unknown INTEGER NOT NULL,
    content TEXT NOT NULL DEFAULT '{}',
    evidence TEXT NOT NULL DEFAULT '[]',
    consent TEXT NOT NULL DEFAULT 'explicit',
    untrusted INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS baselines (
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    modality TEXT NOT NULL,
    features TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(person_id, modality)
);
CREATE TABLE IF NOT EXISTS consent (
    scope TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class SensoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- persons ---------------------------------------------------------
    def add_person(self, person: Person) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO persons(person_id, display_name, aliases, relationship, notes, created_at, updated_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (person.person_id, person.display_name, json.dumps(person.aliases),
                 person.relationship, person.notes, person.created_at, person.updated_at),
            )
            self._conn.commit()

    def update_person(self, person: Person) -> None:
        person.updated_at = now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE persons SET display_name=?, aliases=?, relationship=?, notes=?, updated_at=? "
                "WHERE person_id=?",
                (person.display_name, json.dumps(person.aliases), person.relationship,
                 person.notes, person.updated_at, person.person_id),
            )
            self._conn.commit()

    def get_person(self, person_id: str) -> Optional[Person]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM persons WHERE person_id=?", (person_id,)).fetchone()
        return _person(row) if row else None

    def find_person(self, name: str) -> Optional[Person]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM persons").fetchall()
        for row in rows:
            person = _person(row)
            if name in [person.display_name, *person.aliases]:
                return person
        return None

    def list_persons(self) -> List[Person]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM persons ORDER BY created_at").fetchall()
        return [_person(row) for row in rows]

    def delete_person(self, person_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM persons WHERE person_id=?", (person_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # -- samples ---------------------------------------------------------
    def add_sample(self, sample: EmbeddingSample) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO samples(sample_id, person_id, modality, vector, backend, quality, created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (sample.sample_id, sample.person_id, sample.modality,
                 json.dumps(sample.vector), sample.backend, sample.quality, sample.created_at),
            )
            self._conn.commit()

    def samples(self, modality: Optional[str] = None) -> List[EmbeddingSample]:
        with self._lock:
            if modality:
                rows = self._conn.execute(
                    "SELECT * FROM samples WHERE modality=? ORDER BY created_at", (modality,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM samples ORDER BY created_at").fetchall()
        return [_sample(row) for row in rows]

    def delete_samples(self, person_id: str, modality: Optional[str] = None) -> int:
        with self._lock:
            if modality:
                cur = self._conn.execute(
                    "DELETE FROM samples WHERE person_id=? AND modality=?", (person_id, modality)
                )
            else:
                cur = self._conn.execute("DELETE FROM samples WHERE person_id=?", (person_id,))
            self._conn.commit()
            return cur.rowcount

    # -- observations ----------------------------------------------------
    def save_observation(self, observation: Observation) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO observations(observation_id, modality, started_at, ended_at, person_id, "
                "confidence, unknown, content, evidence, consent, untrusted, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (observation.observation_id, observation.modality, observation.started_at,
                 observation.ended_at, observation.person_id, observation.confidence,
                 int(observation.unknown), json.dumps(observation.content, ensure_ascii=False),
                 json.dumps(observation.evidence, ensure_ascii=False), observation.consent,
                 int(observation.untrusted), observation.created_at),
            )
            self._conn.commit()

    def observations(self, limit: int = 50, modality: Optional[str] = None) -> List[Observation]:
        with self._lock:
            if modality:
                rows = self._conn.execute(
                    "SELECT * FROM observations WHERE modality=? ORDER BY created_at DESC LIMIT ?",
                    (modality, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM observations ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [_observation(row) for row in rows]

    def delete_observations(self, person_id: Optional[str] = None) -> int:
        with self._lock:
            if person_id:
                cur = self._conn.execute("DELETE FROM observations WHERE person_id=?", (person_id,))
            else:
                cur = self._conn.execute("DELETE FROM observations")
            self._conn.commit()
            return cur.rowcount

    # -- baselines -------------------------------------------------------
    def set_baseline(self, baseline: Baseline) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO baselines(person_id, modality, features, updated_at) "
                "VALUES(?,?,?,?) ON CONFLICT(person_id, modality) DO UPDATE SET "
                "features=excluded.features, updated_at=excluded.updated_at",
                (baseline.person_id, baseline.modality,
                 json.dumps(baseline.features), baseline.updated_at),
            )
            self._conn.commit()

    def get_baseline(self, person_id: str, modality: str) -> Optional[Baseline]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM baselines WHERE person_id=? AND modality=?",
                (person_id, modality),
            ).fetchone()
        if row is None:
            return None
        try:
            features = json.loads(row["features"] or "{}")
        except json.JSONDecodeError:
            features = {}
        return Baseline(person_id=row["person_id"], modality=row["modality"],
                        features=features, updated_at=row["updated_at"])

    # -- consent ---------------------------------------------------------
    def set_consent(self, consent: Consent) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO consent(scope, mode, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(scope) DO UPDATE SET mode=excluded.mode, updated_at=excluded.updated_at",
                (consent.scope, consent.mode, consent.updated_at),
            )
            self._conn.commit()

    def get_consent(self, scope: str) -> Consent:
        with self._lock:
            row = self._conn.execute("SELECT * FROM consent WHERE scope=?", (scope,)).fetchone()
        if row:
            return Consent(scope=row["scope"], mode=row["mode"], updated_at=row["updated_at"])
        return Consent(scope=scope, mode="off")

    def consents(self) -> List[Consent]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM consent ORDER BY scope").fetchall()
        return [Consent(scope=row["scope"], mode=row["mode"], updated_at=row["updated_at"]) for row in rows]


def _person(row: sqlite3.Row) -> Person:
    try:
        aliases = json.loads(row["aliases"] or "[]")
    except json.JSONDecodeError:
        aliases = []
    return Person(
        person_id=row["person_id"], display_name=row["display_name"], aliases=list(aliases),
        relationship=row["relationship"], notes=row["notes"],
        created_at=row["created_at"], updated_at=row["updated_at"],
    )


def _sample(row: sqlite3.Row) -> EmbeddingSample:
    return EmbeddingSample(
        sample_id=row["sample_id"], person_id=row["person_id"], modality=row["modality"],
        vector=[float(x) for x in json.loads(row["vector"])], backend=row["backend"],
        quality=float(row["quality"]), created_at=row["created_at"],
    )


def _observation(row: sqlite3.Row) -> Observation:
    return Observation(
        observation_id=row["observation_id"], modality=row["modality"],
        started_at=row["started_at"], ended_at=row["ended_at"],
        person_id=row["person_id"], confidence=float(row["confidence"]),
        unknown=bool(row["unknown"]), content=json.loads(row["content"] or "{}"),
        evidence=json.loads(row["evidence"] or "[]"), consent=row["consent"],
        untrusted=bool(row["untrusted"]), created_at=row["created_at"],
    )
