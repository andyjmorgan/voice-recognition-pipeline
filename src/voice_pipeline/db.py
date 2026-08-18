"""SQLite working state.

Deliberately disposable. Every durable fact is an object in the bucket — the
utterances, one immutable object per human decision under assignments/, the
flags, the published gallery — so losing this file costs nothing that
POST /api/admin/reindex cannot rebuild. Nothing may live here that is not a
cache or a draft.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS voice_session (
  session       TEXT PRIMARY KEY,
  captured_at   TEXT,
  audio_s       REAL NOT NULL DEFAULT 0,
  n_kept        INTEGER NOT NULL DEFAULT 0,
  duty          REAL,          -- speech seconds / span: high means continuous audio
  mean_utt_s    REAL,
  background    INTEGER NOT NULL DEFAULT 0,   -- shaped like a television, not a conversation
  discovered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS speaker (
  speaker_id   TEXT PRIMARY KEY,
  name         TEXT NOT NULL,
  kind         TEXT NOT NULL DEFAULT 'person',  -- person|background
  centroid     BLOB,           -- float32[256], NULL until the voice has clips
  n_utterances INTEGER NOT NULL DEFAULT 0,
  seconds      REAL NOT NULL DEFAULT 0,
  created_at   TEXT NOT NULL,
  updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS utterance (
  utterance_id       TEXT PRIMARY KEY,
  session            TEXT NOT NULL,
  idx                INTEGER NOT NULL,
  start_ms           INTEGER,
  end_ms             INTEGER,
  dur_s              REAL,
  transcript         TEXT,
  captured_at        TEXT,
  source             TEXT,
  background_session INTEGER NOT NULL DEFAULT 0,
  f0_hz              REAL,
  emb                BLOB NOT NULL,   -- float32[256], L2-normalised
  -- Lowest agreement between this clip's embedding and any window of it. Below
  -- the threshold the clip holds more than one voice, so its embedding is an
  -- average of people and must never define one. NULL = too short to window,
  -- which cannot hold two turns and so counts as pure.
  purity             REAL,
  n_voices           INTEGER,
  -- Set on a slice cut out of a mixed clip. The parent stays as evidence.
  parent_id          TEXT,
  start_in_parent_s  REAL,
  clip_key           TEXT,
  -- "Come back to this": still unrated, but out of the run so it stops arriving.
  flagged            INTEGER NOT NULL DEFAULT 0,
  flag_note          TEXT,
  speaker_id         TEXT REFERENCES speaker(speaker_id) ON DELETE SET NULL,
  assign_source      TEXT,            -- auto|human
  assign_score       REAL,
  cluster_id         INTEGER,
  discovered_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_utt_speaker ON utterance(speaker_id);
CREATE INDEX IF NOT EXISTS ix_utt_cluster ON utterance(cluster_id) WHERE speaker_id IS NULL;
CREATE INDEX IF NOT EXISTS ix_utt_session ON utterance(session, idx);
"""

# Indexes over columns a migration may have just added. Kept apart from SCHEMA
# because executescript runs before any ALTER, so a CREATE INDEX on a new column
# fails against a database that predates it — which crash-looped a deployment.
POST_MIGRATION_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_utt_parent ON utterance(parent_id)",
)


class Db:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Additive only. This file is disposable and every durable record can be
        replayed from the bucket, so a migration that could lose a column is
        never worth writing."""
        additions = {
            "utterance": [
                ("purity", "REAL"),
                ("n_voices", "INTEGER"),
                ("parent_id", "TEXT"),
                ("start_in_parent_s", "REAL"),
                ("clip_key", "TEXT"),
                ("flagged", "INTEGER NOT NULL DEFAULT 0"),
                ("flag_note", "TEXT"),
            ],
        }
        for table, columns in additions.items():
            try:
                have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            except sqlite3.Error:
                continue
            if not have:
                continue
            for name, decl in columns:
                if name not in have:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        for stmt in POST_MIGRATION_INDEXES:
            self._conn.execute(stmt)

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Single writer. BEGIN IMMEDIATE so a concurrent writer fails fast
        rather than deadlocking halfway through a transaction."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self._conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self._conn.execute(sql, params).fetchone()

    def get_meta(self, key: str, default: Any = None) -> Any:
        r = self.one("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def set_meta(self, key: str, value: Any) -> None:
        with self.write() as c:
            c.execute("INSERT INTO meta(key,value) VALUES(?,?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (key, json.dumps(value)))

    def close(self) -> None:
        self._conn.close()
