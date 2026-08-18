"""Opening a database written by an older version must not fail.

This file exists because it did fail. Version 0.6.0 added `purity` and
`parent_id` to `utterance` plus an index over `parent_id`, and put the index in
SCHEMA alongside the table definition. On a fresh database that works, and
every test passed. On the deployed database, executescript ran the CREATE INDEX
before the ALTER TABLE that adds the column, and the pod crash-looped with
"no such column: parent_id".

Every test below therefore starts from a database that predates the columns,
which is the only shape that can catch this class of bug.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_pipeline.db import Db

# The voice tables exactly as 0.5.0 created them: no purity, n_voices,
# parent_id, start_in_parent_s or clip_key.
OLD_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE speaker (
  speaker_id TEXT PRIMARY KEY, name TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'person', centroid BLOB,
  n_utterances INTEGER NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE utterance (
  utterance_id TEXT PRIMARY KEY, session TEXT NOT NULL, idx INTEGER NOT NULL,
  start_ms INTEGER, end_ms INTEGER, dur_s REAL, transcript TEXT,
  captured_at TEXT, source TEXT,
  background_session INTEGER NOT NULL DEFAULT 0, f0_hz REAL,
  emb BLOB NOT NULL, speaker_id TEXT, assign_source TEXT, assign_score REAL,
  cluster_id INTEGER, discovered_at TEXT NOT NULL
);
"""


@pytest.fixture
def old_db_path(tmp_path) -> Path:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(str(path))
    conn.executescript(OLD_SCHEMA)
    conn.execute(
        "INSERT INTO speaker (speaker_id, name, kind, created_at, updated_at) "
        "VALUES ('andrew','Andrew','person','2026-08-16','2026-08-16')"
    )
    conn.execute(
        "INSERT INTO utterance (utterance_id, session, idx, dur_s, emb, speaker_id, "
        "discovered_at) VALUES ('u1','s1',0,2.5,?, 'andrew','2026-08-16')",
        (np.ones(256, dtype=np.float32).tobytes(),),
    )
    conn.commit()
    conn.close()
    return path


def test_an_older_database_opens(old_db_path):
    Db(old_db_path).close()


def test_the_new_columns_are_added(old_db_path):
    db = Db(old_db_path)
    have = {r["name"] for r in db.query("PRAGMA table_info(utterance)")}
    assert {"purity", "n_voices", "parent_id", "start_in_parent_s", "clip_key"} <= have
    db.close()


def test_the_index_over_an_added_column_exists(old_db_path):
    """The exact failure: the index must be created after the ALTER, not with
    the table."""
    db = Db(old_db_path)
    names = {r["name"] for r in db.query("PRAGMA index_list(utterance)")}
    assert "ix_utt_parent" in names
    db.close()


def test_existing_rows_survive_and_read_as_pure(old_db_path):
    """A clip ingested before purity existed reads as NULL, which the grouping
    treats as "too short to hold two turns" — the safe reading for clips that
    were never analysed."""
    db = Db(old_db_path)
    row = db.one("SELECT purity, speaker_id FROM utterance WHERE utterance_id='u1'")
    assert row["purity"] is None
    assert row["speaker_id"] == "andrew"
    db.close()


def test_opening_twice_is_idempotent(old_db_path):
    Db(old_db_path).close()
    db = Db(old_db_path)
    assert db.one("SELECT COUNT(*) n FROM utterance")["n"] == 1
    db.close()


def test_a_fresh_database_has_the_same_shape(tmp_path, old_db_path):
    fresh, migrated = Db(tmp_path / "fresh.db"), Db(old_db_path)
    cols = lambda d: {r["name"] for r in d.query("PRAGMA table_info(utterance)")}  # noqa: E731
    assert cols(fresh) == cols(migrated)
    fresh.close()
    migrated.close()
