"""Grouping, assignment and the gates that stop a voice being filed as a sibling."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_pipeline import group
from voice_pipeline.config import Config
from voice_pipeline.db import Db


class FakeStore:
    """Captures the durable writes without touching S3."""

    def __init__(self):
        self.objects: dict[str, dict] = {}

    def put_json(self, key: str, doc: dict) -> None:
        self.objects[key] = doc

    def list_assignments(self):
        for k, v in self.objects.items():
            if k.startswith("assignments/"):
                yield v


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def voice(seed: int, dim: int = 256) -> np.ndarray:
    """A speaker's direction in embedding space."""
    return unit(np.random.default_rng(seed).normal(size=dim))


def utterance_near(base: np.ndarray, spread: float, seed: int) -> np.ndarray:
    """One utterance of that speaker: their direction plus a controlled offset.

    The offset is a unit vector scaled by `spread`, so the resulting cosine to
    the speaker is about 1/sqrt(1 + spread^2) regardless of dimension. Scaling
    raw gaussian noise instead would grow with sqrt(dim) and put every
    "same speaker" clip further apart than two real strangers.
    """
    rng = np.random.default_rng(seed)
    offset = rng.normal(size=base.shape)
    offset /= np.linalg.norm(offset)
    return unit(base + spread * offset)


# spread 0.6 -> cosine ~0.86 to the speaker's centre, a little tighter than the
# 0.73-0.80 measured on real clusters; 0.85 -> ~0.76, about what real ones show.
TIGHT = 0.6
REALISTIC = 0.85


@pytest.fixture
def db(tmp_path) -> Db:
    d = Db(tmp_path / "test.db")
    group.ensure_seed_speakers(d, ("Andrew","Cathy","Ben","Fionn","Jack"))
    return d


@pytest.fixture
def cfg() -> Config:
    return Config()


def add_utterance(db: Db, utt_id: str, emb: np.ndarray, session: str = "s1", dur: float = 2.0):
    with db.write() as c:
        c.execute(
            """INSERT INTO utterance
               (utterance_id, session, idx, dur_s, transcript, emb, discovered_at)
               VALUES (?,?,?,?,?,?,?)""",
            (utt_id, session, int(utt_id.split("_")[-1]), dur, "", emb.tobytes(),
             datetime.now(UTC).isoformat()),
        )


# --- roster -------------------------------------------------------------------


def test_family_roster_is_seeded(db):
    names = {r["name"] for r in db.query("SELECT name FROM speaker WHERE kind='person'")}
    assert {"Andrew", "Cathy", "Ben", "Fionn", "Jack"} <= names


def test_background_bucket_exists_and_is_not_a_person(db):
    row = db.one("SELECT kind FROM speaker WHERE speaker_id=?", (group.BACKGROUND_SPEAKER,))
    assert row["kind"] == "background"


def test_more_people_can_be_added(db):
    sid = group.create_speaker(db, "Granny Mary")
    assert sid == "granny-mary"
    assert db.one("SELECT name FROM speaker WHERE speaker_id=?", (sid,))["name"] == "Granny Mary"


def test_adding_the_same_person_twice_is_a_no_op(db):
    a = group.create_speaker(db, "Ben")
    b = group.create_speaker(db, "Ben")
    assert a == b
    assert db.one("SELECT COUNT(*) n FROM speaker WHERE speaker_id='ben'")["n"] == 1


# --- clustering ---------------------------------------------------------------


def test_two_distinct_voices_land_in_different_clusters(db, cfg):
    a, b = voice(1), voice(2)
    for i in range(6):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, REALISTIC, 100 + i))
        add_utterance(db, f"b_{i:04d}", utterance_near(b, REALISTIC, 200 + i))

    group.recluster(db, cfg)

    labels_a = {r["cluster_id"] for r in db.query(
        "SELECT cluster_id FROM utterance WHERE utterance_id LIKE 'a\\_%' ESCAPE '\\'")}
    labels_b = {r["cluster_id"] for r in db.query(
        "SELECT cluster_id FROM utterance WHERE utterance_id LIKE 'b\\_%' ESCAPE '\\'")}
    assert labels_a.isdisjoint(labels_b), "two speakers must never share a cluster"


def test_cluster_summary_reports_what_a_human_needs(db, cfg):
    a = voice(1)
    for i in range(5):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 300 + i), session="20260815T0900")
    group.recluster(db, cfg)

    summaries = group.cluster_summaries(db)
    assert summaries
    top = summaries[0]
    assert top["n"] == 5
    assert top["cohesion"] > 0.5
    assert len(top["samples"]) <= 8


# --- assignment ---------------------------------------------------------------


def test_naming_a_cluster_files_every_clip_and_builds_a_centroid(db, cfg):
    store = FakeStore()
    a = voice(1)
    for i in range(5):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 400 + i))

    ids = [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")]
    n = group.assign_utterances(db, store, ids, "ben", "andy")

    assert n == 5
    sp = db.one("SELECT centroid, n_utterances FROM speaker WHERE speaker_id='ben'")
    assert sp["n_utterances"] == 5
    assert sp["centroid"] is not None
    assert len(store.objects) == 5, "every assignment is its own immutable object"


def test_assignment_survives_a_lost_database(db, cfg, tmp_path):
    """SQLite is disposable: the durable record must be able to rebuild it."""
    store = FakeStore()
    a = voice(1)
    for i in range(3):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 500 + i))
    ids = [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")]
    group.assign_utterances(db, store, ids, "cathy", "andy")

    fresh = Db(tmp_path / "rebuilt.db")
    group.ensure_seed_speakers(fresh, ("Andrew","Cathy","Ben","Fionn","Jack"))
    for i in range(3):
        add_utterance(fresh, f"a_{i:04d}", utterance_near(a, TIGHT, 500 + i))

    restored = group.restore_assignments(fresh, store)
    assert restored == 3
    assert fresh.one(
        "SELECT COUNT(*) n FROM utterance WHERE speaker_id='cathy'")["n"] == 3


def test_unknown_speaker_is_rejected(db):
    with pytest.raises(ValueError):
        group.assign_utterances(db, FakeStore(), [], "nobody", "andy")


# --- auto-assignment gates ----------------------------------------------------


def test_a_clear_match_is_filed_without_a_human(db, cfg):
    store = FakeStore()
    a = voice(1)
    for i in range(5):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 600 + i))
    ids = [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")]
    group.assign_utterances(db, store, ids, "andrew", "andy")

    add_utterance(db, "a_0099", utterance_near(a, TIGHT, 999))
    result = group.auto_assign(db, cfg)

    assert result["assigned"] == 1
    row = db.one("SELECT speaker_id, assign_source FROM utterance WHERE utterance_id='a_0099'")
    assert row["speaker_id"] == "andrew"
    assert row["assign_source"] == "auto"


def test_a_stranger_is_left_unknown(db, cfg):
    store = FakeStore()
    a = voice(1)
    for i in range(5):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 700 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")],
        "andrew", "andy")

    add_utterance(db, "z_0001", voice(42))
    group.auto_assign(db, cfg)

    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='z_0001'")[
        "speaker_id"] is None


def test_two_similar_voices_are_never_guessed_between(db, cfg):
    """The margin gate is what stops one sibling being filed as the other."""
    store = FakeStore()
    base = voice(7)
    ben = unit(base + 0.05 * voice(8))
    jack = unit(base + 0.05 * voice(9))

    for i in range(5):
        add_utterance(db, f"ben_{i:04d}", utterance_near(ben, 0.05, 800 + i))
        add_utterance(db, f"jack_{i:04d}", utterance_near(jack, 0.05, 900 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query(
            "SELECT utterance_id FROM utterance WHERE utterance_id LIKE 'ben%'")],
        "ben", "andy")
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query(
            "SELECT utterance_id FROM utterance WHERE utterance_id LIKE 'jack%'")],
        "jack", "andy")

    # An utterance sitting exactly between the two must not be attributed.
    add_utterance(db, "mid_0001", unit(ben + jack))
    group.auto_assign(db, cfg)

    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='mid_0001'")[
        "speaker_id"] is None


def test_auto_assign_does_nothing_with_an_empty_gallery(db, cfg):
    add_utterance(db, "a_0001", voice(1))
    assert group.auto_assign(db, cfg)["assigned"] == 0


# --- the flywheel -------------------------------------------------------------


def test_enrolment_progress_reflects_the_work_done(db, cfg):
    store = FakeStore()
    a = voice(1)
    for i in range(group.ENROL_MIN_UTTERANCES):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 1000 + i),
                      session=f"2026081{i % 5}T0900", dur=5.0)
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")],
        "fionn", "andy")

    stats = {s["speaker_id"]: s for s in group.speaker_stats(db)}
    assert stats["fionn"]["enrolled"] is True
    assert stats["fionn"]["progress"] == 1.0
    assert stats["andrew"]["enrolled"] is False
    assert stats["andrew"]["needs"]


def test_a_new_voice_starts_empty_not_broken(db):
    stats = {s["speaker_id"]: s for s in group.speaker_stats(db)}
    assert stats["jack"]["n_utterances"] == 0
    assert stats["jack"]["cohesion"] is None
    assert stats["jack"]["progress"] == 0.0


# --- gallery ------------------------------------------------------------------


def test_gallery_holds_only_people_with_clips(db, cfg):
    store = FakeStore()
    a = voice(1)
    for i in range(4):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 1100 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")],
        "andrew", "andy")

    out = group.build_gallery(db, store, cfg)
    doc = store.objects["gallery/latest.json"]

    assert out["speakers"] == 1
    assert [s["speaker_id"] for s in doc["speakers"]] == ["andrew"]
    assert len(doc["speakers"][0]["centroid"]) == 256
    assert np.isclose(np.linalg.norm(doc["speakers"][0]["centroid"]), 1.0, atol=1e-5)


def test_gallery_revision_increments(db, cfg):
    store = FakeStore()
    first = group.build_gallery(db, store, cfg)["rev"]
    second = group.build_gallery(db, store, cfg)["rev"]
    assert second == first + 1
    assert f"gallery/rev-{second:05d}.json" in store.objects


def test_background_audio_never_reaches_the_gallery(db, cfg):
    store = FakeStore()
    tv = voice(31)
    for i in range(4):
        add_utterance(db, f"tv_{i:04d}", utterance_near(tv, TIGHT, 1200 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")],
        group.BACKGROUND_SPEAKER, "andy")

    group.build_gallery(db, store, cfg)
    assert store.objects["gallery/latest.json"]["speakers"] == []


# --- junk is matched by its members, not by an average of them ----------------


def test_junk_is_matched_against_any_binned_clip(db, cfg):
    """A television is many voices, so its centre points nowhere; nearest
    neighbour asks whether a clip sounds like ANY clip already binned.

    Off by default — see test_junk_is_not_binned_automatically_by_default — so
    this enables it to test the mechanism itself.
    """
    cfg.junk_nn = 0.60
    store = FakeStore()
    tv_one, tv_two = voice(21), voice(22)  # nothing alike, as two channels are
    add_utterance(db, "tv_0001", tv_one)
    add_utterance(db, "tv_0002", tv_two)
    group.assign_utterances(db, store, ["tv_0001", "tv_0002"], group.BACKGROUND_SPEAKER, "andy")

    # A clip resembling only the second binned example must still be binned.
    add_utterance(db, "tv_0003", utterance_near(tv_two, 0.3, 42))
    result = group.auto_assign(db, cfg)

    assert result["binned_as_junk"] == 1
    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='tv_0003'")[
        "speaker_id"] == group.BACKGROUND_SPEAKER


def test_junk_is_checked_before_people(db, cfg):
    """When binning is enabled, it is checked first: a television can score
    respectably against a person, and filing it as one costs a real voice."""
    cfg.junk_nn = 0.60
    store = FakeStore()
    tv = voice(23)
    add_utterance(db, "tv_0001", tv)
    group.assign_utterances(db, store, ["tv_0001"], group.BACKGROUND_SPEAKER, "andy")
    for i in range(3):
        add_utterance(db, f"a_{i:04d}", utterance_near(voice(24), TIGHT, 300 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query(
            "SELECT utterance_id FROM utterance WHERE utterance_id LIKE 'a\\_%' ESCAPE '\\'")],
        "andrew", "andy")

    add_utterance(db, "tv_0002", utterance_near(tv, 0.2, 77))
    group.auto_assign(db, cfg)

    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='tv_0002'")[
        "speaker_id"] == group.BACKGROUND_SPEAKER


def test_a_persons_clip_is_not_binned_as_junk(db, cfg):
    store = FakeStore()
    add_utterance(db, "tv_0001", voice(25))
    group.assign_utterances(db, store, ["tv_0001"], group.BACKGROUND_SPEAKER, "andy")
    a = voice(26)
    for i in range(3):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 400 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query(
            "SELECT utterance_id FROM utterance WHERE utterance_id LIKE 'a\\_%' ESCAPE '\\'")],
        "cathy", "andy")

    add_utterance(db, "a_0099", utterance_near(a, TIGHT, 999))
    group.auto_assign(db, cfg)

    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='a_0099'")[
        "speaker_id"] == "cathy"


# --- the queue puts unnamed voices first --------------------------------------


def test_groups_the_gallery_already_knows_sink_below_new_ones(db, cfg):
    store = FakeStore()
    known = voice(31)
    for i in range(4):
        add_utterance(db, f"k_{i:04d}", utterance_near(known, TIGHT, 500 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")],
        "andrew", "andy")

    # A big group of the known voice, and a smaller group of somebody new.
    for i in range(6):
        add_utterance(db, f"more_{i:04d}", utterance_near(known, TIGHT, 600 + i))
    stranger = voice(32)
    for i in range(3):
        add_utterance(db, f"new_{i:04d}", utterance_near(stranger, TIGHT, 700 + i))

    group.recluster(db, cfg)
    out = group.cluster_summaries(db, min_size=2, hi=cfg.assign_hi)

    assert out, "there should be groups to show"
    assert not out[0]["recognised"], "an unnamed voice must come before a known one"
    assert group.cluster_summaries(db, min_size=2, hi=cfg.assign_hi, only="new")
    assert all(
        not c["recognised"]
        for c in group.cluster_summaries(db, min_size=2, hi=cfg.assign_hi, only="new")
    )


# --- the disposability claim, tested rather than asserted ---------------------


def test_a_rebuilt_database_recreates_the_voices_it_replays(db, cfg, tmp_path):
    """The durable record names speakers a fresh database has never heard of.

    This failed in deployment: the replay hit a foreign key and every human
    decision was lost, which would have made "this database is disposable" a
    false claim rather than a design property.
    """
    store = FakeStore()
    a = voice(1)
    for i in range(3):
        add_utterance(db, f"a_{i:04d}", utterance_near(a, TIGHT, 900 + i))
    ids = [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")]
    group.assign_utterances(db, store, ids, "cathy", "andy")

    # A brand new database: no roster, no speakers, nothing but the store.
    fresh = Db(tmp_path / "rebuilt.db")
    group.ensure_seed_speakers(fresh)          # no seed roster at all
    for i in range(3):
        add_utterance(fresh, f"a_{i:04d}", utterance_near(a, TIGHT, 900 + i))

    restored = group.restore_assignments(fresh, store)

    assert restored == 3
    assert fresh.one("SELECT COUNT(*) n FROM utterance WHERE speaker_id='cathy'")["n"] == 3
    row = fresh.one("SELECT name, kind FROM speaker WHERE speaker_id='cathy'")
    assert row is not None, "the voice must be recreated, not dropped"
    assert row["kind"] == "person"


def test_a_rebuild_keeps_junk_buckets_as_junk(db, cfg, tmp_path):
    """A recreated bucket must not come back as a person, or a television
    would start defining a voice."""
    store = FakeStore()
    add_utterance(db, "tv_0001", voice(41))
    group.assign_utterances(db, store, ["tv_0001"], group.BACKGROUND_SPEAKER, "andy")

    fresh = Db(tmp_path / "rebuilt2.db")
    add_utterance(fresh, "tv_0001", voice(41))
    group.restore_assignments(fresh, store)

    row = fresh.one("SELECT kind FROM speaker WHERE speaker_id=?", (group.BACKGROUND_SPEAKER,))
    assert row["kind"] == "background"


def test_assignment_runs_out_the_cascade_on_a_rebuild(db, cfg):
    """Each clip filed sharpens the voice it joined, which lets the next pass
    place clips the last one could not. A rebuild that runs one pass reproduces
    a fraction of the state the durable record implies."""
    store = FakeStore()
    a = voice(51)
    # A seed the human named, then a chain of clips each a little further out.
    for i in range(3):
        add_utterance(db, f"seed_{i:04d}", utterance_near(a, TIGHT, 1000 + i))
    group.assign_utterances(
        db, store,
        [r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")],
        "andrew", "andy")
    for i in range(12):
        add_utterance(db, f"chain_{i:04d}", utterance_near(a, REALISTIC, 1100 + i))

    one_pass = group.auto_assign(db, cfg)["assigned"]
    settled = group.auto_assign_until_settled(db, cfg)

    assert settled["passes"] >= 1
    filed = db.one("SELECT COUNT(*) n FROM utterance WHERE speaker_id='andrew'")["n"]
    assert filed >= 3 + one_pass, "running it out must place at least as much as one pass"
    # And it must stop rather than loop.
    assert group.auto_assign_until_settled(db, cfg)["passes"] <= 2


def test_junk_is_not_binned_automatically_by_default(db, cfg):
    """A junk pile is defined by what is not useful, not by whose voice it is:
    it fills with room audio and overlapping speech, both full of the
    household's own voices. Matching a person against it is partly matching
    them against themselves, and every clip wrongly binned makes the next pass
    worse. Recalibration at 740 binned clips found no safe threshold at all."""
    store = FakeStore()
    tv = voice(61)
    add_utterance(db, "tv_0001", tv)
    group.assign_utterances(db, store, ["tv_0001"], group.BACKGROUND_SPEAKER, "andy")

    add_utterance(db, "tv_0002", utterance_near(tv, 0.1, 61))
    result = group.auto_assign(db, cfg)

    assert cfg.junk_nn == 0, "automatic binning is off unless a threshold is set"
    assert result["binned_as_junk"] == 0
    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='tv_0002'")[
        "speaker_id"] is None, "it waits for a human rather than guessing"


def test_junk_binning_still_works_when_deliberately_enabled(db, cfg):
    """The mechanism stays: a pile that really is all television can use it."""
    cfg.junk_nn = 0.60
    store = FakeStore()
    tv = voice(62)
    add_utterance(db, "tv_0001", tv)
    group.assign_utterances(db, store, ["tv_0001"], group.BACKGROUND_SPEAKER, "andy")

    add_utterance(db, "tv_0002", utterance_near(tv, 0.1, 62))
    assert group.auto_assign(db, cfg)["binned_as_junk"] == 1
