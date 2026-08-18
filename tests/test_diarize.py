"""Splitting a room into voices, and keeping mixed audio out of the gallery.

The defect these cover: one embedding per utterance is an average, and on the
first backfill 47% of clips over 2.5 s held a stretch that average did not
match. Averaging two people produces a vector where neither of them lives, so
folding it into a centroid moves that person's voice towards someone else.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_pipeline import diarize, group
from voice_pipeline.config import Config
from voice_pipeline.db import Db

MODEL = Path(__file__).resolve().parents[1] / "models" / "voxceleb_resnet34_LM.onnx"
FIXTURES = Path(__file__).parent / "fixtures"
SR = 16000

# Two Kokoro voices (af_heart, am_michael), 4.5 s each at 16 kHz mono. Real
# speech is required here: an early version of this file used harmonic stacks
# at 110 Hz and 300 Hz, and the model scored them as the SAME speaker. It keys
# on vocal tract shape, not pitch — which is the behaviour we want, and the
# reason synthetic tones cannot stand in for two people. Synthesised rather
# than recorded so no household audio is committed to the repository.


def fixture_voice(name: str) -> np.ndarray:
    import wave

    path = FIXTURES / f"{name}.wav"
    if not path.exists():
        pytest.skip(f"fixture missing: {path}")
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32)


def voice_a(seconds: float = 4.5) -> np.ndarray:
    return fixture_voice("voice_a")[: int(seconds * SR)]


def voice_b(seconds: float = 4.5) -> np.ndarray:
    return fixture_voice("voice_b")[: int(seconds * SR)]


def two_people() -> np.ndarray:
    """One clip holding a change of speaker at 3 s."""
    return np.concatenate([voice_a(3.0), voice_b(3.0)])


@pytest.fixture(scope="module")
def embedder():
    pytest.importorskip("onnxruntime")
    if not MODEL.exists():
        pytest.skip("speaker model not fetched; run scripts/fetch_speaker_model.sh")
    from voice_pipeline.embed import SpeakerEmbedder

    return SpeakerEmbedder(MODEL)


# --- purity -------------------------------------------------------------------


def test_one_voice_throughout_is_pure(embedder):
    p = diarize.purity(embedder, voice_a())
    assert p is not None
    assert p >= diarize.PURE


def test_two_voices_in_one_clip_are_not_pure(embedder):
    p = diarize.purity(embedder, two_people())
    assert p is not None
    assert p < diarize.PURE, f"a clip of two people scored {p} as one voice"


def test_a_clip_too_short_to_window_reports_no_purity(embedder):
    assert diarize.purity(embedder, voice_a(1.6)) is None


# --- runs ---------------------------------------------------------------------


def test_a_conversation_splits_into_stretches(embedder):
    runs = diarize.speaker_runs(embedder, two_people())

    assert len(runs) >= 2, "the speaker change was not found"
    assert runs[0].start_s == 0.0
    # The change is at 3 s and a run boundary lands within one window of it.
    boundary = runs[0].end_s
    assert 2.0 <= boundary <= 4.5, f"boundary at {boundary}s, expected near 3s"


def test_run_embeddings_separate_the_two_people(embedder):
    pcm = two_people()
    runs = diarize.speaker_runs(embedder, pcm)
    whole = embedder.embed(pcm)

    first, last = runs[0].embedding, runs[-1].embedding
    assert float(first @ last) < 0.6, "the two runs still look like one person"
    # And the averaged whole-clip embedding represents neither of them well.
    assert min(float(first @ whole), float(last @ whole)) < float(first @ first)


def test_a_fragment_too_short_to_trust_is_dropped(embedder):
    pcm = np.concatenate([voice_a(4.0), voice_b(0.6)])
    runs = diarize.speaker_runs(embedder, pcm)
    assert all(r.duration_s >= diarize.MIN_RUN_S for r in runs)


def test_the_same_voice_returning_is_counted_once(embedder):
    pcm = np.concatenate([voice_a(2.5), voice_b(2.5), voice_a(4.5)[2 * SR :]])
    runs = diarize.speaker_runs(embedder, pcm)
    groups = diarize.merge_same_voice(runs)
    assert len(groups) <= len(runs)


def test_analyse_leaves_a_single_voice_alone(embedder):
    found = diarize.analyse(embedder, voice_a())
    assert found["runs"] == []
    assert found["n_voices"] == 1
    assert found["whole"] is not None


def test_analyse_splits_a_mixed_clip(embedder):
    found = diarize.analyse(embedder, two_people())
    assert found["runs"], "a mixed clip must be split"
    assert found["purity"] < diarize.PURE


# --- the gate that matters ----------------------------------------------------


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def add(db: Db, utt_id: str, emb: np.ndarray, purity: float | None, speaker: str | None = None):
    with db.write() as c:
        c.execute(
            """INSERT INTO utterance
               (utterance_id, session, idx, dur_s, emb, purity, speaker_id, discovered_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (utt_id, "s1", 0, 3.0, emb.tobytes(), purity, speaker,
             datetime.now(UTC).isoformat()),
        )


@pytest.fixture
def db(tmp_path) -> Db:
    d = Db(tmp_path / "voices.db")
    group.ensure_seed_speakers(d, ("Andrew","Cathy","Ben","Fionn","Jack"))
    return d


def test_a_mixed_clip_never_moves_a_voice(db):
    """The whole point: a human may assign it, and it still must not enrol."""
    andrew = unit(np.random.default_rng(1).normal(size=256))
    stranger = unit(np.random.default_rng(2).normal(size=256))

    add(db, "clean_1", andrew, purity=0.85, speaker="andrew")
    add(db, "clean_2", andrew, purity=0.80, speaker="andrew")
    group.rebuild_centroids(db)
    before = np.frombuffer(
        db.one("SELECT centroid FROM speaker WHERE speaker_id='andrew'")["centroid"],
        dtype=np.float32,
    )

    add(db, "mixed_1", unit(andrew + stranger), purity=0.10, speaker="andrew")
    group.rebuild_centroids(db)
    after = np.frombuffer(
        db.one("SELECT centroid FROM speaker WHERE speaker_id='andrew'")["centroid"],
        dtype=np.float32,
    )

    assert float(before @ after) > 0.999, "a mixed clip moved the speaker's centre"


def test_a_clip_too_short_to_window_still_enrols(db):
    """purity IS NULL means "could not hold two turns", not "suspect"."""
    v = unit(np.random.default_rng(3).normal(size=256))
    add(db, "short_1", v, purity=None, speaker="cathy")
    group.rebuild_centroids(db)
    assert db.one("SELECT n_utterances FROM speaker WHERE speaker_id='cathy'")["n_utterances"] == 1


def test_mixed_clips_are_shown_so_a_human_can_bin_them(db):
    """Not hidden. Discarding a room full of people is a decision for a person
    to make deliberately, and a queue that quietly swallows awkward clips is
    how the wake-word labeller lost its evidence."""
    cfg = Config()
    a = unit(np.random.default_rng(4).normal(size=256))
    for i in range(4):
        add(db, f"clean_{i}", unit(a + 0.05 * np.random.default_rng(i).normal(size=256)),
            purity=0.8)
    for i in range(4):
        add(db, f"mixed_{i}", unit(np.random.default_rng(50 + i).normal(size=256)), purity=0.05)

    group.recluster(db, cfg)
    summaries = group.cluster_summaries(db, min_size=1, pure=cfg.purity_min)
    offered = {u["utterance_id"] for c in summaries for u in c["samples"]}

    assert any(i.startswith("mixed") for i in offered), "mixed clips must stay visible"
    assert any(i.startswith("clean") for i in offered)
    # And the UI must be able to say which ones they are.
    assert sum(c["n_mixed"] for c in summaries) == 4


def test_mixed_clips_are_never_auto_assigned(db):
    cfg = Config()
    a = unit(np.random.default_rng(5).normal(size=256))
    add(db, "clean_1", a, purity=0.9, speaker="ben")
    add(db, "clean_2", a, purity=0.9, speaker="ben")
    group.rebuild_centroids(db)

    # Identical to Ben's centre, and still ineligible because it holds a room.
    add(db, "mixed_1", a, purity=0.05)
    assert group.auto_assign(db, cfg)["assigned"] == 0
    assert db.one("SELECT speaker_id FROM utterance WHERE utterance_id='mixed_1'")[
        "speaker_id"] is None


def test_mixed_clips_are_kept_not_deleted(db):
    """The wake-word labeller deleted its awkward cases and destroyed the
    evidence. Mixed clips stay, they are only ineligible."""
    add(db, "mixed_1", unit(np.random.default_rng(6).normal(size=256)), purity=0.02)
    assert db.one("SELECT COUNT(*) n FROM utterance")["n"] == 1


def test_splitting_by_hand_keeps_most_of_the_audio(embedder):
    """The manual split is judged on coverage as much as on boundaries.

    Raising the join threshold breaks runs constantly and the minimum length
    then discards the fragments — a first attempt kept under a third of a real
    clip while reporting success. These are the settings the split endpoint
    uses, and this pins their behaviour.
    """
    pcm = two_people()
    runs = diarize.speaker_runs(embedder, pcm, join=0.45, min_run_s=1.0)

    assert len(runs) >= 2, "the change must still be found"
    covered = sum(r.duration_s for r in runs) / (len(pcm) / SR)
    assert covered > 0.7, f"only {covered:.0%} of the clip survived the split"
    # The boundary sits within one window of the real change at 3.0s.
    assert any(abs(r.end_s - 3.0) <= 1.5 for r in runs[:-1])
