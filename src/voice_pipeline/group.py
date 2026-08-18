"""Grouping, assignment and the gallery.

The loop this implements, per voice:

    utterances arrive  ->  scored against the gallery
                           confident match  -> filed to that speaker, no human
                           confident reject -> left unknown
                           anything between -> queued
    unknown utterances ->  clustered by voice
                           you name a cluster once, every clip in it is filed
    every assignment   ->  rebuilds that speaker's centroid
                           which raises the auto-assign rate next time

So each named voice gets tighter as it is used, and the human's share of the
work falls. A speaker with no assignments yet is simply one the loop has not
started for.

Splitting one speaker across several clusters is expected and harmless — you
tag them all with the same name. Merging two people into one cluster is the
failure that matters, so the clustering threshold is set for purity, not for
tidiness.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .config import Config
from .db import Db
from .diarize import PURE as DEFAULT_PURE
from .embed import centroid, unpack
from .store import VoiceStore

logger = logging.getLogger(__name__)

BACKGROUND_SPEAKER = "background"
OVERLAP_SPEAKER = "overlap"
TV_SPEAKER = "tv"

# Where junk goes. Both are kind="background", so neither ever reaches the
# gallery, and keeping them apart costs nothing while preserving what the clip
# actually was. Overlapping speech is currently discarded rather than solved:
# a window covering two people at once belongs to nobody, and the two slices in
# 563 that did look like a blend scored 0.36-0.43 against their neighbours, far
# under the 0.62 needed to be filed automatically. So it cannot enrol anyone by
# accident; it only needs somewhere to go.
JUNK_BUCKETS = (
    (BACKGROUND_SPEAKER, "Junk"),
    (OVERLAP_SPEAKER, "Overlapping speech"),
    (TV_SPEAKER, "Television"),
)

# No roster in the source. This repository is public, and a list of the people
# in someone's house does not belong in it. Names come from VOICE_SEED_SPEAKERS
# or, more usually, from a person typing one into the UI mid-review.

# What "enrolled" means for a voice: enough speech, spread over enough separate
# occasions that the centroid is not just one room, one mood, one microphone
# position. Below these a speaker still works, it is just early.
ENROL_MIN_UTTERANCES = 20
ENROL_MIN_SECONDS = 60.0
ENROL_MIN_SESSIONS = 3

# Only clips that hold a single voice may define a person. A clip of several
# people has an embedding that points where none of them live, so folding one
# into a centroid drags that voice towards someone else.
#
# This gate is about enrolment only. Mixed clips are still grouped and still
# shown in the review UI, because discarding them is a human's call to make —
# they are junk to be binned deliberately, not something to hide.
#
# `purity IS NULL` means the clip was too short to window, which cannot hold
# two turns and so counts as pure.
def usable_sql(pure: float) -> str:
    """SQL predicate for "this clip is one voice". The threshold is a float
    from config, inlined so it composes with the positional parameters the
    surrounding queries already use."""
    return f"(purity IS NULL OR purity >= {float(pure)})"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "speaker"


# --- sync ---------------------------------------------------------------------


def sync_from_store(db: Db, store: VoiceStore) -> dict:
    """Pull utterance docs and durable assignments from S3 into SQLite.

    SQLite stays disposable: everything here is rebuilt from the bucket.
    """
    known = {r["utterance_id"] for r in db.query("SELECT utterance_id FROM utterance")}
    added = 0
    sessions: dict[str, dict] = {}

    for obj in store.list("utterances/"):
        if not obj.key.endswith(".json"):
            continue
        parts = obj.key.split("/")
        if len(parts) != 3:
            continue
        _, session, fname = parts
        if fname == "_session.json":
            doc = store.get_json(obj.key)
            if doc:
                sessions[session] = doc
            continue
        utt_id = f"{session}_{fname.removesuffix('.json')}"
        if utt_id in known:
            continue
        doc = store.get_json(obj.key)
        if not doc or not doc.get("embedding"):
            continue
        emb = unpack(doc["embedding"])
        with db.write() as c:
            c.execute(
                """INSERT OR IGNORE INTO utterance
                   (utterance_id, session, idx, start_ms, end_ms, dur_s, transcript,
                    captured_at, source, background_session, f0_hz, emb, purity,
                    n_voices, parent_id, start_in_parent_s, clip_key, discovered_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    doc["utterance_id"], doc["session"], doc["idx"], doc.get("start_ms"),
                    doc.get("end_ms"), doc.get("dur_s"), doc.get("transcript", ""),
                    doc.get("captured_at"), doc.get("source", ""),
                    int(bool(doc.get("background_session"))), doc.get("f0_hz"),
                    emb.tobytes(), doc.get("purity"), doc.get("n_voices"),
                    doc.get("parent_id"), doc.get("start_in_parent_s"),
                    doc.get("clip_key") or f"utterances/{doc['session']}/{doc['idx']:04d}.wav",
                    _now(),
                ),
            )
        added += 1

    for session, doc in sessions.items():
        with db.write() as c:
            c.execute(
                """INSERT INTO voice_session
                   (session, captured_at, audio_s, n_kept, duty, mean_utt_s, background,
                    discovered_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(session) DO UPDATE SET
                     captured_at=excluded.captured_at, audio_s=excluded.audio_s,
                     n_kept=excluded.n_kept, duty=excluded.duty,
                     mean_utt_s=excluded.mean_utt_s, background=excluded.background""",
                (
                    session, doc.get("captured_at"), doc.get("audio_s", 0.0),
                    doc.get("n_kept", 0), doc.get("duty", 0.0), doc.get("mean_utt_s", 0.0),
                    int(bool(doc.get("background"))), _now(),
                ),
            )

    restored = restore_assignments(db, store)
    flags = restore_flags(db, store)
    return {
        "utterances_added": added,
        "sessions": len(sessions),
        "assignments_restored": restored,
        "flags_restored": flags,
    }


def restore_flags(db: Db, store: VoiceStore) -> int:
    """Replay "come back to this" marks from S3."""
    n = 0
    for doc in store.list_flags():
        utt_id = doc.get("utterance_id")
        if not utt_id:
            continue
        with db.write() as c:
            c.execute(
                "UPDATE utterance SET flagged=?, flag_note=? WHERE utterance_id=?",
                (int(bool(doc.get("flagged"))), doc.get("note"), utt_id),
            )
        n += 1
    return n


def restore_assignments(db: Db, store: VoiceStore) -> int:
    """Replay durable assignments from the store onto the local rows.

    A rebuilt database has no speakers in it, so any voice named in the record
    is created here before its clips are attached. Without that the replay hits
    a foreign key and every human decision is silently lost on a rebuild —
    which would make the claim that this database is disposable false.

    Older records carry only the id, so the name is reconstructed from it and
    can be corrected in the UI; records written from now on carry the name.
    """
    n = 0
    for doc in store.list_assignments():
        utt_id, sid = doc.get("utterance_id"), doc.get("speaker_id")
        if not utt_id or not sid:
            continue
        if db.one("SELECT 1 FROM speaker WHERE speaker_id=?", (sid,)) is None:
            known = dict(JUNK_BUCKETS)
            create_speaker(
                db,
                doc.get("speaker_name") or known.get(sid) or sid.replace("-", " ").title(),
                kind="background" if sid in known else "person",
                speaker_id=sid,
                quiet=True,
            )
        row = db.one("SELECT speaker_id FROM utterance WHERE utterance_id=?", (utt_id,))
        if row is None or row["speaker_id"] == sid:
            continue
        with db.write() as c:
            c.execute(
                "UPDATE utterance SET speaker_id=?, assign_source=?, assign_score=? "
                "WHERE utterance_id=?",
                (sid, doc.get("source", "human"), doc.get("score"), utt_id),
            )
        n += 1
    return n


# --- speakers -----------------------------------------------------------------


def ensure_seed_speakers(db: Db, roster: tuple[str, ...] = ()) -> None:
    """Create any seeded people and the junk buckets, once.

    Bucket names are kept in step with JUNK_BUCKETS on every start. The id is
    what every stored decision refers to, so renaming one is a label change and
    never touches a filed clip.
    """
    for name in roster:
        create_speaker(db, name, kind="person", quiet=True)
    for sid, name in JUNK_BUCKETS:
        create_speaker(db, name, kind="background", speaker_id=sid, quiet=True)
        with db.write() as c:
            c.execute(
                "UPDATE speaker SET name=?, kind='background' WHERE speaker_id=? AND name<>?",
                (name, sid, name),
            )


def create_speaker(
    db: Db, name: str, kind: str = "person", speaker_id: str | None = None, quiet: bool = False
) -> str:
    sid = speaker_id or slugify(name)
    existing = db.one("SELECT speaker_id FROM speaker WHERE speaker_id=?", (sid,))
    if existing:
        if not quiet:
            logger.info("speaker %s already exists", sid)
        return sid
    with db.write() as c:
        c.execute(
            "INSERT INTO speaker (speaker_id, name, kind, created_at, updated_at) "
            "VALUES (?,?,?,?,?)",
            (sid, name.strip(), kind, _now(), _now()),
        )
    return sid


def load_gallery(db: Db) -> tuple[list[str], np.ndarray]:
    """-> (speaker ids, centroid matrix). Only speakers with any assignment."""
    rows = db.query(
        "SELECT speaker_id, centroid FROM speaker WHERE centroid IS NOT NULL ORDER BY speaker_id"
    )
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)
    ids = [r["speaker_id"] for r in rows]
    mat = np.stack([np.frombuffer(r["centroid"], dtype=np.float32) for r in rows])
    return ids, mat


def rebuild_centroids(db: Db, pure: float = DEFAULT_PURE) -> int:
    """Recompute every speaker's centroid from its single-voice clips.

    A clip holding several people is excluded even when a human assigned it:
    the human is right about who is in it, and still wrong to average them.
    """
    n = 0
    for sp in db.query("SELECT speaker_id FROM speaker"):
        sid = sp["speaker_id"]
        rows = db.query(
            "SELECT emb, dur_s FROM utterance WHERE speaker_id=? AND emb IS NOT NULL "
            f"AND {usable_sql(pure)}", (sid,)
        )
        if not rows:
            with db.write() as c:
                c.execute(
                    "UPDATE speaker SET centroid=NULL, n_utterances=0, seconds=0, updated_at=? "
                    "WHERE speaker_id=?",
                    (_now(), sid),
                )
            continue
        X = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
        cen = centroid(X)
        secs = float(sum(r["dur_s"] or 0 for r in rows))
        with db.write() as c:
            c.execute(
                "UPDATE speaker SET centroid=?, n_utterances=?, seconds=?, updated_at=? "
                "WHERE speaker_id=?",
                (cen.tobytes(), len(rows), secs, _now(), sid),
            )
        n += 1
    return n


# --- assignment ---------------------------------------------------------------


def assign_utterances(
    db: Db, store: VoiceStore, utterance_ids: list[str], speaker_id: str, reviewer: str
) -> int:
    """File utterances to a speaker and write the durable record to S3."""
    sp = db.one("SELECT speaker_id, name FROM speaker WHERE speaker_id=?", (speaker_id,))
    if sp is None:
        raise ValueError(f"unknown speaker {speaker_id!r}")
    sp_name = sp["name"]

    n = 0
    for utt_id in utterance_ids:
        with db.write() as c:
            c.execute(
                "UPDATE utterance SET speaker_id=?, assign_source='human', assign_score=NULL "
                "WHERE utterance_id=?",
                (speaker_id, utt_id),
            )
        store.put_json(
            f"assignments/{utt_id}.json",
            {
                "utterance_id": utt_id,
                "speaker_id": speaker_id,
                # Carried so a rebuilt database can recreate the voice exactly,
                # rather than reconstructing a name from the id.
                "speaker_name": sp_name,
                "source": "human",
                "reviewer": reviewer,
                "decided_at": _now(),
            },
        )
        n += 1

    rebuild_centroids(db)
    return n


def load_junk(db: Db, limit: int = 4000) -> tuple[list[str], np.ndarray]:
    """Every clip binned as junk, as individual vectors.

    Junk is heterogeneous by nature — a television is many voices — so it is
    matched against its members rather than an average of them.
    """
    rows = db.query(
        "SELECT u.speaker_id, u.emb FROM utterance u JOIN speaker s USING(speaker_id) "
        "WHERE s.kind='background' AND u.emb IS NOT NULL LIMIT ?",
        (limit,),
    )
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)
    return (
        [r["speaker_id"] for r in rows],
        np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows]),
    )


def auto_assign_until_settled(db: Db, cfg: Config, max_passes: int = 8) -> dict:
    """Keep placing clips until a pass places nothing new.

    Assignment is a cascade: every clip filed makes the voice it joined a little
    sharper, which lets the next pass place clips the previous one could not.
    Running it once is what a live service does between arrivals, but a rebuild
    has the whole history at hand and must run it out, or it reproduces a
    fraction of the state the record actually implies.
    """
    total, binned, passes = 0, 0, 0
    for _ in range(max_passes):
        r = auto_assign(db, cfg)
        passes += 1
        got = int(r.get("assigned", 0)) + int(r.get("binned_as_junk", 0))
        total += int(r.get("assigned", 0))
        binned += int(r.get("binned_as_junk", 0))
        if got == 0:
            break
    return {"assigned": total, "binned_as_junk": binned, "passes": passes}


def auto_assign(db: Db, cfg: Config) -> dict:
    """Score every unassigned utterance against the gallery.

    Confident and unambiguous -> filed automatically. Everything else is left
    for clustering and a human. The margin test matters more than the absolute
    score: two family members can both score well, and picking the higher of
    two close matches is how a voice silently gets attributed to a sibling.
    """
    ids, gallery = load_gallery(db)
    # Disabled by default: see Config.junk_nn for why a junk pile cannot be
    # used to reject audio safely.
    junk_ids, junk_vecs = load_junk(db) if cfg.junk_nn > 0 else ([], np.zeros((0, 0), np.float32))
    people = [i for i, sid in enumerate(ids)
              if (db.one("SELECT kind FROM speaker WHERE speaker_id=?", (sid,)) or {})["kind"]
              == "person"]
    if not ids and not len(junk_ids):
        return {"assigned": 0, "reason": "gallery empty"}

    rows = db.query(
        "SELECT utterance_id, emb FROM utterance WHERE speaker_id IS NULL "
        f"AND emb IS NOT NULL AND {usable_sql(cfg.purity_min)}"
    )
    if not rows:
        return {"assigned": 0, "considered": 0}

    X = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
    sims = X @ gallery.T if len(ids) else np.zeros((len(rows), 0), dtype=np.float32)
    junk_sims = X @ junk_vecs.T if len(junk_ids) else np.zeros((len(rows), 0), dtype=np.float32)

    assigned = binned = 0
    for i, r in enumerate(rows):
        # Junk first. A television can score respectably against a person, and
        # filing it as one is the mistake that costs a real voice.
        if junk_sims.shape[1]:
            j = int(np.argmax(junk_sims[i]))
            if float(junk_sims[i][j]) >= cfg.junk_nn:
                _file(db, r["utterance_id"], junk_ids[j], float(junk_sims[i][j]))
                binned += 1
                continue

        if not people:
            continue
        s = sims[i][people]
        order = np.argsort(s)[::-1]
        best = float(s[order[0]])
        second = float(s[order[1]]) if len(order) > 1 else -1.0
        if best < cfg.assign_hi or (best - second) < cfg.assign_margin:
            continue
        _file(db, r["utterance_id"], ids[people[order[0]]], best)
        assigned += 1

    if assigned or binned:
        rebuild_centroids(db)
    return {"assigned": assigned, "binned_as_junk": binned, "considered": len(rows)}


def _file(db: Db, utterance_id: str, speaker_id: str, score: float) -> None:
    with db.write() as c:
        c.execute(
            "UPDATE utterance SET speaker_id=?, assign_source='auto', assign_score=? "
            "WHERE utterance_id=?",
            (speaker_id, score, utterance_id),
        )


# --- clustering ---------------------------------------------------------------


def recluster(db: Db, cfg: Config) -> dict:
    """Group the still-unknown utterances by voice."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    rows = db.query(
        "SELECT utterance_id, emb FROM utterance WHERE speaker_id IS NULL AND emb IS NOT NULL"
    )
    with db.write() as c:
        c.execute("UPDATE utterance SET cluster_id=NULL WHERE speaker_id IS NULL")

    if len(rows) < 2:
        return {"clusters": 0, "utterances": len(rows)}

    X = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
    d = np.clip(1.0 - X @ X.T, 0.0, None)
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    labels = fcluster(Z, t=cfg.cluster_distance, criterion="distance")

    with db.write() as c:
        for r, lab in zip(rows, labels, strict=True):
            c.execute(
                "UPDATE utterance SET cluster_id=? WHERE utterance_id=?",
                (int(lab), r["utterance_id"]),
            )
    return {"clusters": len(set(labels)), "utterances": len(rows)}


def flagged_queue(db: Db, limit: int = 200) -> list[dict]:
    """Clips set aside with "come back to this", oldest flag first."""
    rows = db.query(
        """SELECT u.utterance_id, u.session, u.idx, u.dur_s, u.transcript, u.f0_hz,
                  u.cluster_id, u.parent_id, u.start_in_parent_s, u.purity,
                  u.background_session, u.captured_at, u.flag_note,
                  p.transcript parent_transcript
           FROM utterance u
           LEFT JOIN utterance p ON p.utterance_id = u.parent_id
           WHERE u.flagged = 1 AND u.speaker_id IS NULL
           ORDER BY u.dur_s DESC LIMIT ?""",
        (limit,),
    )
    return [
        {
            "utterance_id": r["utterance_id"],
            "session": r["session"],
            "idx": r["idx"],
            "dur_s": r["dur_s"],
            "transcript": r["transcript"] or "",
            "parent_transcript": r["parent_transcript"] or "",
            "f0_hz": r["f0_hz"],
            "cluster_id": r["cluster_id"],
            "parent_id": r["parent_id"],
            "start_in_parent_s": r["start_in_parent_s"],
            "purity": r["purity"],
            "mixed": bool(r["purity"] is not None and r["purity"] < DEFAULT_PURE),
            "background_session": r["background_session"],
            "captured_at": r["captured_at"],
            "flag_note": r["flag_note"],
            "flagged": True,
            "suggestion": None,
            "suggestion_name": None,
            "suggestion_kind": None,
            "suggestion_score": None,
        }
        for r in rows
    ]


def set_flag(db: Db, store: VoiceStore, utterance_id: str, flagged: bool,
             reviewer: str, note: str | None = None) -> None:
    with db.write() as c:
        c.execute(
            "UPDATE utterance SET flagged=?, flag_note=? WHERE utterance_id=?",
            (int(flagged), note, utterance_id),
        )
    store.put_json(
        f"flags/{utterance_id}.json",
        {
            "utterance_id": utterance_id,
            "flagged": bool(flagged),
            "note": note,
            "reviewer": reviewer,
            "decided_at": _now(),
        },
    )


def audit_queue(db: Db, limit: int = 200, speaker_id: str | None = None) -> list[dict]:
    """Clips the machine filed by itself, shakiest first.

    Auto-assignment is measured to be safe — zero wrong attributions across 248
    leave-one-out trials — but a measurement is not the same as the person
    whose family it is being able to check. This is the queue for checking:
    lowest confidence first, because if the gates are ever wrong that is where
    it shows.
    """
    names = {r["speaker_id"]: r["name"] for r in db.query("SELECT speaker_id, name FROM speaker")}
    kinds = {r["speaker_id"]: r["kind"] for r in db.query("SELECT speaker_id, kind FROM speaker")}
    rows = db.query(
        """SELECT utterance_id, session, idx, dur_s, transcript, f0_hz, cluster_id,
                  parent_id, start_in_parent_s, purity, background_session, captured_at,
                  speaker_id, assign_score
           FROM utterance
           WHERE assign_source='auto' AND (? IS NULL OR speaker_id = ?)
           ORDER BY assign_score ASC LIMIT ?""",
        (speaker_id, speaker_id, limit),
    )
    return [
        {
            "utterance_id": r["utterance_id"],
            "session": r["session"],
            "idx": r["idx"],
            "dur_s": r["dur_s"],
            "transcript": r["transcript"] or "",
            "f0_hz": r["f0_hz"],
            "cluster_id": r["cluster_id"],
            "parent_id": r["parent_id"],
            "start_in_parent_s": r["start_in_parent_s"],
            "purity": r["purity"],
            "mixed": bool(r["purity"] is not None and r["purity"] < DEFAULT_PURE),
            "background_session": r["background_session"],
            "captured_at": r["captured_at"],
            # The machine's attribution, presented as a claim to be checked.
            "suggestion": r["speaker_id"],
            "suggestion_name": names.get(r["speaker_id"]),
            "suggestion_kind": kinds.get(r["speaker_id"]),
            "suggestion_score": round(r["assign_score"], 3) if r["assign_score"] else None,
            "filed_by_machine": True,
        }
        for r in rows
    ]


def review_queue(
    db: Db, limit: int = 200, session: str | None = None, min_dur: float = 0.0,
) -> list[dict]:
    """Unrated clips, one at a time, easiest first.

    Ordered by how confidently the gallery already guesses, so a reviewer
    spends the first minutes pressing Enter on clips it nearly knows and only
    then meets the genuinely unfamiliar ones. Every clip appears — including
    the 70% that sit alone in a group of one and never reach a group list.
    """
    ids, gallery = load_gallery(db)
    kinds = {r["speaker_id"]: r["kind"] for r in db.query("SELECT speaker_id, kind FROM speaker")}
    names = {r["speaker_id"]: r["name"] for r in db.query("SELECT speaker_id, name FROM speaker")}

    rows = db.query(
        """SELECT u.utterance_id, u.session, u.idx, u.dur_s, u.transcript, u.f0_hz, u.emb,
                  u.cluster_id, u.parent_id, u.start_in_parent_s, u.purity,
                  u.background_session, u.captured_at,
                  p.transcript parent_transcript
           FROM utterance u
           LEFT JOIN utterance p ON p.utterance_id = u.parent_id
           WHERE u.speaker_id IS NULL AND u.emb IS NOT NULL AND u.flagged = 0
             AND (? IS NULL OR u.session = ?) AND u.dur_s >= ?
             -- A clip whose single-voice pieces were cut out of it is already
             -- represented by them; offering both is the same audio twice.
             AND NOT EXISTS (
               SELECT 1 FROM utterance k
               WHERE k.parent_id = u.utterance_id AND k.speaker_id IS NULL
             )
           ORDER BY u.dur_s DESC LIMIT ?""",
        (session, session, min_dur, max(limit * 4, 400)),
    )

    out = []
    for r in rows:
        v = np.frombuffer(r["emb"], dtype=np.float32)
        guess, score = None, None
        if len(ids):
            sims = gallery @ v
            j = int(np.argmax(sims))
            guess, score = ids[j], float(sims[j])
        out.append(
            {
                "utterance_id": r["utterance_id"],
                "session": r["session"],
                "idx": r["idx"],
                "dur_s": r["dur_s"],
                "transcript": r["transcript"] or "",
                # A slice has no words of its own — it is one voice cut out of
                # a longer clip — so it carries the parent's transcript for
                # context. Without it every slice looks identical on screen.
                "parent_transcript": r["parent_transcript"] or "",
                "f0_hz": r["f0_hz"],
                "cluster_id": r["cluster_id"],
                "parent_id": r["parent_id"],
                "start_in_parent_s": r["start_in_parent_s"],
                "purity": r["purity"],
                "mixed": bool(r["purity"] is not None and r["purity"] < DEFAULT_PURE),
                "background_session": r["background_session"],
                "captured_at": r["captured_at"],
                "suggestion": guess,
                "suggestion_name": names.get(guess) if guess else None,
                "suggestion_kind": kinds.get(guess) if guess else None,
                "suggestion_score": round(score, 3) if score is not None else None,
            }
        )

    # Best guess first: the run of easy confirmations comes before the puzzles.
    out.sort(key=lambda d: -(d["suggestion_score"] or 0))
    return out[:limit]


def pending_sessions(db: Db) -> list[dict]:
    """Conversations with work left in them, busiest first.

    The leftovers are not spread evenly: after auto-assignment 44% of what
    remained came from a single 26-minute family conversation. Working a
    session at a time beats working a flat list, because one conversation is
    one room of people and the ear stays calibrated to it.
    """
    rows = db.query(
        """SELECT u.session, COUNT(*) n, COALESCE(SUM(u.dur_s),0) secs,
                  COUNT(DISTINCT u.cluster_id) groups,
                  MAX(u.background_session) background,
                  MIN(u.captured_at) captured_at
           FROM utterance u
           WHERE u.speaker_id IS NULL
           GROUP BY u.session ORDER BY n DESC LIMIT 40"""
    )
    out = []
    for r in rows:
        sess = db.one(
            "SELECT duty, mean_utt_s, audio_s FROM voice_session WHERE session=?", (r["session"],)
        )
        out.append(
            {
                "session": r["session"],
                "unknown": r["n"],
                "seconds": round(r["secs"], 1),
                "groups": r["groups"],
                "background": bool(r["background"]),
                "captured_at": r["captured_at"],
                "duty": sess["duty"] if sess else None,
                "mean_utt_s": sess["mean_utt_s"] if sess else None,
            }
        )
    return out


def unknown_in_session(db: Db, session: str) -> list[str]:
    return [
        r["utterance_id"]
        for r in db.query(
            "SELECT utterance_id FROM utterance WHERE session=? AND speaker_id IS NULL",
            (session,),
        )
    ]


def cluster_summaries(
    db: Db,
    min_size: int = 2,
    pure: float = DEFAULT_PURE,
    hi: float = 0.5,
    only: str = "all",
    session: str | None = None,
) -> list[dict]:
    """Groups awaiting a name, with what a human needs to judge.

    Ordered so the useful work is at the top. A group the gallery already
    recognises is a known voice fragmenting again — worth confirming, but it is
    not new information. A group that resembles nobody enrolled is either a
    person with no name yet or one of the thin voices needing clips, and that
    is where a human's time actually buys something.

    `only`: "all", "new" (resembles nobody enrolled), or "known".
    """
    rows = db.query(
        f"""SELECT cluster_id, COUNT(*) n, SUM(dur_s) secs,
                  COUNT(DISTINCT session) sessions,
                  COUNT(DISTINCT substr(session,1,8)) days,
                  AVG(f0_hz) f0, MAX(background_session) bg,
                  MIN(purity) worst_purity,
                  SUM(CASE WHEN parent_id IS NOT NULL THEN 1 ELSE 0 END) slices,
                  SUM(CASE WHEN purity IS NOT NULL AND purity < {pure} THEN 1 ELSE 0 END) mixed
           FROM utterance
           WHERE speaker_id IS NULL AND cluster_id IS NOT NULL
             AND (? IS NULL OR session = ?)
           GROUP BY cluster_id HAVING n >= ?
           ORDER BY n DESC""",
        (session, session, min_size),
    )
    ids, gallery = load_gallery(db)
    kinds = {r["speaker_id"]: r["kind"] for r in db.query("SELECT speaker_id, kind FROM speaker")}
    out = []
    for r in rows:
        cid = r["cluster_id"]
        members = db.query(
            f"""SELECT utterance_id, dur_s, transcript, f0_hz, session, parent_id,
                      start_in_parent_s,
                      (purity IS NOT NULL AND purity < {pure}) mixed
               FROM utterance WHERE cluster_id=? AND speaker_id IS NULL
                 AND (? IS NULL OR session = ?)
               ORDER BY dur_s DESC LIMIT 8""",
            (cid, session, session),
        )
        emb_rows = db.query(
            "SELECT emb FROM utterance WHERE cluster_id=? AND speaker_id IS NULL", (cid,)
        )
        X = np.stack([np.frombuffer(e["emb"], dtype=np.float32) for e in emb_rows])
        cen = centroid(X)
        cohesion = float((X @ cen).mean())

        suggestion, suggestion_score = None, None
        if len(ids):
            sims = gallery @ cen
            j = int(np.argmax(sims))
            suggestion, suggestion_score = ids[j], float(sims[j])
        # "Recognised" means the gallery would place it on its own. Junk buckets
        # do not count: matching the television does not make a voice known.
        recognised = bool(
            suggestion
            and suggestion_score is not None
            and suggestion_score >= hi
            and kinds.get(suggestion) == "person"
        )
        if only == "new" and recognised:
            continue
        if only == "known" and not recognised:
            continue

        out.append(
            {
                "cluster_id": cid,
                "n": r["n"],
                "seconds": round(r["secs"] or 0, 1),
                "sessions": r["sessions"],
                "days": r["days"],
                "f0_hz": round(r["f0"], 1) if r["f0"] else None,
                "background_session": bool(r["bg"]),
                "worst_purity": r["worst_purity"],
                "n_slices": r["slices"],
                # Clips in this group that hold more than one voice. They are
                # shown so a human can bin them, and can never define a person.
                "n_mixed": r["mixed"],
                "cohesion": round(cohesion, 3),
                "suggestion": suggestion,
                "suggestion_score": round(suggestion_score, 3) if suggestion_score else None,
                "recognised": recognised,
                "samples": [dict(m) for m in members],
            }
        )
    # Unrecognised first, then by size: the top of the list is always a voice
    # nobody has named.
    out.sort(key=lambda c: (c["recognised"], -c["n"]))
    return out


# --- the flywheel view --------------------------------------------------------


def speaker_stats(db: Db, pure: float = DEFAULT_PURE) -> list[dict]:
    """Per-voice enrolment health. This is the flywheel, made visible."""
    ids, gallery = load_gallery(db)
    idx = {s: i for i, s in enumerate(ids)}
    usable = usable_sql(pure)
    out = []

    for sp in db.query("SELECT * FROM speaker ORDER BY kind, name"):
        sid = sp["speaker_id"]
        agg = db.one(
            f"""SELECT COUNT(*) n, COALESCE(SUM(dur_s),0) secs,
                      COUNT(DISTINCT session) sessions,
                      COUNT(DISTINCT substr(session,1,8)) days,
                      SUM(CASE WHEN assign_source='auto' THEN 1 ELSE 0 END) auto_n,
                      AVG(f0_hz) f0,
                      SUM(CASE WHEN {usable} THEN 1 ELSE 0 END) usable_n
               FROM utterance WHERE speaker_id=?""",
            (sid,),
        )
        n, secs = agg["n"], float(agg["secs"] or 0)

        cohesion = None
        nearest, nearest_sim = None, None
        if sid in idx:
            rows = db.query("SELECT emb FROM utterance WHERE speaker_id=?", (sid,))
            if rows:
                X = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
                cohesion = round(float((X @ gallery[idx[sid]]).mean()), 3)
            if len(ids) > 1:
                sims = gallery @ gallery[idx[sid]]
                sims[idx[sid]] = -1.0
                j = int(np.argmax(sims))
                nearest, nearest_sim = ids[j], round(float(sims[j]), 3)

        enrolled = (
            n >= ENROL_MIN_UTTERANCES
            and secs >= ENROL_MIN_SECONDS
            and agg["sessions"] >= ENROL_MIN_SESSIONS
        )
        progress = min(
            1.0,
            min(
                n / ENROL_MIN_UTTERANCES,
                secs / ENROL_MIN_SECONDS,
                agg["sessions"] / ENROL_MIN_SESSIONS,
            ),
        ) if n else 0.0

        out.append(
            {
                "speaker_id": sid,
                "name": sp["name"],
                "kind": sp["kind"],
                "n_utterances": n,
                # Clips holding more than one voice stay assigned but never
                # define the person, so the two counts differ and should say so.
                "n_enrolling": agg["usable_n"] or 0,
                "seconds": round(secs, 1),
                "sessions": agg["sessions"],
                "days": agg["days"],
                "auto_share": round(agg["auto_n"] / n, 3) if n else None,
                "f0_hz": round(agg["f0"], 1) if agg["f0"] else None,
                "cohesion": cohesion,
                "nearest_speaker": nearest,
                "nearest_similarity": nearest_sim,
                "enrolled": bool(enrolled),
                "progress": round(progress, 2),
                "needs": _needs(n, secs, agg["sessions"]),
            }
        )
    return out


def _needs(n: int, secs: float, sessions: int) -> list[str]:
    out = []
    if n < ENROL_MIN_UTTERANCES:
        out.append(f"{ENROL_MIN_UTTERANCES - n} more clips")
    if secs < ENROL_MIN_SECONDS:
        out.append(f"{int(ENROL_MIN_SECONDS - secs)}s more speech")
    if sessions < ENROL_MIN_SESSIONS:
        out.append(f"{ENROL_MIN_SESSIONS - sessions} more separate conversations")
    return out


# --- gallery ------------------------------------------------------------------


def build_gallery(db: Db, store: VoiceStore, cfg: Config) -> dict:
    """Write the runtime gallery: what identifies a voice in production."""
    rebuild_centroids(db)
    rev = int(db.get_meta("voice_gallery_rev", 0)) + 1

    speakers: list[dict[str, Any]] = []
    for sp in db.query(
        "SELECT * FROM speaker WHERE centroid IS NOT NULL AND kind='person' ORDER BY name"
    ):
        speakers.append(
            {
                "speaker_id": sp["speaker_id"],
                "name": sp["name"],
                "n_utterances": sp["n_utterances"],
                "seconds": round(sp["seconds"], 1),
                "centroid": np.frombuffer(sp["centroid"], dtype=np.float32).tolist(),
            }
        )

    doc = {
        "rev": rev,
        "built_at": _now(),
        "model": cfg.speaker_model_path.name,
        "dim": 256,
        "assign_hi": cfg.assign_hi,
        "assign_margin": cfg.assign_margin,
        "speakers": speakers,
    }
    store.put_json("gallery/latest.json", doc)
    store.put_json(f"gallery/rev-{rev:05d}.json", doc)
    db.set_meta("voice_gallery_rev", rev)
    logger.info("gallery rev %d written: %d speakers", rev, len(speakers))
    return {"rev": rev, "speakers": len(speakers)}
