"""HTTP surface.

Two tiers of access. Read-only status is open, because the morning digest has
to be callable by anything on the LAN. Everything that changes state or costs
real work needs the API key — and if no key is configured those routes refuse
rather than fall open, since a service with authentication accidentally
disabled is worse than one that will not serve.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import wave
from datetime import UTC, datetime
from typing import Any

import numpy as np
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
)

from . import diarize, group
from .auth import require_api_key
from .config import get_config
from .db import Db
from .embed import get_embedder
from .extract import wav_bytes
from .pitch import f0_median
from .store import VoiceStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/voices", tags=["voices"])

cfg = get_config()
_db: Db | None = None
_store: VoiceStore | None = None
_seeded = False

# Small LRU of clip bytes: the review UI replays the same handful constantly.
_clip_cache: dict[str, bytes] = {}
_CLIP_CACHE_MAX = 64

_job: dict[str, Any] = {"state": "idle", "step": "", "result": None, "error": None}
_job_lock = threading.Lock()


def bind(db: Db) -> None:
    """Called once from main.py so the router shares the app's database."""
    global _db, _store, _seeded
    _db = db
    _store = VoiceStore(cfg)
    if not _seeded:
        group.ensure_seed_speakers(db, cfg.seed_speakers)
        _seeded = True


def db() -> Db:
    if _db is None:
        raise HTTPException(503, "voices not initialised")
    return _db


def store() -> VoiceStore:
    if _store is None:
        raise HTTPException(503, "voices not initialised")
    return _store


# --- overview -----------------------------------------------------------------


@router.get("/overview")
def overview() -> dict:
    d = db()
    totals = d.one(
        """SELECT COUNT(*) total,
                  SUM(CASE WHEN speaker_id IS NULL THEN 1 ELSE 0 END) unknown,
                  SUM(CASE WHEN assign_source='auto' THEN 1 ELSE 0 END) auto,
                  SUM(CASE WHEN assign_source='human' THEN 1 ELSE 0 END) human,
                  COALESCE(SUM(dur_s),0) seconds,
                  COUNT(DISTINCT session) sessions,
                  SUM(CASE WHEN purity IS NOT NULL AND purity < ? THEN 1 ELSE 0 END) mixed,
                  SUM(CASE WHEN parent_id IS NOT NULL THEN 1 ELSE 0 END) slices,
                  SUM(CASE WHEN flagged=1 AND speaker_id IS NULL THEN 1 ELSE 0 END) flagged
           FROM utterance""",
        (cfg.purity_min,)
    )
    clusters = d.one(
        """SELECT COUNT(DISTINCT cluster_id) n FROM utterance
           WHERE speaker_id IS NULL AND cluster_id IS NOT NULL"""
    )
    named = (totals["auto"] or 0) + (totals["human"] or 0)
    return {
        "speakers": group.speaker_stats(d),
        "totals": {
            "utterances": totals["total"] or 0,
            "unknown": totals["unknown"] or 0,
            "auto_assigned": totals["auto"] or 0,
            "human_assigned": totals["human"] or 0,
            "seconds": round(totals["seconds"] or 0, 1),
            "sessions": totals["sessions"] or 0,
            "clusters_pending": clusters["n"] or 0,
            # Clips holding more than one voice. Kept as evidence, never
            # enrolled, and salvaged as the single-voice slices counted below.
            "mixed": totals["mixed"] or 0,
            "slices": totals["slices"] or 0,
            "flagged": totals["flagged"] or 0,
            # What is actually left to name: set-aside clips are not work in
            # front of you until you go back to them.
            "to_review": (totals["unknown"] or 0) - (totals["flagged"] or 0),
            # The flywheel in one number: the share of filed clips that cost no
            # human time. It should climb as the gallery fills out.
            "auto_share": round((totals["auto"] or 0) / named, 3) if named else None,
        },
        "gallery_rev": d.get_meta("voice_gallery_rev", 0),
        "job": dict(_job),
        "thresholds": {
            "assign_hi": cfg.assign_hi,
            "assign_margin": cfg.assign_margin,
            "cluster_distance": cfg.cluster_distance,
        },
    }


# --- ingest and grouping ------------------------------------------------------


def _run_sync(recluster: bool = True) -> None:
    d, s = db(), store()
    try:
        with _job_lock:
            _job.update(state="running", step="sync", result=None, error=None)
        synced = group.sync_from_store(d, s)

        with _job_lock:
            _job["step"] = "auto-assign"
        assigned = group.auto_assign(d, cfg)

        clustered = {"clusters": 0}
        if recluster:
            with _job_lock:
                _job["step"] = "cluster"
            clustered = group.recluster(d, cfg)

        with _job_lock:
            _job.update(
                state="idle",
                step="",
                result={**synced, **assigned, **clustered},
            )
    except Exception as e:  # surface it; a silent failure reads as "no new data"
        logger.exception("voices sync failed")
        with _job_lock:
            _job.update(state="idle", step="", error=str(e))


@router.post("/sync", dependencies=[Depends(require_api_key)])
def sync(background: BackgroundTasks, recluster: bool = Query(True)) -> dict:
    """Pull new utterances from S3, auto-assign what the gallery can place,
    then cluster whatever is left."""
    with _job_lock:
        if _job["state"] == "running":
            return {"state": "running", "step": _job["step"]}
    background.add_task(_run_sync, recluster)
    return {"state": "started"}


@router.get("/status")
def status() -> dict:
    with _job_lock:
        return dict(_job)


@router.post("/recluster", dependencies=[Depends(require_api_key)])
def do_recluster() -> dict:
    return group.recluster(db(), cfg)


def _run_reindex() -> None:
    d, s = db(), store()
    try:
        with _job_lock:
            _job.update(state="running", step="reindex", result=None, error=None)
        with d.write() as c:
            c.execute("DELETE FROM utterance")
            c.execute("DELETE FROM voice_session")
        _clip_cache.clear()
        synced = group.sync_from_store(d, s)
        # A rebuild has the whole history, so run the cascade out rather than
        # taking the single pass a live service does between arrivals.
        assigned = group.auto_assign_until_settled(d, cfg)
        clustered = group.recluster(d, cfg)
        with _job_lock:
            _job.update(state="idle", step="", result={**synced, **assigned, **clustered})
    except Exception as e:
        logger.exception("voices reindex failed")
        with _job_lock:
            _job.update(state="idle", step="", error=str(e))


def _run_import(limit: int, force: bool) -> None:
    from .embed import SpeakerEmbedder
    from .extract import ingest_session

    d, st = db(), store()
    try:
        with _job_lock:
            _job.update(state="running", step="import", result=None, error=None)
        files = sorted(cfg.voice_log_dir.glob("*.jsonl"))
        if limit:
            files = files[-limit:]
        embedder = SpeakerEmbedder(cfg.speaker_model_path)
        kept = skipped = failed = 0
        for f in files:
            try:
                r = ingest_session(f, st, embedder, force=force)
            except Exception as e:  # one bad session must not stop the run
                logger.warning("import %s: %s", f.name, e)
                failed += 1
                continue
            if r.skipped:
                skipped += 1
            else:
                kept += len(r.utterances)
        synced = group.sync_from_store(d, st)
        assigned = group.auto_assign(d, cfg)
        group.recluster(d, cfg)
        with _job_lock:
            _job.update(
                state="idle", step="",
                result={"sessions": len(files), "utterances": kept, "skipped": skipped,
                        "failed": failed, **synced, **assigned},
            )
    except Exception as e:
        logger.exception("voices import failed")
        with _job_lock:
            _job.update(state="idle", step="", error=str(e))


@router.post("/import", dependencies=[Depends(require_api_key)])
def import_logs(
    background: BackgroundTasks,
    limit: int = Query(0, ge=0, description="only the newest N logs; 0 = all"),
    force: bool = Query(False, description="re-analyse sessions already in the bucket"),
) -> dict:
    """Rebuild utterances from the realtime gateway's session logs.

    This only works where the logs are mounted. In the deployed office pod they
    are not — the logs live on the Synology, and this namespace's egress is
    deliberately limited to the store and the transcriber — so the scheduled
    importer runs on attic instead, next to the files. The endpoint exists so
    the import is callable wherever it can run, and says plainly where it
    cannot rather than failing obscurely.
    """
    if not cfg.voice_log_dir.is_dir():
        raise HTTPException(
            503,
            f"{cfg.voice_log_dir} is not readable from here. The scheduled importer "
            "runs on attic where the gateway logs live: "
            "kubectl --context=attic -n voice-ingest create job "
            "--from=cronjob/voice-ingest manual-$(date +%s)",
        )
    with _job_lock:
        if _job["state"] == "running":
            return {"state": "running", "step": _job["step"]}
    background.add_task(_run_import, limit, force)
    return {"state": "started", "log_dir": str(cfg.voice_log_dir)}


@router.get("/import/status")
def import_status() -> dict:
    """Whether the import is reachable from here, and how fresh the data is."""
    d = db()
    newest = d.one("SELECT MAX(session) s, COUNT(DISTINCT session) n FROM utterance")
    age_h = None
    if newest and newest["s"]:
        from datetime import datetime

        try:
            t = datetime.strptime(newest["s"][:15], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            age_h = round((datetime.now(UTC) - t).total_seconds() / 3600, 1)
        except ValueError:
            age_h = None
    return {
        "log_dir": str(cfg.voice_log_dir),
        "readable_here": cfg.voice_log_dir.is_dir(),
        "sessions": newest["n"] if newest else 0,
        "newest_session": newest["s"] if newest else None,
        # The number to alert on: conversations happen daily, so a newest
        # session many hours old means the importer has stopped.
        "hours_since_newest": age_h,
        "job": dict(_job),
    }


@router.post("/reindex", dependencies=[Depends(require_api_key)])
def reindex(background: BackgroundTasks) -> dict:
    """Drop the local voice tables and rebuild them from the bucket.

    Needed after the ingest re-analyses existing clips, because sync only adds
    utterances it has not seen and would keep serving the old fields. Safe by
    construction: the assignments are objects in S3 and are replayed on the way
    back in.
    """
    with _job_lock:
        if _job["state"] == "running":
            return {"state": "running", "step": _job["step"]}
    background.add_task(_run_reindex)
    return {"state": "started"}


# --- clusters -----------------------------------------------------------------


@router.get("/clusters")
def clusters(
    min_size: int = Query(2, ge=1),
    only: str = Query("all", pattern="^(all|new|known)$"),
    session: str | None = None,
) -> dict:
    """Groups awaiting a name. `only=new` hides the ones the gallery already
    recognises; `session` narrows to one conversation."""
    return {
        "items": group.cluster_summaries(
            db(), min_size=min_size, pure=cfg.purity_min,
            hi=cfg.assign_hi, only=only, session=session,
        )
    }


@router.get("/queue")
def queue(
    limit: int = Query(200, le=500),
    session: str | None = None,
    min_dur: float = Query(0.0, ge=0.0),
    source: str = Query("unrated", pattern="^(unrated|auto|flagged)$"),
    speaker_id: str | None = None,
) -> dict:
    """One-at-a-time review.

    `source=unrated` is the naming queue, easiest first. `source=auto` is the
    audit queue: what the machine filed by itself, shakiest first.
    """
    d = db()
    if source == "flagged":
        total = d.one(
            "SELECT COUNT(*) n FROM utterance WHERE flagged=1 AND speaker_id IS NULL"
        )["n"]
        return {"items": group.flagged_queue(d, limit=limit), "total": total}
    if source == "auto":
        total = d.one(
            "SELECT COUNT(*) n FROM utterance WHERE assign_source='auto' "
            "AND (? IS NULL OR speaker_id = ?)",
            (speaker_id, speaker_id),
        )["n"]
        return {
            "items": group.audit_queue(d, limit=limit, speaker_id=speaker_id),
            "total": total,
        }
    # The true finish line, not the page size: a reviewer needs to know whether
    # they are 20 clips from done or 500.
    total = d.one(
        "SELECT COUNT(*) n FROM utterance WHERE speaker_id IS NULL AND emb IS NOT NULL "
        "AND flagged = 0 AND (? IS NULL OR session = ?) AND dur_s >= ?",
        (session, session, min_dur),
    )["n"]
    return {
        "items": group.review_queue(d, limit=limit, session=session, min_dur=min_dur),
        "total": total,
    }


@router.get("/sessions")
def sessions() -> dict:
    """Conversations with work left in them, busiest first."""
    return {"items": group.pending_sessions(db())}


@router.get("/utterances")
def utterances(
    speaker_id: str | None = None,
    cluster_id: int | None = None,
    session: str | None = None,
    unknown: bool = False,
    min_dur: float = 0.0,
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0),
) -> dict:
    """Individual clips, so a clip can be rated on its own.

    Grouping is a convenience, not the unit of truth: most unrated clips sit
    alone in a group of one, and a group of ten can still hold one clip that
    belongs to somebody else.
    """
    where, params = [], []
    if speaker_id:
        where.append("speaker_id = ?")
        params.append(speaker_id)
    if cluster_id is not None:
        where.append("cluster_id = ?")
        params.append(cluster_id)
    if session:
        where.append("session = ?")
        params.append(session)
    if unknown:
        where.append("speaker_id IS NULL")
    if min_dur:
        where.append("dur_s >= ?")
        params.append(min_dur)
    sql = (
        "SELECT utterance_id, session, idx, dur_s, transcript, f0_hz, speaker_id, "
        "assign_source, assign_score, cluster_id, captured_at, background_session, "
        "parent_id, start_in_parent_s, purity, "
        f"(purity IS NOT NULL AND purity < {float(cfg.purity_min)}) mixed "
        "FROM utterance"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    count_sql = "SELECT COUNT(*) n FROM utterance" + (
        " WHERE " + " AND ".join(where) if where else ""
    )
    total = db().one(count_sql, tuple(params))["n"]

    sql += " ORDER BY dur_s DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    return {
        "items": [dict(r) for r in db().query(sql, tuple(params))],
        "total": total,
        "offset": offset,
    }


@router.post("/split", dependencies=[Depends(require_api_key)])
def split(payload: dict = Body(...)) -> dict:
    """Cut a clip where the voice changes.

    The ingest does this automatically for clips it can tell are mixed, but the
    ear is better than the threshold: two people speaking back to back, each
    clearly, can leave a clip whose windows still agree well enough to pass as
    one voice. This is the manual version — the reviewer heard it, so split it.

    The original is kept and set aside rather than deleted. It is the evidence,
    and a split that turns out to be wrong should be recoverable.
    """
    utt_id = payload.get("utterance_id")
    if not utt_id:
        raise HTTPException(400, "utterance_id is required")
    d, st = db(), store()
    row = d.one(
        "SELECT session, idx, clip_key, transcript, dur_s FROM utterance WHERE utterance_id=?",
        (utt_id,),
    )
    if row is None:
        raise HTTPException(404, f"no such utterance {utt_id}")

    key = row["clip_key"] or f"utterances/{row['session']}/{row['idx']:04d}.wav"
    try:
        raw = st.get(key)
    except Exception as e:
        raise HTTPException(404, f"clip audio missing: {e}") from e
    with wave.open(io.BytesIO(raw), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

    embedder = get_embedder(cfg.speaker_model_path)
    # The reviewer has already decided there are two people, so the job is to
    # find where, keeping as much audio as possible.
    #
    # Note the direction: `join` is how closely a window must match the run so
    # far to stay in it, so RAISING it breaks runs constantly and the minimum
    # length then throws the fragments away. A first attempt at 0.72 kept 32%
    # of a 9.4 s clip. At 0.45 with a 1.0 s floor the same clip keeps 90%, and
    # a fixture with a known change at 3.0 s is still cut at 2.5 s — one window,
    # which is as precise as a 1.5 s window can be.
    runs = diarize.speaker_runs(
        embedder, pcm.astype(np.float32), join=0.45, min_run_s=1.0
    )
    if len(runs) < 2:
        return {"split": 0, "reason": "no speaker change found in this clip",
                "runs": len(runs)}

    made = []
    from .embed import pack

    for k, run in enumerate(runs):
        a, b = int(run.start_s * 16000), int(run.end_s * 16000)
        piece = pcm[a:b]
        if len(piece) < 1.0 * 16000:
            continue
        sid = f"{utt_id}-m{k:02d}"
        clip_key = f"utterances/{row['session']}/{row['idx']:04d}-m{k:02d}.wav"
        st.put(clip_key, wav_bytes(piece), "audio/wav")
        st.put_json(
            clip_key[:-4] + ".json",
            {
                "utterance_id": sid,
                "session": row["session"],
                "idx": row["idx"],
                "dur_s": round(run.duration_s, 2),
                "transcript": "",
                "parent_id": utt_id,
                "parent_transcript": (row["transcript"] or "")[:200],
                "start_in_parent_s": run.start_s,
                "source": "human-split",
                "captured_at": datetime.now(UTC).isoformat(),
                "background_session": False,
                "f0_hz": f0_median(piece),
                "clip_key": clip_key,
                "purity": run.cohesion,
                "n_voices": 1,
                "embedding": pack(run.embedding),
            },
        )
        made.append({"utterance_id": sid, "dur_s": round(run.duration_s, 2),
                     "start_in_parent_s": run.start_s})

    if made:
        # The parent is superseded by its pieces: set aside, not deleted.
        group.set_flag(d, st, utt_id, True, payload.get("reviewer", "unknown"),
                       note=f"split into {len(made)} pieces by hand")
        group.sync_from_store(d, st)
        group.recluster(d, cfg)
    return {"split": len(made), "pieces": made}


@router.post("/flag", dependencies=[Depends(require_api_key)])
def flag(payload: dict = Body(...)) -> dict:
    """Set a clip aside: still unrated, but out of the run so it stops arriving.

    "I do not know who that is" is a real answer, and forcing it into a guess
    is how a gallery learns something wrong.
    """
    utt_id = payload.get("utterance_id")
    if not utt_id:
        raise HTTPException(400, "utterance_id is required")
    d = db()
    if d.one("SELECT 1 FROM utterance WHERE utterance_id=?", (utt_id,)) is None:
        raise HTTPException(404, f"no such utterance {utt_id}")
    flagged = bool(payload.get("flagged", True))
    group.set_flag(d, store(), utt_id, flagged, payload.get("reviewer", "unknown"),
                   payload.get("note"))
    return {"utterance_id": utt_id, "flagged": flagged}


# --- speakers -----------------------------------------------------------------


@router.get("/speakers")
def speakers() -> dict:
    return {"items": group.speaker_stats(db())}


@router.post("/speakers", dependencies=[Depends(require_api_key)])
def add_speaker(payload: dict = Body(...)) -> dict:
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "name is required")
    kind = payload.get("kind", "person")
    if kind not in ("person", "background"):
        raise HTTPException(400, "kind must be person or background")
    sid = group.create_speaker(db(), name, kind=kind)
    return {"speaker_id": sid, "name": name, "kind": kind}


@router.delete("/speakers/{speaker_id}", status_code=204,
                dependencies=[Depends(require_api_key)])
def delete_speaker(speaker_id: str) -> Response:
    d = db()
    if speaker_id in {sid for sid, _ in group.JUNK_BUCKETS}:
        raise HTTPException(400, "the junk buckets cannot be deleted")
    n = d.one("SELECT COUNT(*) n FROM utterance WHERE speaker_id=?", (speaker_id,))["n"]
    if n:
        raise HTTPException(
            409, f"{speaker_id} still has {n} clips assigned; reassign them first"
        )
    with d.write() as c:
        c.execute("DELETE FROM speaker WHERE speaker_id=?", (speaker_id,))
    return Response(status_code=204)


# --- assignment ---------------------------------------------------------------


@router.post("/assign", dependencies=[Depends(require_api_key)])
def assign(payload: dict = Body(...)) -> dict:
    """Name a cluster, or file individual clips.

    Assigning a whole cluster is the normal path: one voice, one click, however
    many clips it holds.
    """
    d, s = db(), store()
    speaker_id = payload.get("speaker_id")
    reviewer = payload.get("reviewer", "unknown")
    if not speaker_id:
        raise HTTPException(400, "speaker_id is required")

    ids: list[str] = list(payload.get("utterance_ids") or [])
    # Filing a whole conversation at once. Only sensible for junk — a
    # television running for half an hour is one decision, not sixty — so it
    # is refused for a person, where it would bury several voices under one
    # name and there would be no record of which clips were really theirs.
    session = payload.get("session")
    if session:
        row = d.one("SELECT kind FROM speaker WHERE speaker_id=?", (speaker_id,))
        if not row or row["kind"] != "background":
            raise HTTPException(
                400,
                "a whole session can only be filed to a junk bucket; a person "
                "must be named group by group",
            )
        ids.extend(group.unknown_in_session(d, session))
    cluster_id = payload.get("cluster_id")
    if cluster_id is not None:
        rows = d.query(
            "SELECT utterance_id FROM utterance WHERE cluster_id=? AND speaker_id IS NULL",
            (int(cluster_id),),
        )
        ids.extend(r["utterance_id"] for r in rows)
    if not ids:
        raise HTTPException(400, "nothing to assign")

    try:
        n = group.assign_utterances(d, s, ids, speaker_id, reviewer)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    # Naming a voice makes the gallery better straight away, so spend the
    # improvement immediately on everything still unknown.
    follow_on = group.auto_assign(d, cfg)
    return {"assigned": n, "speaker_id": speaker_id, "follow_on": follow_on}


@router.post("/unassign", dependencies=[Depends(require_api_key)])
def unassign(payload: dict = Body(...)) -> dict:
    d, s = db(), store()
    ids = payload.get("utterance_ids") or []
    if payload.get("speaker_id") and not ids:
        ids = [
            r["utterance_id"]
            for r in d.query(
                "SELECT utterance_id FROM utterance WHERE speaker_id=?", (payload["speaker_id"],)
            )
        ]
    for utt_id in ids:
        with d.write() as c:
            c.execute(
                "UPDATE utterance SET speaker_id=NULL, assign_source=NULL, assign_score=NULL "
                "WHERE utterance_id=?",
                (utt_id,),
            )
        # Tombstone rather than delete: the durable record keeps the history of
        # what was decided, including that it was undone.
        s.put_json(
            f"assignments/{utt_id}.json",
            {
                "utterance_id": utt_id,
                "speaker_id": None,
                "source": "human",
                "reviewer": payload.get("reviewer", "unknown"),
                "decided_at": group._now(),
                "retracted": True,
            },
        )
    group.rebuild_centroids(d)
    return {"unassigned": len(ids)}


# --- gallery ------------------------------------------------------------------


@router.post("/gallery", dependencies=[Depends(require_api_key)])
def publish_gallery() -> dict:
    return group.build_gallery(db(), store(), cfg)


@router.get("/gallery")
def get_gallery() -> dict:
    doc = store().get_json("gallery/latest.json")
    if not doc:
        return {"rev": 0, "speakers": []}
    # The centroids are for the runtime, not for a browser.
    return {
        "rev": doc.get("rev"),
        "built_at": doc.get("built_at"),
        "model": doc.get("model"),
        "speakers": [
            {k: v for k, v in sp.items() if k != "centroid"} for sp in doc.get("speakers", [])
        ],
    }


# --- runtime identification ---------------------------------------------------


@router.post("/identify")
def identify(payload: dict = Body(...)) -> dict:
    """Who is speaking? One utterance in, a name or nothing out.

    Called by the realtime gateway once per turn, so it answers on the critical
    path of a conversation and must fail open: an unrecognised voice, a thin
    gallery or a missing model all return speaker=null rather than an error,
    because a wrong name in front of the model is worse than no name.

    The clip is also archived, which is what keeps the loop turning: every live
    turn becomes a candidate the review UI can group, so new voices enrol
    themselves by talking.
    """
    audio_b64 = payload.get("audio")
    if not audio_b64:
        raise HTTPException(400, "audio is required (base64 PCM16 mono 16 kHz)")
    try:
        raw = base64.b64decode(audio_b64)
    except Exception as e:
        raise HTTPException(400, f"audio is not valid base64: {e}") from e

    pcm = np.frombuffer(raw, dtype="<i2")
    dur_s = round(len(pcm) / 16000, 2)

    try:
        embedder = get_embedder(cfg.speaker_model_path)
        found = _live_analyse(embedder, pcm.astype(np.float32))
    except Exception as e:
        logger.warning("identify: embedder unavailable: %s", e)
        return {"speaker": None, "reason": "embedder unavailable", "dur_s": dur_s}
    if found["whole"] is None:
        return {"speaker": None, "reason": "too short", "dur_s": dur_s}

    d = db()
    ids, gallery = group.load_gallery(d)
    mixed = bool(found["runs"])

    # A turn with several people in it is normal in a house. The name that
    # belongs on the turn is whoever finished speaking, because that is the
    # person the robot is about to answer; everyone else is context. Matching
    # the averaged whole-clip embedding instead would compare the model against
    # a voice that does not exist.
    primary_vec = found["runs"][-1].embedding if mixed else found["whole"]

    speaker_id, name, score, margin = _match(d, ids, gallery, primary_vec)

    also: list[str] = []
    if mixed:
        for run in found["runs"][:-1]:
            _, other, _, _ = _match(d, ids, gallery, run.embedding)
            if other and other != name and other not in also:
                also.append(other)

    utt_id = None
    if payload.get("archive", True):
        # Archiving runs the full windowed analysis, so it happens after the
        # answer is computed and never lengthens the turn it belongs to.
        try:
            full = diarize.analyse(get_embedder(cfg.speaker_model_path), pcm.astype(np.float32))
            utt_id = _archive(pcm, payload, full, dur_s)
        except Exception as e:  # archiving must never fail a conversation
            logger.warning("identify: archive failed: %s", e)

    return {
        "speaker": name,
        "speaker_id": speaker_id,
        "also_present": also,
        "mixed": mixed,
        "n_voices": found["n_voices"],
        "purity": found["purity"],
        "score": round(score, 3) if score is not None else None,
        "margin": round(margin, 3) if margin is not None else None,
        "dur_s": dur_s,
        "utterance_id": utt_id,
        "gallery_size": len(ids),
    }


# How much audio one live identification looks at. Measured against a clip's
# own full-length embedding: 3 s agrees at 0.975, 2 s at 0.89, 1.5 s at 0.79.
# Past 3 s there is nothing left to learn about who is speaking, and every
# extra second is another 15 ms of a conversation's latency.
LIVE_MAX_S = 3.0


def _live_analyse(embedder, pcm: np.ndarray) -> dict:
    """One embedding, on the tail of the turn. Nothing else.

    The full analysis — a sliding window every 0.5 s, purity, speaker runs —
    belongs to ingest, where it can take as long as it likes. Running it here
    cost fifteen forward passes on an eight-second turn (1.7 s of round trip,
    measured) to answer a question the last three seconds already answer.

    The tail rather than the head, because when several people share a turn the
    name that belongs on it is whoever finished speaking: they are the one
    being answered.
    """
    tail = pcm[-int(LIVE_MAX_S * 16000):] if len(pcm) > LIVE_MAX_S * 16000 else pcm
    whole = embedder.embed(tail)
    return {"whole": whole, "purity": None, "runs": [], "n_voices": 1}


def _match(
    d: Db, ids: list[str], gallery: np.ndarray, vec: np.ndarray
) -> tuple[str | None, str | None, float | None, float | None]:
    """Nearest enrolled voice, if it is both close enough and clear enough."""
    if not len(ids):
        return None, None, None, None
    sims = gallery @ vec
    order = np.argsort(sims)[::-1]
    score = float(sims[order[0]])
    margin = float(score - sims[order[1]]) if len(order) > 1 else float(score)
    if score < cfg.assign_hi or margin < cfg.assign_margin:
        return None, None, score, margin
    candidate = ids[order[0]]
    row = d.one("SELECT name, kind FROM speaker WHERE speaker_id=?", (candidate,))
    # Background is a real match, but it is a television, not a person.
    if not row or row["kind"] != "person":
        return None, None, score, margin
    return candidate, row["name"], score, margin


def _archive(pcm: np.ndarray, payload: dict, found: dict, dur_s: float) -> str:
    """Store a live utterance so it joins the review queue like any other.

    A mixed turn is stored whole as evidence and sliced into its single-voice
    stretches, exactly as the batch ingest does. The slices are the part that
    can ever enrol anyone.
    """
    from .embed import pack

    session = str(payload.get("session") or "live")[:120]
    idx = int(payload.get("idx") or 0)
    utt_id = f"{session}_{idx:04d}"
    doc = {
        "utterance_id": utt_id,
        "session": session,
        "idx": idx,
        "start_ms": payload.get("start_ms"),
        "end_ms": payload.get("end_ms"),
        "dur_s": dur_s,
        "transcript": payload.get("transcript", ""),
        "captured_at": datetime.now(UTC).isoformat(),
        "source": "gateway-live",
        "background_session": False,
        "f0_hz": f0_median(pcm),
        "clip_key": f"utterances/{session}/{idx:04d}.wav",
        "purity": found["purity"],
        "n_voices": found["n_voices"],
        "embedding": pack(found["whole"]),
    }
    s = store()
    s.put(f"utterances/{session}/{idx:04d}.wav", wav_bytes(pcm), "audio/wav")
    s.put_json(f"utterances/{session}/{idx:04d}.json", doc)

    for k, run in enumerate(found["runs"]):
        a, b = int(run.start_s * 16000), int(run.end_s * 16000)
        piece = pcm[a:b]
        if len(piece) < 1.0 * 16000:
            continue
        s.put(f"utterances/{session}/{idx:04d}-{k:02d}.wav", wav_bytes(piece), "audio/wav")
        s.put_json(
            f"utterances/{session}/{idx:04d}-{k:02d}.json",
            {
                **doc,
                "utterance_id": f"{utt_id}-{k:02d}",
                "dur_s": round(run.duration_s, 2),
                "transcript": "",
                "parent_id": utt_id,
                "parent_transcript": (doc["transcript"] or "")[:200],
                "start_in_parent_s": run.start_s,
                "f0_hz": f0_median(piece),
                "clip_key": f"utterances/{session}/{idx:04d}-{k:02d}.wav",
                "purity": run.cohesion,
                "n_voices": 1,
                "embedding": pack(run.embedding),
            },
        )
    return utt_id


# --- audio --------------------------------------------------------------------


def _wav_response(body: bytes, request: Request) -> Response:
    etag = f'W/"{len(body)}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304)
    return Response(
        content=body,
        media_type="audio/wav",
        headers={"Cache-Control": "private, max-age=3600", "ETag": etag},
    )


@router.get("/clip/{utterance_id}.wav")
def clip(utterance_id: str, request: Request) -> Response:
    cached = _clip_cache.get(utterance_id)
    if cached is None:
        row = db().one(
            "SELECT session, idx, clip_key FROM utterance WHERE utterance_id=?",
            (utterance_id,),
        )
        if row is None:
            raise HTTPException(404, f"no such utterance {utterance_id}")
        key = row["clip_key"] or f"utterances/{row['session']}/{row['idx']:04d}.wav"
        try:
            cached = store().get(key)
        except Exception as e:
            raise HTTPException(404, f"clip missing in store: {e}") from e
        if len(_clip_cache) >= _CLIP_CACHE_MAX:
            _clip_cache.pop(next(iter(_clip_cache)))
        _clip_cache[utterance_id] = cached
    return _wav_response(cached, request)


@router.get("/cluster/{cluster_id}/reel.wav")
def cluster_reel(cluster_id: int, request: Request, limit: int = Query(6, le=20)) -> Response:
    """The samples of one cluster stitched together with short gaps.

    Judging a voice is much faster back to back than clip by clip.
    """
    rows = db().query(
        """SELECT session, idx, clip_key FROM utterance
           WHERE cluster_id=? AND speaker_id IS NULL
           ORDER BY dur_s DESC LIMIT ?""",
        (cluster_id, limit),
    )
    if not rows:
        raise HTTPException(404, f"cluster {cluster_id} is empty")

    gap = np.zeros(int(0.35 * 16000), dtype="<i2")
    parts: list[np.ndarray] = []
    for r in rows:
        try:
            raw = store().get(
                r["clip_key"] or f"utterances/{r['session']}/{r['idx']:04d}.wav"
            )
        except Exception:
            continue
        with wave.open(io.BytesIO(raw), "rb") as wf:
            parts.append(np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2"))
        parts.append(gap)
    if not parts:
        raise HTTPException(404, "no audio for this cluster")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.concatenate(parts).tobytes())
    return _wav_response(buf.getvalue(), request)
