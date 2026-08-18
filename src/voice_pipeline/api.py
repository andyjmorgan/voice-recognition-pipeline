"""The application: HTTP API, admin surface, and the web UI, in one process."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import autopull, group, routes_voices
from . import evaluate as evaluate_mod
from .auth import require_api_key
from .config import get_config
from .db import Db
from .store import VoiceStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

VERSION = "0.1.0"

cfg = get_config()
db = Db(cfg.db_path)
store = VoiceStore(cfg)
group.ensure_seed_speakers(db, cfg.seed_speakers)

app = FastAPI(title="Voice Recognition", version=VERSION)
routes_voices.bind(db)
app.include_router(routes_voices.router)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --- open: read-only, safe for anything on the LAN to poll --------------------


@app.get("/api/health")
def health():
    t0 = time.perf_counter()
    ok, err = True, None
    try:
        store.ping()
    except Exception as e:
        ok, err = False, f"{type(e).__name__}: {e}"
    model = cfg.speaker_model_path.exists()
    return {
        "status": "ok" if (ok and model) else "degraded",
        "version": VERSION,
        "model_present": model,
        "store": {"reachable": ok,
                  "latency_ms": round((time.perf_counter() - t0) * 1000),
                  "error": err},
        "api_key_configured": bool(cfg.api_key),
    }


@app.get("/api/digest")
def digest():
    """Everything waiting on a human, in one unauthenticated call.

    Built for a morning check from outside: `summary` is a sentence ready to
    send, and `needs_you` is zero exactly when there is nothing to do, which is
    the only condition a notifier needs.
    """
    t = db.one(
        "SELECT SUM(CASE WHEN speaker_id IS NULL AND flagged=0 THEN 1 ELSE 0 END) to_review, "
        "SUM(CASE WHEN flagged=1 AND speaker_id IS NULL THEN 1 ELSE 0 END) flagged, "
        "SUM(CASE WHEN assign_source='auto' THEN 1 ELSE 0 END) auto FROM utterance"
    )
    stats = group.speaker_stats(db)
    thin = [s["name"] for s in stats if s["kind"] == "person" and not s["enrolled"]]
    to_review = t["to_review"] or 0

    bits = []
    if to_review:
        bits.append(f"{to_review} clip{'s' if to_review != 1 else ''} to name")
    if t["auto"]:
        bits.append(f"{t['auto']} filed by the machine, unchecked")
    if thin:
        bits.append("still thin: " + ", ".join(thin))
    return {
        "needs_you": to_review,
        "summary": "Nothing waiting." if not bits else "Waiting for you: " + "; ".join(bits) + ".",
        "to_review": to_review,
        "flagged": t["flagged"] or 0,
        "auto_unchecked": t["auto"] or 0,
        "unenrolled": thin,
        "gallery_rev": db.get_meta("gallery_rev", 0),
        "auto_pull": {"running": autopull.STATE["running"],
                      "last_tick_at": autopull.STATE["last_tick_at"],
                      "last_error": autopull.STATE["last_error"]},
        "generated_at": _now(),
    }


@app.get("/api/pipeline")
def pipeline_status():
    """Is the flywheel turning, measured against what the store actually holds.

    A stalled ingest should show as a gap in these numbers rather than as
    silence — which is how three days of unprocessed recordings once went
    unnoticed in the predecessor to this service.
    """
    v = db.one(
        "SELECT COUNT(*) n, COUNT(DISTINCT session) sessions, MAX(session) newest, "
        "SUM(CASE WHEN speaker_id IS NULL AND flagged=0 THEN 1 ELSE 0 END) to_review "
        "FROM utterance"
    )
    age_h = None
    if v and v["newest"]:
        try:
            t = datetime.strptime(v["newest"][:15], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            age_h = round((datetime.now(UTC) - t).total_seconds() / 3600, 1)
        except ValueError:
            pass
    return {
        "auto": autopull.STATE,
        "interval_min": cfg.auto_interval_min,
        "utterances": v["n"] or 0,
        "sessions": v["sessions"] or 0,
        "newest_session": v["newest"],
        "hours_since_newest": age_h,
        "to_review": v["to_review"] or 0,
        "log_dir": str(cfg.voice_log_dir),
        "log_dir_readable_here": cfg.voice_log_dir.is_dir(),
    }


@app.get("/api/admin/config")
def admin_config():
    return cfg.masked()


# --- keyed: changes state, or costs real work ---------------------------------


@app.post("/api/admin/evaluate", dependencies=[Depends(require_api_key)])
def admin_evaluate(purity_min: float | None = Query(default=None)):
    """Score the gallery against its own labels.

    This is the regression test for the whole system rather than for the code:
    if a change makes it worse at telling these voices apart, `wrong_wins`
    moves and nothing else needs inspecting to know it.
    """
    return evaluate_mod.evaluate(db, purity_min if purity_min is not None else cfg.purity_min)


@app.post("/api/admin/pull", dependencies=[Depends(require_api_key)])
def admin_pull():
    """Run one ingest, assign and cluster pass now, rather than on the timer.

    Exists so the loop can be proved rather than trusted: call this, then read
    /api/pipeline and watch the counters move.
    """
    autopull.tick(db, cfg)
    return autopull.STATE


@app.on_event("startup")
async def _start_auto_pull() -> None:
    import asyncio

    app.state.auto_task = asyncio.create_task(autopull.run_forever(db, cfg))


@app.on_event("shutdown")
async def _stop_auto_pull() -> None:
    task = getattr(app.state, "auto_task", None)
    if task:
        task.cancel()


# --- the web UI ---------------------------------------------------------------
if cfg.web_dir.exists():
    app.mount("/assets", StaticFiles(directory=cfg.web_dir / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        # index.html must never be cached: a stale shell pins users to old JS.
        index = cfg.web_dir / "index.html"
        if not index.exists():
            raise HTTPException(404, "frontend not built")
        return FileResponse(index, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; media-src 'self' blob:; img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; font-src 'self'; connect-src 'self'")
    if request.url.path.startswith("/assets/"):
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return resp
