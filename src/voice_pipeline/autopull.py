"""The service pulls its own work in, rather than waiting to be asked.

Its predecessor depended on somebody remembering to ask for new material, and
nobody did: 32 recordings sat unprocessed for three days while the app reported
itself healthy. Every step here records what it found so /api/pipeline can show
a stall as a gap rather than as silence.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

STATE: dict[str, Any] = {
    "running": False, "started_at": None, "last_tick_at": None, "last_error": None,
    "ticks": 0, "added": 0, "assigned": 0, "binned": 0, "clusters": 0,
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def tick(db, cfg) -> None:
    """One pass: take in new utterances, place what can be placed, regroup."""
    from . import group
    from .store import VoiceStore

    try:
        store = VoiceStore(cfg)
        synced = group.sync_from_store(db, store)
        assigned = group.auto_assign(db, cfg)
        clustered = group.recluster(db, cfg)
        STATE.update(
            added=int(synced.get("utterances_added", 0)),
            assigned=int(assigned.get("assigned", 0)),
            binned=int(assigned.get("binned_as_junk", 0)),
            clusters=int(clustered.get("clusters", 0)),
            last_error=None,
        )
    except Exception as e:
        logger.exception("auto pull failed")
        STATE["last_error"] = str(e)
    STATE["last_tick_at"] = _now()
    STATE["ticks"] += 1


async def run_forever(db, cfg) -> None:
    interval = max(cfg.auto_interval_min, 0) * 60
    if interval <= 0:
        logger.info("auto pull disabled (VOICE_AUTO_INTERVAL_MIN=0)")
        return
    STATE.update(running=True, started_at=_now())
    logger.info("auto pull every %.0f min", interval / 60)
    await asyncio.sleep(10)  # let startup probes answer first
    while True:
        try:
            # Off the event loop: this is S3 and CPU bound, and would otherwise
            # block every request for the length of a pass.
            await asyncio.to_thread(tick, db, cfg)
        except asyncio.CancelledError:
            STATE["running"] = False
            raise
        except Exception as e:
            logger.exception("auto pull tick failed")
            STATE["last_error"] = str(e)
        await asyncio.sleep(interval)
