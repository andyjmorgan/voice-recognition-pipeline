"""API key for anything that changes state.

Two rules worth stating because both are easy to get wrong.

A missing key in the environment makes the protected routes refuse with 503
rather than serve. A service whose authentication is accidentally disabled is
more dangerous than one that will not start, and this one can rewrite who the
household believes is speaking.

Comparison is constant-time. The key is short and the endpoint is on a LAN, so
this is cheap insurance rather than a response to a real threat.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException

from .config import get_config


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency: attach to every route that mutates or costs work."""
    cfg = get_config()
    if not cfg.api_key:
        raise HTTPException(
            503,
            "this endpoint needs VOICE_API_KEY to be configured; refusing rather "
            "than serving unauthenticated writes",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, cfg.api_key):
        raise HTTPException(401, "missing or invalid X-API-Key")
