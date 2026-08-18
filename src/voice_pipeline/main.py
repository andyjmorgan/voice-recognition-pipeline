"""One process, two servers: HTTP on 8080, gRPC on 50051.

They share the embedder, the database handle and the object store, which is the
whole reason this is one container rather than two.
"""

from __future__ import annotations

import asyncio
import logging

import uvicorn

from .api import app, cfg, db
from .grpc_server import serve

logger = logging.getLogger(__name__)


async def _main() -> None:
    grpc_server = await serve(db, cfg)
    config = uvicorn.Config(app, host="0.0.0.0", port=cfg.http_port, log_level="info")
    server = uvicorn.Server(config)
    try:
        await server.serve()
    finally:
        await grpc_server.stop(grace=2)


def run() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_main())


if __name__ == "__main__":
    run()
