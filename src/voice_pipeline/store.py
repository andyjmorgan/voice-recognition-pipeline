"""S3 access to the voice-utterances bucket.

Layout:
    utterances/<session>/<idx>.wav    16 kHz mono PCM16 clip of one utterance
    utterances/<session>/<idx>.json   metadata + the speaker embedding
    utterances/<session>/_session.json  per-session stats, also the ingest marker
    assignments/<utterance_id>.json   one immutable object per human decision
    gallery/latest.json               centroids, what the runtime loads

Same rule as the wake-word store: durable decisions are immutable one-object-
per-decision writes, never a shared mutable file. The single exception is
gallery/latest.json, which is a derived artifact with exactly one writer (this
app) and is rebuilt from the assignments whenever it is written.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass

import boto3
from botocore.client import Config as BotoConfig
from botocore.exceptions import ClientError

from .config import Config, get_config

logger = logging.getLogger(__name__)

WRITABLE_PREFIXES = ("utterances/", "assignments/", "gallery/", "flags/")


@dataclass
class ObjectInfo:
    key: str
    size: int
    etag: str


class VoiceStore:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self.bucket = self.cfg.voice_bucket
        self._c = boto3.client(
            "s3",
            endpoint_url=self.cfg.s3_endpoint,
            aws_access_key_id=self.cfg.s3_access_key,
            aws_secret_access_key=self.cfg.s3_secret_key,
            region_name=self.cfg.s3_region,
            config=BotoConfig(
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

    def ping(self) -> None:
        self._c.head_bucket(Bucket=self.bucket)

    def ensure_bucket(self) -> None:
        try:
            self._c.head_bucket(Bucket=self.bucket)
        except ClientError:
            logger.info("creating bucket %s", self.bucket)
            self._c.create_bucket(Bucket=self.bucket)

    def list(self, prefix: str = "") -> Iterator[ObjectInfo]:
        paginator = self._c.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for o in page.get("Contents", []):
                yield ObjectInfo(key=o["Key"], size=o["Size"], etag=o.get("ETag", "").strip('"'))

    def get(self, key: str) -> bytes:
        return self._c.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def get_json(self, key: str) -> dict | None:
        try:
            return json.loads(self.get(key))
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def exists(self, key: str) -> bool:
        try:
            self._c.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def put(self, key: str, body: bytes, content_type: str) -> None:
        if not key.startswith(WRITABLE_PREFIXES):
            raise ValueError(f"refusing to write outside known prefixes: {key!r}")
        self._c.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType=content_type)

    def put_json(self, key: str, doc: dict) -> None:
        self.put(key, json.dumps(doc).encode(), "application/json")

    # --- helpers ---------------------------------------------------------------

    def session_done(self, session: str) -> bool:
        return self.exists(f"utterances/{session}/_session.json")

    def list_sessions(self) -> list[str]:
        out = set()
        for o in self.list("utterances/"):
            parts = o.key.split("/")
            if len(parts) >= 3:
                out.add(parts[1])
        return sorted(out)

    def list_assignments(self) -> Iterator[dict]:
        for o in self.list("assignments/"):
            if o.key.endswith(".json"):
                doc = self.get_json(o.key)
                if doc:
                    yield doc

    def list_flags(self) -> Iterator[dict]:
        for o in self.list("flags/"):
            if o.key.endswith(".json"):
                doc = self.get_json(o.key)
                if doc:
                    yield doc
