"""gRPC: the gateway's hook.

Two calls that matter. `Stream` takes the microphone feed and answers twice a
second with whoever it can recognise in the last window. `Identify` answers for
one clip, which is what batch work and tests use.

The service is deliberately stateless per window. It reports what it sees in
the last 1.5 seconds and nothing more, and the caller decides what that means
for a turn — a name sets the speaker, a null keeps the last one, and the turn
resets when the audio does. Keeping the state on the caller means a dropped
stream costs nothing and a restart here is invisible.

Every failure path ends the stream rather than guessing. A conversation with no
name proceeds exactly as it did before this service existed; a conversation
with the wrong name does not.
"""

from __future__ import annotations

import hmac
import logging

import grpc
import numpy as np

from . import group
from .config import Config
from .db import Db
from .embed import get_embedder
from .gen.voice.v1 import recognition_pb2 as pb
from .gen.voice.v1 import recognition_pb2_grpc as pb_grpc

logger = logging.getLogger(__name__)


class VoiceRecognitionService(pb_grpc.VoiceRecognitionServicer):
    def __init__(self, db: Db, cfg: Config):
        self.db = db
        self.cfg = cfg

    # --- auth ------------------------------------------------------------------

    def _check(self, context: grpc.aio.ServicerContext) -> None:
        """Same key as the REST surface. Unset means refuse, never fall open."""
        if not self.cfg.api_key:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION,
                          "VOICE_API_KEY is not configured; refusing")
        supplied = dict(context.invocation_metadata() or {}).get("x-api-key", "")
        if not supplied or not hmac.compare_digest(supplied, self.cfg.api_key):
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "missing or invalid x-api-key")

    # --- matching --------------------------------------------------------------

    def _gallery(self):
        ids, mat = group.load_gallery(self.db)
        people, names = [], {}
        for i, sid in enumerate(ids):
            row = self.db.one("SELECT name, kind FROM speaker WHERE speaker_id=?", (sid,))
            if row and row["kind"] == "person":
                people.append(i)
                names[sid] = row["name"]
        return ids, mat, people, names

    def _match(self, vec, ids, mat, people, names):
        """-> (name, speaker_id, score, margin). Empty name when unplaceable."""
        if not people:
            return "", "", 0.0, 0.0
        sims = (mat @ vec)[people]
        order = np.argsort(sims)[::-1]
        best = float(sims[order[0]])
        second = float(sims[order[1]]) if len(order) > 1 else -1.0
        margin = best - second
        if best < self.cfg.assign_hi or margin < self.cfg.assign_margin:
            return "", "", best, margin
        sid = ids[people[order[0]]]
        return names.get(sid, ""), sid, best, margin

    # --- rpcs ------------------------------------------------------------------

    async def Stream(self, request_iterator, context):
        self._check(context)
        embedder = get_embedder(self.cfg.speaker_model_path)
        ids, mat, people, names = self._gallery()

        win = int(self.cfg.window_s * 16000)
        hop = int(self.cfg.hop_s * 16000)
        buf = np.zeros(0, dtype=np.int16)
        consumed = 0          # samples already covered by an emitted window
        session = ""

        async for chunk in request_iterator:
            if chunk.session_id and not session:
                session = chunk.session_id
            if not chunk.pcm:
                continue
            buf = np.concatenate([buf, np.frombuffer(chunk.pcm, dtype="<i2")])

            # Emit for every whole hop that has a full window behind it.
            while len(buf) - consumed >= hop and len(buf) >= win:
                consumed += hop
                end = min(consumed + win, len(buf))
                start = max(0, end - win)
                v = embedder.embed(buf[start:end].astype(np.float32))
                if v is None:
                    continue
                name, sid, score, margin = self._match(v, ids, mat, people, names)
                yield pb.SpeakerEvent(
                    window_end_ms=int(end / 16),
                    speaker=name, speaker_id=sid,
                    score=score, margin=margin, gallery_size=len(people),
                )

            # Keep only what a future window can still need.
            if len(buf) > win * 4:
                drop = len(buf) - win * 2
                buf = buf[drop:]
                consumed = max(0, consumed - drop)

    async def Identify(self, request, context):
        self._check(context)
        pcm = np.frombuffer(request.pcm, dtype="<i2")
        dur = len(pcm) / 16000
        embedder = get_embedder(self.cfg.speaker_model_path)
        v = embedder.embed(pcm.astype(np.float32))
        if v is None:
            return pb.SpeakerResult(dur_s=dur, gallery_size=0)
        ids, mat, people, names = self._gallery()
        name, sid, score, margin = self._match(v, ids, mat, people, names)
        return pb.SpeakerResult(speaker=name, speaker_id=sid, score=score, margin=margin,
                                dur_s=dur, gallery_size=len(people))

    async def GetGallery(self, request, context):
        self._check(context)
        speakers = [
            pb.Speaker(speaker_id=s["speaker_id"], name=s["name"],
                       n_utterances=s["n_utterances"], seconds=s["seconds"],
                       enrolled=s["enrolled"])
            for s in group.speaker_stats(self.db) if s["kind"] == "person"
        ]
        return pb.Gallery(rev=int(self.db.get_meta("gallery_rev", 0)),
                          model=self.cfg.speaker_model_path.name, speakers=speakers)


async def serve(db: Db, cfg: Config) -> grpc.aio.Server:
    server = grpc.aio.server()
    pb_grpc.add_VoiceRecognitionServicer_to_server(VoiceRecognitionService(db, cfg), server)
    server.add_insecure_port(f"[::]:{cfg.grpc_port}")
    await server.start()
    logger.info("grpc listening on %d", cfg.grpc_port)
    return server
