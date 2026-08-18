"""Ingest: realtime-voice-proxy shape logs -> utterance clips + embeddings in S3.

Each gateway session log holds the client's microphone audio as base64 PCM16
24 kHz mono, split across input_audio_buffer.append events, plus the gateway's
own VAD boundaries (audio_start_ms / audio_end_ms) and the transcript for each
utterance. Concatenating the appends rebuilds the session's input timeline, and
those offsets index straight into it — so the segmentation here is exactly the
segmentation production used, not a second opinion from a different VAD.

Run it wherever the logs are mounted:

    python -m wakeword_review.voices.extract --logs /mnt/rvplogs

Sessions already in S3 are skipped, so it is safe on a timer.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import diarize
from .config import get_config
from .embed import MIN_SPEECH_S, SpeakerEmbedder, pack
from .pitch import f0_median
from .store import VoiceStore

logger = logging.getLogger(__name__)

SRC_RATE = 24000
DST_RATE = 16000

# A person talking to the robot leaves gaps. A television does not. Measured on
# the 2026-07/08 backfill: conversational sessions run ~15% speech duty with
# ~3.5 s turns, while continuous background audio ran 68-83% duty with 5-11 s
# turns. Flagged, never dropped — the human decides in the review UI.
BACKGROUND_DUTY = 0.5
BACKGROUND_MEAN_UTT_S = 5.0


@dataclass
class SessionResult:
    session: str
    audio_s: float = 0.0
    utterances: list[dict] = field(default_factory=list)
    skipped: bool = False
    error: str = ""


def resample_24k_to_16k(x: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly

    return resample_poly(x, 2, 3)


def wav_bytes(pcm16: np.ndarray, rate: int = DST_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(np.asarray(pcm16, dtype="<i2").tobytes())
    return buf.getvalue()


def read_session(path: Path) -> tuple[np.ndarray, list[dict], str]:
    """-> (input pcm16 @24k, utterance marks, first timestamp)."""
    chunks: list[bytes] = []
    marks: list[tuple[str, object, str]] = []
    first_ts = ""

    with path.open() as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = e.get("ts", "")
            if not first_ts:
                first_ts = ts
            t = e.get("type")
            p = e.get("payload") or {}
            if t == "input_audio_buffer.append" and e.get("dir") == "c2u":
                a = p.get("audio")
                if isinstance(a, str) and a:
                    try:
                        chunks.append(base64.b64decode(a))
                    except Exception:
                        continue
            elif t == "input_audio_buffer.speech_started":
                marks.append(("start", p.get("audio_start_ms"), ts))
            elif t == "input_audio_buffer.speech_stopped":
                marks.append(("stop", p.get("audio_end_ms"), ts))
            elif t == "conversation.item.input_audio_transcription.completed":
                marks.append(("txt", p.get("transcript") or "", ts))

    pcm = np.frombuffer(b"".join(chunks), dtype="<i2") if chunks else np.zeros(0, dtype="<i2")

    # The gateway emits start, then stop, then the transcript, per utterance.
    utts, cur = [], {}
    for kind, val, ts in marks:
        if kind == "start":
            cur = {"start_ms": val, "ts": ts}
        elif kind == "stop" and "start_ms" in cur:
            cur["end_ms"] = val
        elif kind == "txt" and "end_ms" in cur:
            cur["transcript"] = val
            utts.append(cur)
            cur = {}
    return pcm, utts, first_ts


def session_stats(utts: list[dict]) -> dict:
    """Speech duty cycle and turn length: the continuous-audio signal."""
    if not utts:
        return {"duty": 0.0, "mean_utt_s": 0.0, "span_s": 0.0, "background": False}
    spans = [(u["start_ms"], u["end_ms"]) for u in utts if u.get("end_ms") is not None]
    if not spans:
        return {"duty": 0.0, "mean_utt_s": 0.0, "span_s": 0.0, "background": False}
    speech_s = sum((b - a) for a, b in spans) / 1000.0
    span_s = (max(b for _, b in spans) - min(a for a, _ in spans)) / 1000.0
    duty = speech_s / span_s if span_s > 0 else 0.0
    mean_utt = speech_s / len(spans)
    return {
        "duty": round(duty, 3),
        "mean_utt_s": round(mean_utt, 2),
        "span_s": round(span_s, 1),
        "n_utterances": len(spans),
        "background": bool(duty >= BACKGROUND_DUTY and mean_utt >= BACKGROUND_MEAN_UTT_S),
    }


def ingest_session(
    path: Path, store: VoiceStore, embedder: SpeakerEmbedder, force: bool = False
) -> SessionResult:
    session = path.name.removesuffix(".jsonl")
    res = SessionResult(session=session)

    if not force and store.session_done(session):
        res.skipped = True
        return res

    try:
        pcm, utts, first_ts = read_session(path)
    except OSError as e:
        res.error = str(e)
        return res

    if pcm.size == 0 or not utts:
        store.put_json(
            f"utterances/{session}/_session.json",
            {"session": session, "captured_at": first_ts, "n_kept": 0, **session_stats(utts)},
        )
        return res

    res.audio_s = len(pcm) / SRC_RATE
    stats = session_stats(utts)

    for i, u in enumerate(utts):
        s_ms, e_ms = u.get("start_ms"), u.get("end_ms")
        if s_ms is None or e_ms is None or e_ms <= s_ms:
            continue
        a, b = int(s_ms * SRC_RATE / 1000), min(int(e_ms * SRC_RATE / 1000), len(pcm))
        if b - a < MIN_SPEECH_S * SRC_RATE:
            continue

        seg = pcm[a:b].astype(np.float32) / 32768.0
        seg16 = np.clip(resample_24k_to_16k(seg), -1.0, 1.0)
        pcm16 = (seg16 * 32767).astype("<i2")

        found = diarize.analyse(embedder, pcm16.astype(np.float32))
        if found["whole"] is None:
            continue

        utt_id = f"{session}_{i:04d}"
        doc = {
            "utterance_id": utt_id,
            "session": session,
            "idx": i,
            "start_ms": s_ms,
            "end_ms": e_ms,
            "dur_s": round((e_ms - s_ms) / 1000, 2),
            "transcript": u.get("transcript", ""),
            "captured_at": u.get("ts") or first_ts,
            "source": "gateway-shapelog",
            "background_session": stats["background"],
            "f0_hz": f0_median(pcm16),
            "clip_key": f"utterances/{session}/{i:04d}.wav",
            "purity": found["purity"],
            "n_voices": found["n_voices"],
            "embedding": pack(found["whole"]),
        }
        store.put(f"utterances/{session}/{i:04d}.wav", wav_bytes(pcm16), "audio/wav")
        store.put_json(f"utterances/{session}/{i:04d}.json", doc)
        res.utterances.append(doc)

        # A mixed clip is kept whole as evidence, and its single-voice
        # stretches are stored alongside it. The slices are what enrol; the
        # parent never does. Throwing the parent away is what the wake-word
        # labeller did, and it destroyed the only record of what went wrong.
        for k, run in enumerate(found["runs"]):
            ra, rb = int(run.start_s * DST_RATE), int(run.end_s * DST_RATE)
            slice_pcm = pcm16[ra:rb]
            if len(slice_pcm) < MIN_SPEECH_S * DST_RATE:
                continue
            slice_id = f"{utt_id}-{k:02d}"
            slice_doc = {
                **doc,
                "utterance_id": slice_id,
                "dur_s": round(run.duration_s, 2),
                "start_ms": s_ms + int(run.start_s * 1000),
                "end_ms": s_ms + int(run.end_s * 1000),
                # The transcript belongs to the whole utterance, so it cannot
                # be attributed to one slice of it.
                "transcript": "",
                "parent_id": utt_id,
                "parent_transcript": doc["transcript"][:200],
                "start_in_parent_s": run.start_s,
                "f0_hz": f0_median(slice_pcm),
                "clip_key": f"utterances/{session}/{i:04d}-{k:02d}.wav",
                "purity": run.cohesion,
                "n_voices": 1,
                "embedding": pack(run.embedding),
            }
            store.put(
                f"utterances/{session}/{i:04d}-{k:02d}.wav",
                wav_bytes(slice_pcm),
                "audio/wav",
            )
            store.put_json(f"utterances/{session}/{i:04d}-{k:02d}.json", slice_doc)
            res.utterances.append(slice_doc)

    store.put_json(
        f"utterances/{session}/_session.json",
        {
            "session": session,
            "captured_at": first_ts,
            "audio_s": round(res.audio_s, 1),
            "n_kept": len(res.utterances),
            **stats,
        },
    )
    return res


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", default="/mnt/rvplogs", help="directory of shape log JSONL files")
    ap.add_argument("--limit", type=int, default=0, help="stop after N sessions (0 = all)")
    ap.add_argument("--force", action="store_true", help="re-ingest sessions already in S3")
    args = ap.parse_args(argv)

    cfg = get_config()
    store = VoiceStore(cfg)
    store.ensure_bucket()
    embedder = SpeakerEmbedder(cfg.speaker_model_path)

    files = sorted(Path(args.logs).glob("*.jsonl"))
    if args.limit:
        files = files[: args.limit]
    logger.info("shape logs: %d", len(files))

    kept = skipped = failed = 0
    for n, f in enumerate(files, 1):
        try:
            r = ingest_session(f, store, embedder, force=args.force)
        except Exception as e:  # one bad session must not stop the backfill
            logger.warning("%s: %s", f.name, e)
            failed += 1
            continue
        if r.skipped:
            skipped += 1
        else:
            kept += len(r.utterances)
        if n % 25 == 0:
            logger.info("%d/%d  utterances=%d skipped=%d", n, len(files), kept, skipped)

    logger.info("done: %d utterances ingested, %d sessions skipped, %d failed",
                kept, skipped, failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
