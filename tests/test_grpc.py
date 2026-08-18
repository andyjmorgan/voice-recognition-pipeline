"""The gateway's contract.

What matters here is not that a name comes back — that is the model's job and is
tested elsewhere — but that the stream keeps its promises: an event every hop,
a refusal without a key, and silence rather than a guess when it cannot tell.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_pipeline.config import Config
from voice_pipeline.db import Db
from voice_pipeline.grpc_server import VoiceRecognitionService

FIXTURES = Path(__file__).parent / "fixtures"
MODEL = Path(__file__).resolve().parents[1] / "models" / "voxceleb_resnet34_LM.onnx"


def voice(name: str) -> np.ndarray:
    p = FIXTURES / f"{name}.wav"
    if not p.exists():
        pytest.skip(f"fixture missing: {p}")
    with wave.open(str(p), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")


class FakeContext:
    """Minimal servicer context: records an abort instead of raising grpc guts."""

    def __init__(self, metadata=None):
        self.metadata = metadata or {}
        self.aborted = None

    def invocation_metadata(self):
        return tuple(self.metadata.items())

    def abort(self, code, details):
        self.aborted = (code, details)
        raise RuntimeError(f"aborted: {code} {details}")


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_API_KEY", "k")
    cfg = Config()
    cfg.speaker_model_path = MODEL
    return VoiceRecognitionService(Db(tmp_path / "t.db"), cfg)


async def chunks(pcm: np.ndarray, ms: int = 200):
    from voice_pipeline.gen.voice.v1 import recognition_pb2 as pb

    step = 16 * ms
    yield pb.AudioChunk(session_id="s1")
    for i in range(0, len(pcm), step):
        yield pb.AudioChunk(pcm=pcm[i:i + step].tobytes(), offset_ms=int(i / 16))


async def collect(svc, pcm, key="k"):
    ctx = FakeContext({"x-api-key": key})
    return [e async for e in svc.Stream(chunks(pcm), ctx)]


@pytest.mark.asyncio
async def test_the_stream_emits_an_event_every_hop(svc):
    if not MODEL.exists():
        pytest.skip("speaker model not fetched")
    pcm = voice("voice_a")
    events = await collect(svc, pcm)
    # 4.5s of audio, 1.5s window, 0.5s hop -> one event per hop after the first
    # window has filled.
    assert len(events) >= 5
    ends = [e.window_end_ms for e in events]
    assert ends == sorted(ends), "events must arrive in order"
    assert all(e.window_end_ms <= len(pcm) / 16 + 1 for e in events)


@pytest.mark.asyncio
async def test_an_empty_gallery_names_nobody_rather_than_guessing(svc):
    if not MODEL.exists():
        pytest.skip("speaker model not fetched")
    events = await collect(svc, voice("voice_a"))
    assert events, "it should still report windows"
    assert all(e.speaker == "" for e in events), "no gallery means no name, not a guess"


@pytest.mark.asyncio
async def test_the_stream_refuses_without_a_key(svc):
    with pytest.raises(RuntimeError, match="UNAUTHENTICATED"):
        await collect(svc, voice("voice_a"), key="wrong")


@pytest.mark.asyncio
async def test_audio_shorter_than_a_window_yields_nothing(svc):
    if not MODEL.exists():
        pytest.skip("speaker model not fetched")
    events = await collect(svc, voice("voice_a")[: 16000])  # 1s, under the 1.5s floor
    assert events == []
