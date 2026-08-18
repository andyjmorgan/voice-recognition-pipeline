"""The numpy filterbank must stay identical to Kaldi's.

WeSpeaker's model is trained on Kaldi fbank features. We compute them in numpy
so neither this app nor the robot side has to carry torch, which means the
implementation can drift from the reference with nothing to catch it.

The fixture holds a deterministic waveform and the features torchaudio's
kaldi.fbank produced for it (torchaudio 2.11.0, the same settings embed.py
uses). Regenerate it only when the front end is deliberately changed:

    python -c "...kaldi.fbank(...)"  # see tests/fixtures/README

Tolerance is 2e-3 absolute on log-mel energies. Measured drift on real
utterances is 5e-4, and embeddings agreed to cosine 1.000000 at that level.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_pipeline.fbank import fbank

FIXTURE = Path(__file__).parent / "fixtures" / "fbank_kaldi.npz"


@pytest.fixture(scope="module")
def reference():
    if not FIXTURE.exists():
        pytest.skip(f"fixture missing: {FIXTURE}")
    d = np.load(FIXTURE)
    return d["wav"], d["feats"]


def test_shape_matches_kaldi(reference):
    wav, feats = reference
    assert fbank(wav).shape == feats.shape


def test_values_match_kaldi(reference):
    wav, feats = reference
    mine = fbank(wav)
    assert np.abs(mine - feats).max() < 2e-3


def test_frame_count_follows_snip_edges():
    # Kaldi with snip_edges=True keeps only whole 25 ms frames at a 10 ms hop.
    x = np.zeros(16000, dtype=np.float32)
    assert fbank(x).shape[0] == 1 + (16000 - 400) // 160


def test_short_input_returns_no_frames():
    assert fbank(np.zeros(100, dtype=np.float32)).shape == (0, 80)


def test_cmn_centres_each_dimension(reference):
    wav, _ = reference
    assert np.abs(fbank(wav, cmn=True).mean(axis=0)).max() < 1e-4
    assert np.abs(fbank(wav, cmn=False).mean(axis=0)).max() > 1e-3


def test_scale_invariance_is_not_assumed(reference):
    # Kaldi fbank is computed on int16-scale samples. Feeding it +-1.0 floats
    # shifts every log energy, which is why embed.py never normalises first.
    wav, _ = reference
    quiet = fbank(wav / 32768.0, cmn=False)
    loud = fbank(wav, cmn=False)
    assert np.abs(loud - quiet).max() > 1.0
