"""Median fundamental frequency of an utterance, by autocorrelation.

Pitch is not used to decide who is speaking — the embedding does that. It is
here because it is the one number that makes a cluster legible to a human at a
glance: adults sit near 100-240 Hz and young children run 250-400 Hz, so the
review UI can show why two groups are not the same person.
"""

from __future__ import annotations

import numpy as np

SR = 16000
F0_MIN = 70.0
F0_MAX = 400.0
FRAME_S = 0.04
HOP_S = 0.01
RMS_FLOOR = 0.01
VOICED_AC = 0.35
MIN_VOICED_FRAMES = 5


def f0_median(pcm: np.ndarray) -> float | None:
    """PCM16 mono 16 kHz -> median f0 in Hz over voiced frames, or None."""
    x = np.asarray(pcm, dtype=np.float32)
    if x.size == 0:
        return None
    if np.abs(x).max() > 1.5:  # int16 scale -> normalise
        x = x / 32768.0

    win, hop = int(FRAME_S * SR), int(HOP_S * SR)
    lo, hi = int(SR / F0_MAX), int(SR / F0_MIN)
    vals: list[float] = []

    for s in range(0, max(1, len(x) - win), hop):
        fr = x[s : s + win]
        if fr.size < win or np.sqrt(np.mean(fr**2)) < RMS_FLOOR:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, mode="full")[fr.size - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lo:hi]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        if seg[k] < VOICED_AC:  # unvoiced, or noise with no periodicity
            continue
        vals.append(SR / (lo + k))

    if len(vals) < MIN_VOICED_FRAMES:
        return None
    return round(float(np.median(vals)), 1)
