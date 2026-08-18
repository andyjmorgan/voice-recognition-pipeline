"""Kaldi-compatible 80-bin log-mel filterbank, in numpy.

WeSpeaker's models are trained on Kaldi fbank features, so the front end has to
match Kaldi bit-for-bit or the embeddings drift. This is a direct port of the
path torchaudio.compliance.kaldi.fbank takes for our settings, written in numpy
so neither this app nor the speaker-id service has to carry torch.

tests/test_fbank_parity.py checks it against torchaudio to 1e-3 and asserts the
resulting speaker embeddings agree to cosine 0.9999.

Settings fixed to WeSpeaker's: 25 ms window, 10 ms shift, hamming, no dither,
80 mel bins from 20 Hz to Nyquist, power spectrum, natural log.
"""

from __future__ import annotations

import numpy as np

SR = 16000
FRAME_LENGTH_MS = 25
FRAME_SHIFT_MS = 10
NUM_MEL_BINS = 80
LOW_FREQ = 20.0
PREEMPH = 0.97
EPS = float(np.finfo(np.float32).eps)


def _mel(f: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + f / 700.0)


def _mel_banks(n_fft: int, sample_rate: int = SR, num_bins: int = NUM_MEL_BINS) -> np.ndarray:
    """Triangular mel filters over the FFT bins, as Kaldi builds them.

    Kaldi places bin centres on a uniform mel grid and defines each filter by
    its neighbours' centres, so the first and last bins are half triangles.
    """
    num_fft_bins = n_fft // 2
    nyquist = 0.5 * sample_rate
    high_freq = nyquist

    mel_low, mel_high = _mel(LOW_FREQ), _mel(high_freq)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)

    fft_freqs = np.arange(num_fft_bins) * (sample_rate / n_fft)
    fft_mel = _mel(fft_freqs)

    banks = np.zeros((num_bins, num_fft_bins), dtype=np.float64)
    for b in range(num_bins):
        left = mel_low + b * mel_delta
        centre = left + mel_delta
        right = centre + mel_delta
        up = (fft_mel - left) / (centre - left)
        down = (right - fft_mel) / (right - centre)
        banks[b] = np.maximum(0.0, np.minimum(up, down))
    return banks


_BANK_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _banks_for(n_fft: int, sample_rate: int, num_bins: int) -> np.ndarray:
    key = (n_fft, sample_rate, num_bins)
    if key not in _BANK_CACHE:
        _BANK_CACHE[key] = _mel_banks(n_fft, sample_rate, num_bins)
    return _BANK_CACHE[key]


def fbank(
    samples: np.ndarray,
    sample_rate: int = SR,
    num_mel_bins: int = NUM_MEL_BINS,
    cmn: bool = True,
) -> np.ndarray:
    """-> (frames, num_mel_bins) float32.

    Args:
        samples: mono waveform on the int16 amplitude scale, as Kaldi expects
                 (a float array whose values run to +-32768, not +-1.0).
        cmn: subtract the per-utterance mean, which is what WeSpeaker does
             before the model sees the features.
    """
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    win_len = int(sample_rate * FRAME_LENGTH_MS / 1000)  # 400
    win_shift = int(sample_rate * FRAME_SHIFT_MS / 1000)  # 160

    if len(x) < win_len:
        return np.zeros((0, num_mel_bins), dtype=np.float32)

    # snip_edges=True: only whole frames, no padding at the ends.
    num_frames = 1 + (len(x) - win_len) // win_shift
    idx = np.arange(win_len)[None, :] + win_shift * np.arange(num_frames)[:, None]
    frames = x[idx]

    # Kaldi order: remove DC, then pre-emphasise, then window.
    frames = frames - frames.mean(axis=1, keepdims=True)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - PREEMPH * prev

    n = np.arange(win_len)
    window = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (win_len - 1))  # hamming
    frames = frames * window

    n_fft = 1
    while n_fft < win_len:  # round_to_power_of_two
        n_fft *= 2

    spec = np.fft.rfft(frames, n=n_fft)
    power = (spec.real**2 + spec.imag**2)[:, :n_fft // 2]  # Kaldi drops Nyquist

    banks = _banks_for(n_fft, sample_rate, num_mel_bins)
    energies = power @ banks.T
    feats = np.log(np.maximum(energies, EPS))

    if cmn:
        feats = feats - feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)
