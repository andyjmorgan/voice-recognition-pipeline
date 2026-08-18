"""Is this one voice, or a room?

One embedding per utterance is only meaningful if one person is speaking. On
the 2026-08-16 backfill that assumption failed badly: of clips 2.5 s and over,
47% contained a stretch the whole-clip embedding did not match (cosine below
0.5), and because the mixed clips are the long ones that was 74% of all the
speech. One 16 s clip swung from 163 Hz to 348 Hz internally.

An averaged embedding does not merely lose the extra voices — it points
somewhere neither speaker lives, and folding it into a centroid moves that
person's voice towards someone else. So mixed clips must never enrol.

This module slides a short window along the audio and reports what it finds:

    purity        the lowest cosine between any window and the whole-clip
                  embedding. Near 1.0 is one voice; near 0 means the stored
                  embedding represents no part of the clip.
    speaker_runs  contiguous stretches that hold together as one voice, so a
                  family conversation can be split into usable pieces rather
                  than discarded. Those pieces are the scarce data: the adults
                  and children who rarely address the robot directly.

What this cannot do is separate people talking at the same instant. A window
covering true overlap belongs to no one, so it fails the run test and is left
out. Genuine overlap needs either an overlap-aware diarizer or the microphone
array's spatial information, which the robot currently discards by sending the
gateway a single channel.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .embed import SpeakerEmbedder
from .fbank import SR

logger = logging.getLogger(__name__)

# 1.5s is the shortest window this model is reliable on, and a speaker change
# lands within one hop of where it really happened.
WINDOW_S = 1.5
HOP_S = 0.5

# A window joins the run in progress if it is at least this close to the run so
# far. Set from the backfill: windows of one speaker sat at 0.75+ against their
# own run, while a change dropped below 0.5.
RUN_JOIN = 0.62

# A run shorter than this is not worth embedding — and a fragment that survives
# a speaker change is exactly the thing that would enrol the wrong person.
MIN_RUN_S = 1.5

# At or above this, the whole-clip embedding speaks for the whole clip.
PURE = 0.60


@dataclass
class SpeakerRun:
    """A contiguous stretch of one voice inside an utterance."""

    start_s: float
    end_s: float
    embedding: np.ndarray
    n_windows: int
    cohesion: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def window_embeddings(
    embedder: SpeakerEmbedder, pcm: np.ndarray
) -> list[tuple[float, np.ndarray]]:
    """-> [(start seconds, unit embedding)] at WINDOW_S / HOP_S."""
    w, h = int(WINDOW_S * SR), int(HOP_S * SR)
    out: list[tuple[float, np.ndarray]] = []
    if len(pcm) < w:
        return out
    for start in range(0, len(pcm) - w + 1, h):
        v = embedder.embed(pcm[start : start + w])
        if v is not None:
            out.append((start / SR, v))
    return out


def purity(
    embedder: SpeakerEmbedder,
    pcm: np.ndarray,
    whole: np.ndarray | None = None,
    windows: list[tuple[float, np.ndarray]] | None = None,
) -> float | None:
    """Lowest agreement between the whole-clip embedding and any window.

    None when the clip is too short to window, which is not a failure: a clip
    under about 2 s cannot hold two turns and is treated as pure.
    """
    if whole is None:
        whole = embedder.embed(pcm)
    if whole is None:
        return None
    if windows is None:
        windows = window_embeddings(embedder, pcm)
    if len(windows) < 2:
        return None
    return round(float(min(float(v @ whole) for _, v in windows)), 3)


def speaker_runs(
    embedder: SpeakerEmbedder,
    pcm: np.ndarray,
    windows: list[tuple[float, np.ndarray]] | None = None,
    join: float = RUN_JOIN,
    min_run_s: float = MIN_RUN_S,
) -> list[SpeakerRun]:
    """Split an utterance into contiguous single-voice stretches.

    Walks the windows in time and keeps extending the current run while each
    new window still matches the run's own centre. The comparison is against
    the run rather than against the previous window alone, so one noisy window
    cannot split a speaker in two.
    """
    if windows is None:
        windows = window_embeddings(embedder, pcm)
    if not windows:
        return []

    runs: list[list[tuple[float, np.ndarray]]] = [[windows[0]]]
    centre = windows[0][1].copy()

    for t, v in windows[1:]:
        if float(v @ centre) >= join:
            runs[-1].append((t, v))
            m = np.mean([x for _, x in runs[-1]], axis=0)
            centre = m / (np.linalg.norm(m) + 1e-9)
        else:
            runs.append([(t, v)])
            centre = v.copy()

    out: list[SpeakerRun] = []
    for pos, members in enumerate(runs):
        start = members[0][0]
        end = members[-1][0] + WINDOW_S
        # A window spans WINDOW_S, so the last window of one run reaches past
        # where the next run begins. Trim to the boundary: the window holding
        # the change belongs to whichever run claimed it, and its audio must
        # not also be cut into the other one.
        if pos + 1 < len(runs):
            end = min(end, runs[pos + 1][0][0])
        if end - start < min_run_s:
            continue
        vecs = np.stack([v for _, v in members])
        m = vecs.mean(axis=0)
        m = m / (np.linalg.norm(m) + 1e-9)
        out.append(
            SpeakerRun(
                start_s=round(start, 2),
                end_s=round(min(end, len(pcm) / SR), 2),
                embedding=m.astype(np.float32),
                n_windows=len(members),
                cohesion=round(float((vecs @ m).mean()), 3),
            )
        )
    return out


def merge_same_voice(runs: list[SpeakerRun], same: float = 0.62) -> list[list[int]]:
    """Group run indices that sound like the same person (A B A -> [[0,2],[1]]).

    Used for counting how many distinct voices a clip holds. The runs stay
    separate as audio; this only says which of them belong together.
    """
    groups: list[list[int]] = []
    centres: list[np.ndarray] = []
    for i, r in enumerate(runs):
        placed = False
        for g, c in enumerate(centres):
            if float(r.embedding @ c) >= same:
                groups[g].append(i)
                m = np.mean([runs[j].embedding for j in groups[g]], axis=0)
                centres[g] = m / (np.linalg.norm(m) + 1e-9)
                placed = True
                break
        if not placed:
            groups.append([i])
            centres.append(r.embedding.copy())
    return groups


def analyse(embedder: SpeakerEmbedder, pcm: np.ndarray) -> dict:
    """Everything the ingest and the runtime need, from one pass of windows."""
    whole = embedder.embed(pcm)
    if whole is None:
        return {"whole": None, "purity": None, "runs": [], "n_voices": 0}

    windows = window_embeddings(embedder, pcm)
    p = purity(embedder, pcm, whole=whole, windows=windows)
    if p is None or p >= PURE:
        # Short, or one voice throughout: the single embedding is the answer.
        return {"whole": whole, "purity": p, "runs": [], "n_voices": 1}

    runs = speaker_runs(embedder, pcm, windows=windows)
    return {
        "whole": whole,
        "purity": p,
        "runs": runs,
        "n_voices": len(merge_same_voice(runs)) if runs else 0,
    }
