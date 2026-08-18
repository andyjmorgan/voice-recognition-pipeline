"""Score the gallery against its own labels.

Every threshold in this service was set by this measurement rather than by
judgement, and the same measurement is the regression test: if a change makes
the system worse at telling these people apart, the wrong-attribution count
moves and nothing else needs to be inspected to know it.

Leave-one-out: each labelled clip is scored against speaker centres built
WITHOUT it, so a clip is never compared against a centre it helped define.
"""

from __future__ import annotations

import numpy as np

from .db import Db


def _centre(vectors: np.ndarray) -> np.ndarray:
    m = vectors.mean(axis=0)
    return m / (np.linalg.norm(m) + 1e-9)


def evaluate(db: Db, purity_min: float = 0.60,
             sweep_hi: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
             sweep_margin: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)) -> dict:
    """-> distributions, the per-pair confusion table, and a threshold sweep."""
    rows = db.query(
        "SELECT u.emb, u.speaker_id FROM utterance u JOIN speaker s USING(speaker_id) "
        "WHERE s.kind='person' AND u.emb IS NOT NULL AND u.assign_source='human' "
        "AND (u.purity IS NULL OR u.purity >= ?)",
        (purity_min,),
    )
    if len(rows) < 4:
        return {"error": "not enough human-labelled clips to evaluate", "clips": len(rows)}

    X = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
    y = np.array([r["speaker_id"] for r in rows])
    names = sorted(set(y))
    counts = {n: int((y == n).sum()) for n in names}

    right, wrong, pairs = [], [], {}
    for i in range(len(y)):
        best_self, best_other = None, -1.0
        for sp in names:
            mask = y == sp
            mask[i] = False
            if not mask.any():
                continue
            score = float(X[i] @ _centre(X[mask]))
            if sp == y[i]:
                best_self = score
            else:
                best_other = max(best_other, score)
                if score >= (best_self if best_self is not None else -1):
                    pairs[(y[i], sp)] = pairs.get((y[i], sp), 0) + 1
        if best_self is None:
            continue
        right.append(best_self)
        wrong.append(best_other)

    right_a, wrong_a = np.array(right), np.array(wrong)
    margin = right_a - wrong_a

    sweep = []
    for hi in sweep_hi:
        for mg in sweep_margin:
            fires = int(((right_a >= hi) & (margin >= mg)).sum())
            bad = int(((wrong_a >= hi) & (-margin >= mg)).sum())
            sweep.append({"hi": hi, "margin": mg,
                          "auto_share": round(fires / len(right_a), 3), "wrong": bad})
    clean = [s for s in sweep if s["wrong"] == 0]
    widest = max(clean, key=lambda s: s["auto_share"]) if clean else None

    # Which two voices sit closest — the pair most at risk of being confused.
    centres = {n: _centre(X[y == n]) for n in names}
    closest = None
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sim = float(centres[a] @ centres[b])
            if closest is None or sim > closest["similarity"]:
                closest = {"a": a, "b": b, "similarity": round(sim, 3)}

    def pct(a, p):
        return round(float(np.percentile(a, p)), 3)

    return {
        "clips": len(right_a),
        "per_speaker": counts,
        "right_person": {"p10": pct(right_a, 10), "p25": pct(right_a, 25),
                         "median": pct(right_a, 50), "p75": pct(right_a, 75)},
        "wrong_person": {"median": pct(wrong_a, 50), "p90": pct(wrong_a, 90),
                         "p99": pct(wrong_a, 99), "max": round(float(wrong_a.max()), 3)},
        # The headline: a clip that lands closer to somebody else than to itself.
        "wrong_wins": int((margin <= 0).sum()),
        "closest_pair": closest,
        "confusions": [{"clip_is": a, "closer_to": b, "n": n} for (a, b), n in
                       sorted(pairs.items(), key=lambda kv: -kv[1])[:10]],
        "sweep": sweep,
        "widest_clean_gates": widest,
    }
