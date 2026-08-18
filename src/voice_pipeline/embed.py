"""Speaker embeddings from WeSpeaker's ResNet34 ONNX model.

One 256-dimension vector per utterance, L2-normalised so cosine similarity is
a dot product. Runs on onnxruntime, which this app already carries for the wake
word classifier, so the speaker model adds a file and no new dependency.

Model: Wespeaker/wespeaker-voxceleb-resnet34-LM (VoxCeleb, large-margin
finetuned). Features come from voices.fbank, which reproduces the Kaldi front
end the model was trained on.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from .fbank import SR, fbank

logger = logging.getLogger(__name__)

EMB_DIM = 256

# Below this the model has too little speech to say anything useful. Measured
# on the backfill: under ~0.8 s, same-speaker similarity starts overlapping the
# different-speaker distribution.
MIN_SPEECH_S = 0.8
MIN_FRAMES = 30


class SpeakerEmbedder:
    """Thread-safe wrapper around one ONNX session."""

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"speaker model missing: {self.model_path}. "
                "Run scripts/fetch_speaker_model.sh"
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._sess = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._lock = threading.Lock()
        logger.info("speaker embedder loaded: %s", self.model_path.name)

    def embed(self, pcm: np.ndarray) -> np.ndarray | None:
        """PCM16 mono at 16 kHz -> (256,) unit vector, or None if too short."""
        x = np.asarray(pcm)
        if x.dtype != np.float32 and x.dtype != np.float64:
            x = x.astype(np.float32)
        if x.size < MIN_SPEECH_S * SR:
            return None
        feats = fbank(x)
        if feats.shape[0] < MIN_FRAMES:
            return None
        with self._lock:
            out = self._sess.run(["embs"], {"feats": feats[None, :, :]})[0][0]
        n = float(np.linalg.norm(out))
        if n < 1e-9:
            return None
        return (out / n).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit vectors."""
    return float(np.dot(a, b))


def centroid(vectors: np.ndarray) -> np.ndarray:
    """Mean of unit vectors, renormalised. This is a speaker's gallery entry."""
    m = np.asarray(vectors, dtype=np.float32).mean(axis=0)
    n = float(np.linalg.norm(m))
    return (m / n).astype(np.float32) if n > 1e-9 else m.astype(np.float32)


def pack(vec: np.ndarray) -> str:
    """Embedding -> compact base64 for JSON transport and S3 metadata."""
    import base64

    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode()


def unpack(blob: str) -> np.ndarray:
    import base64

    return np.frombuffer(base64.b64decode(blob), dtype=np.float32)


_embedder: SpeakerEmbedder | None = None
_embedder_lock = threading.Lock()


def get_embedder(model_path: Path) -> SpeakerEmbedder:
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = SpeakerEmbedder(model_path)
    return _embedder
