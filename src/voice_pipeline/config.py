"""Effective configuration, from the environment only.

Secrets never appear in a file and are masked in /api/admin/config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SR = 16000


def _env_list(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    return tuple(p.strip() for p in raw.split(",") if p.strip())


@dataclass
class Config:
    # --- object store: where every durable thing lives -------------------------
    s3_endpoint: str = field(default_factory=lambda: os.getenv(
        "VOICE_S3_ENDPOINT", "http://192.168.10.11:30833"))
    s3_bucket: str = field(default_factory=lambda: os.getenv(
        "VOICE_S3_BUCKET", "voice-utterances"))
    s3_access_key: str = field(default_factory=lambda: os.getenv("VOICE_S3_ACCESS_KEY", ""))
    s3_secret_key: str = field(default_factory=lambda: os.getenv("VOICE_S3_SECRET_KEY", ""))
    s3_region: str = field(default_factory=lambda: os.getenv("VOICE_S3_REGION", "us-east-1"))

    # Kept as `voice_bucket` too: the lifted store module reads that name.
    @property
    def voice_bucket(self) -> str:
        return self.s3_bucket

    speaker_model_path: Path = field(default_factory=lambda: Path(
        os.getenv("VOICE_MODEL_PATH", "./models/voxceleb_resnet34_LM.onnx")))
    db_path: Path = field(default_factory=lambda: Path(
        os.getenv("VOICE_DB_PATH", "./data/voices.db")))
    web_dir: Path = field(default_factory=lambda: Path(
        os.getenv("VOICE_WEB_DIR", "./web/dist")))

    # Gateway session logs, for the import. Only readable where they are mounted.
    voice_log_dir: Path = field(default_factory=lambda: Path(
        os.getenv("VOICE_LOG_DIR", "/mnt/rvplogs")))

    # --- who the service knows about -------------------------------------------
    # Empty by default: this repository is public and must not carry anyone's
    # name. Set VOICE_SEED_SPEAKERS="Ada,Grace" to pre-create a roster; people
    # can equally be added through the UI at any time.
    seed_speakers: tuple[str, ...] = field(default_factory=lambda: _env_list("VOICE_SEED_SPEAKERS"))

    # --- the gates, calibrated rather than guessed -----------------------------
    # hi: similarity to a speaker's centre needed to file a clip without a human.
    # margin: how far ahead of the runner-up it must be — the test that stops one
    # sibling being filed as the other. Leave-one-out over ~400 human-labelled
    # clips put every wrong-person score at or below 0.43, and three quarters of
    # right-person scores above 0.62.
    assign_hi: float = field(default_factory=lambda: float(os.getenv("VOICE_ASSIGN_HI", "0.50")))
    assign_margin: float = field(default_factory=lambda: float(
        os.getenv("VOICE_ASSIGN_MARGIN", "0.10")))
    # Automatic junk binning, off by default — 0 disables it.
    #
    # It was a nearest-neighbour match against everything already binned, and it
    # worked when the pile was small and mostly television. It does not survive
    # contact with a real one. Recalibrated at 740 binned clips there is no
    # threshold that bins no people at all: even at 0.85, clips of the household
    # land closer to the pile than the gate.
    #
    # The reason is structural rather than a bad number. A junk pile is defined
    # by what is not useful, not by whose voice it is — it accumulates room
    # audio and overlapping speech, both full of the household's own voices. So
    # matching a person against it is partly matching them against themselves,
    # and every clip it wrongly bins puts more of that person into the pile,
    # which makes the next pass worse.
    #
    # Binning is left to a human, who does it in one keystroke. Set a threshold
    # here only if the pile is genuinely all television.
    junk_nn: float = field(default_factory=lambda: float(os.getenv("VOICE_JUNK_NN", "0")))
    cluster_distance: float = field(default_factory=lambda: float(
        os.getenv("VOICE_CLUSTER_DISTANCE", "0.5")))
    purity_min: float = field(default_factory=lambda: float(os.getenv("VOICE_PURITY_MIN", "0.60")))

    # --- streaming -------------------------------------------------------------
    # 1.5 s is the floor: shorter windows disagree with a speaker's own voice more
    # than different people do. 0.5 s hop gives an event twice a second.
    window_s: float = field(default_factory=lambda: float(os.getenv("VOICE_WINDOW_S", "1.5")))
    hop_s: float = field(default_factory=lambda: float(os.getenv("VOICE_HOP_S", "0.5")))

    # --- serving ---------------------------------------------------------------
    http_port: int = field(default_factory=lambda: int(os.getenv("VOICE_HTTP_PORT", "8080")))
    grpc_port: int = field(default_factory=lambda: int(os.getenv("VOICE_GRPC_PORT", "50051")))
    # Anything that changes state needs this. Unset means those routes refuse
    # rather than fall open.
    api_key: str = field(default_factory=lambda: os.getenv("VOICE_API_KEY", ""))
    auto_interval_min: float = field(default_factory=lambda: float(
        os.getenv("VOICE_AUTO_INTERVAL_MIN", "15")))

    def masked(self) -> dict:
        def mask(v: str) -> str:
            return f"<set, {len(v)} chars>" if v else "<unset>"

        return {
            "s3_endpoint": self.s3_endpoint,
            "s3_bucket": self.s3_bucket,
            "s3_access_key": mask(self.s3_access_key),
            "s3_secret_key": mask(self.s3_secret_key),
            "api_key": mask(self.api_key),
            "speaker_model_path": str(self.speaker_model_path),
            "db_path": str(self.db_path),
            "voice_log_dir": str(self.voice_log_dir),
            "seed_speakers": list(self.seed_speakers),
            "assign_hi": self.assign_hi,
            "assign_margin": self.assign_margin,
            "junk_nn": self.junk_nn,
            "cluster_distance": self.cluster_distance,
            "purity_min": self.purity_min,
            "window_s": self.window_s,
            "hop_s": self.hop_s,
            "auto_interval_min": self.auto_interval_min,
        }


_cfg: Config | None = None


def get_config() -> Config:
    global _cfg
    if _cfg is None:
        _cfg = Config()
    return _cfg
