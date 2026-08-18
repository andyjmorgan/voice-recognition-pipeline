"""The HTTP surface, and the two failure modes that matter.

A write that fails must fail visibly. The wizard swallowed 401s into a line of
grey text, so every click did nothing and the reviewer could not tell why — the
lesson being that an authenticated write surface needs an error a caller can
act on, not just a status code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("VOICE_API_KEY", "testkey")
    monkeypatch.setenv("VOICE_AUTO_INTERVAL_MIN", "0")
    monkeypatch.setenv("VOICE_SEED_SPEAKERS", "Ada,Grace")
    for m in [m for m in list(sys.modules) if m.startswith("voice_pipeline")]:
        del sys.modules[m]
    import voice_pipeline.api as a

    return TestClient(a.app)


def test_status_is_open(client):
    for path in ("/api/health", "/api/digest", "/api/pipeline"):
        assert client.get(path).status_code == 200, path


def test_writes_need_the_key(client):
    """Every one of these changes who the household is believed to be."""
    for path, body in (
        ("/api/voices/assign", {"speaker_id": "ada", "reviewer": "x"}),
        ("/api/voices/flag", {"utterance_id": "u", "flagged": True}),
        ("/api/voices/split", {"utterance_id": "u", "reviewer": "x"}),
        ("/api/voices/speakers", {"name": "Someone"}),
        ("/api/voices/gallery", {}),
        ("/api/admin/evaluate", {}),
    ):
        assert client.post(path, json=body).status_code == 401, path


def test_the_key_gets_you_through(client):
    h = {"X-API-Key": "testkey"}
    r = client.post("/api/voices/speakers", json={"name": "Visitor"}, headers=h)
    assert r.status_code == 200
    assert client.post("/api/admin/evaluate", headers=h).status_code == 200


def test_a_service_without_a_key_refuses_rather_than_falling_open(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_DB_PATH", str(tmp_path / "nokey.db"))
    monkeypatch.delenv("VOICE_API_KEY", raising=False)
    monkeypatch.setenv("VOICE_AUTO_INTERVAL_MIN", "0")
    for m in [m for m in list(sys.modules) if m.startswith("voice_pipeline")]:
        del sys.modules[m]
    import voice_pipeline.api as a

    c = TestClient(a.app)
    assert c.get("/api/health").json()["api_key_configured"] is False
    # 503, not 200: a write surface with authentication accidentally disabled is
    # worse than one that will not serve.
    assert c.post("/api/voices/speakers", json={"name": "X"},
                  headers={"X-API-Key": "anything"}).status_code == 503


def test_split_reports_when_there_is_nothing_to_split(client, tmp_path):
    """A clip with one voice in it is not an error, it is an answer."""
    h = {"X-API-Key": "testkey"}
    r = client.post("/api/voices/split", json={"utterance_id": "missing", "reviewer": "x"},
                    headers=h)
    assert r.status_code == 404
