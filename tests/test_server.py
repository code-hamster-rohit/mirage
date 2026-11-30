"""HTTP API wiring with a stub engine (no neural models)."""

import time

import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from mirage.audio.io import encode_wav  # noqa: E402
from mirage.config import MirageConfig  # noqa: E402
from mirage.server.app import create_app  # noqa: E402
from tests.test_cartridge import make_cartridge  # noqa: E402


class StubEngine:
    secret = b"s" * 32

    def status(self):
        return {"version": "test", "device": "cpu", "loaded": {"f5_tts": True, "vocos": True}}

    def onboard(self, clips, consent, label=None, progress=None, consent_audio=None):
        assert clips and consent.attested
        if progress:
            progress("Analysing", 0.5)
        cart = make_cartridge()
        cart.label = label or "stub"
        if consent_audio:
            consent.spoken = {"verified": True, "wer": 0.0, "similarity": 0.8, "reasons": []}
        cart.consent = consent
        return cart, None

    def update_transcript(self, cart, i, text):
        cart.anchors[i].text = text

    def synthesize(self, cart, text, opts, progress=None):
        assert opts.watermark is True  # the API cannot disable watermarking
        StubEngine.last_options = opts

        class R:
            wav_bytes = encode_wav(np.zeros(2400, np.float32), 24000, {"comment": "AI-GENERATED SPEECH"})
            manifest = {"disclosure": "AI-GENERATED SPEECH"}
            report = {"text": text, "chunks": [], "metrics": {"rtf": 0.5}, "watermark": {"verified": True}}

        return R()

    def detect(self, data):
        return {"watermark": {"detected": False, "score": 0.0}, "metadata": {}, "duration_sec": 0.1,
                "disclosed_as_ai": False}

    def forget(self, cid):
        pass


def wait(client, job_id):
    for _ in range(200):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


@pytest.fixture
def client(tmp_path):
    app = create_app(MirageConfig(home=str(tmp_path)), engine=StubEngine(), warmup=False)
    with TestClient(app) as c:
        yield c


def test_index_and_config(client):
    assert "Mirage" in client.get("/").text
    cfg = client.get("/api/config").json()
    assert cfg["watermark_mandatory"] and "permission" in cfg["consent"]["statement"]
    assert client.get("/static/app.js").status_code == 200


def test_consent_is_enforced(client):
    r = client.post("/api/cartridges", files=[("files", ("a.wav", b"RIFF", "audio/wav"))], data={"consent": "false"})
    assert r.status_code == 403


def test_full_flow(client):
    r = client.post("/api/cartridges", files=[("files", ("a.wav", b"RIFF....", "audio/wav"))],
                    data={"consent": "true", "relationship": "self", "label": "Me"})
    job = wait(client, r.json()["job_id"])
    assert job["status"] == "done" and job["result"]["label"] == "Me"
    cid = job["result"]["id"]
    assert client.get("/api/cartridges").json()[0]["id"] == cid
    upd = client.patch(f"/api/cartridges/{cid}/anchors/0", json={"text": "fixed words"}).json()
    assert upd["anchors"][0]["text"] == "fixed words"
    exported = client.get(f"/api/cartridges/{cid}/export")
    assert exported.status_code == 200 and exported.content.startswith(b"MIRAGE-CARTRIDGE")
    s = client.post("/api/synthesize", json={"cartridge_id": cid, "text": "hello", "advanced": {"nfe_steps": 999,
                                                                                                "steer_mode": "bogus",
                                                                                                "candidates": 9}})
    res = wait(client, s.json()["job_id"])["result"]
    opts = StubEngine.last_options
    assert opts.preset == "quality"  # the most faithful preset is the default
    assert opts.candidates == 5 and "candidates" not in opts.msfs  # best-of-N goes to the gate, clamped to 1..5
    assert opts.msfs == {"nfe_steps": 64}
    audio = client.get(res["audio_url"])
    assert audio.headers["content-type"] == "audio/wav" and audio.headers["x-mirage-disclosure"]
    assert client.delete(f"/api/cartridges/{cid}").json()["purged"]
    assert client.get(f"/api/cartridges/{cid}").status_code == 404
    imported = client.post("/api/cartridges/import", files=[("file", ("v.mirage", exported.content))]).json()
    assert imported["id"] == cid


def test_spoken_consent_flow(client):
    r = client.post("/api/cartridges", files=[("files", ("a.wav", b"RIFF....", "audio/wav")),
                                              ("consent_audio", ("consent.wav", b"RIFF....", "audio/wav"))],
                    data={"consent": "true", "label": "Me"})
    cart = wait(client, r.json()["job_id"])["result"]
    assert cart["consent"]["verification"] == "spoken-verified"
    assert "{name}" in client.get("/api/config").json()["consent"]["spoken_template"]


def test_spoken_consent_can_be_required(tmp_path):
    cfg = MirageConfig(home=str(tmp_path))
    cfg.safety.require_spoken_consent = True
    with TestClient(create_app(cfg, engine=StubEngine(), warmup=False)) as c:
        r = c.post("/api/cartridges", files=[("files", ("a.wav", b"RIFF", "audio/wav"))], data={"consent": "true"})
        assert r.status_code == 403 and "consent sentence" in r.json()["detail"]


def test_api_token(tmp_path):
    app = create_app(MirageConfig(home=str(tmp_path)), engine=StubEngine(), warmup=False, api_token="s3cret")
    with TestClient(app) as c:
        assert c.get("/api/health").json()["auth_required"] is True  # liveness stays open
        assert c.get("/").status_code == 200  # the UI loads and asks for the token
        assert c.get("/api/config").status_code == 401
        assert c.get("/api/config", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get("/api/config", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        c.cookies.set("mirage_token", "s3cret")
        assert c.get("/api/cartridges").status_code == 200


def test_advanced_options_are_sanitised():
    from mirage.server.app import _sanitize_advanced

    out = _sanitize_advanced({"nfe_steps": 999, "steer_mode": "bogus", "anchor_schedule": "cyclic", "x": 1})
    assert out == {"nfe_steps": 64, "anchor_schedule": "cyclic"}
