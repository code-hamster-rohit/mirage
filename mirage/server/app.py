"""Mirage HTTP API + static single-page app.

Run with ``python -m mirage serve`` (binds 127.0.0.1:7860 by default).
"""

from __future__ import annotations

import hmac
import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mirage import __version__
from mirage.audio.frontend import ClipInput, FrontEndError
from mirage.config import DEFAULT_PRESET, PRESETS, MirageConfig, load_config
from mirage.engine import MirageEngine, SynthesisOptions
from mirage.safety.consent import (CONSENT_STATEMENT, CONSENT_VERSION, RELATIONSHIPS, SPOKEN_CONSENT_TEMPLATE,
                                   ConsentError, ConsentRecord)
from mirage.server.store import CartridgeStore, JobManager, OutputStore
from mirage.speaker.cartridge import CartridgeError
from mirage.utils.log import get_logger

log = get_logger("mirage.server")
STATIC = Path(__file__).parent / "static"
MAX_FILES, MAX_FILE_MB, MAX_TEXT = 10, 25, 5000
ADVANCED_KEYS = {"nfe_steps": (4, 64, int), "cfg_strength": (0.0, 5.0, float), "speed": (0.5, 2.0, float),
                 "steer_strength": (0.0, 1.0, float), "steer_final": (0.0, 1.0, float),
                 "candidates": (1, 5, int)}  # best-of-N takes per chunk (a gate option, not an MSFS one)
CHOICE_KEYS = {"steer_mode": ("none", "window", "frame_ellipsoid", "frame_orthogonal"),
               "anchor_schedule": ("full", "cyclic", "stochastic"), "weighting": ("quality", "uniform")}


class SynthesisRequest(BaseModel):
    cartridge_id: str
    text: str = Field(..., min_length=1, max_length=MAX_TEXT)
    preset: str = DEFAULT_PRESET
    seed: int | None = None
    gate: bool = True
    advanced: dict = Field(default_factory=dict)


class TranscriptUpdate(BaseModel):
    text: str = Field(..., min_length=1, max_length=400)


def _sanitize_advanced(adv: dict) -> dict:
    out = {}
    for k, v in (adv or {}).items():
        if k in ADVANCED_KEYS and v not in (None, ""):
            lo, hi, typ = ADVANCED_KEYS[k]
            out[k] = min(max(typ(v), lo), hi)
        elif k in CHOICE_KEYS and v in CHOICE_KEYS[k]:
            out[k] = v
    return out


def create_app(cfg: MirageConfig | None = None, engine: MirageEngine | None = None, warmup: bool = True,
               api_token: str | None = None) -> FastAPI:
    """Build the app. If ``api_token`` (or $MIRAGE_API_TOKEN) is set, every /api route except /api/health
    requires ``Authorization: Bearer <token>`` or the ``mirage_token`` cookie set by the web UI."""
    cfg = cfg or load_config()
    engine = engine or MirageEngine(cfg)
    token = api_token if api_token is not None else os.environ.get("MIRAGE_API_TOKEN") or None
    persist = Path(cfg.home) / "cartridges" if cfg.safety.persist_cartridges else None
    store = CartridgeStore(engine.secret, persist, on_delete=engine.forget)
    jobs = JobManager()
    outputs = OutputStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warmup and os.environ.get("MIRAGE_NO_WARMUP") != "1":
            jobs.submit("warmup", lambda progress: engine.warmup())
        yield

    app = FastAPI(title="Mirage", version=__version__, lifespan=lifespan,
                  description="Consent-first few-shot voice cloning (F5-TTS + Multi-Clip Subspace Flow Steering)")
    app.state.engine, app.state.store, app.state.jobs, app.state.outputs = engine, store, jobs, outputs

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        path = request.url.path
        if token and path.startswith("/api/") and path != "/api/health":
            auth = request.headers.get("authorization", "")
            supplied = auth[7:] if auth.lower().startswith("bearer ") else request.cookies.get("mirage_token", "")
            if not hmac.compare_digest(supplied.encode(), token.encode()):
                return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    # ---------------------------------------------------------------- meta
    @app.get("/api/health")
    def health():
        return {**engine.status(), "auth_required": bool(token)}

    @app.get("/api/config")
    def config():
        return {"version": __version__, "consent": {"statement": CONSENT_STATEMENT, "version": CONSENT_VERSION,
                                                     "relationships": RELATIONSHIPS,
                                                     "spoken_template": SPOKEN_CONSENT_TEMPLATE,
                                                     "spoken_required": cfg.safety.require_spoken_consent},
                "presets": PRESETS, "limits": {"max_files": MAX_FILES, "max_file_mb": MAX_FILE_MB, "max_text": MAX_TEXT,
                                               "max_anchors": cfg.frontend.max_anchors,
                                               "max_anchor_sec": cfg.frontend.max_anchor_sec},
                "advanced": {"ranges": {k: v[:2] for k, v in ADVANCED_KEYS.items()}, "choices": CHOICE_KEYS},
                "defaults": {"nfe_steps": cfg.msfs.nfe_steps, "cfg_strength": cfg.msfs.cfg_strength,
                             "speed": cfg.msfs.speed, "steer_strength": cfg.msfs.steer_strength,
                             "steer_final": cfg.msfs.steer_final, "steer_mode": cfg.msfs.steer_mode,
                             "anchor_schedule": cfg.msfs.anchor_schedule, "candidates": cfg.gate.candidates,
                             "take_budget": cfg.gate.take_budget},
                "default_preset": DEFAULT_PRESET,
                "watermark_mandatory": True, "cartridge_ttl_hours": cfg.safety.cartridge_ttl_hours}

    # ------------------------------------------------------------ jobs
    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job")
        return job.public()

    # ------------------------------------------------------- cartridges
    @app.post("/api/cartridges")
    async def create_cartridge(files: list[UploadFile] = File(...), consent: str = Form(...),
                               relationship: str = Form("self"), label: str = Form(""),
                               transcripts: str = Form("[]"), consent_audio: UploadFile | None = File(None)):
        if consent.lower() not in ("true", "1", "yes", "on"):
            raise HTTPException(403, "Consent is required: confirm the consent statement first.")
        spoken = None
        if consent_audio is not None:
            spoken = await consent_audio.read(MAX_FILE_MB * 2**20 + 1)
            if len(spoken) > MAX_FILE_MB * 2**20:
                raise HTTPException(413, "Consent recording is too large")
        if cfg.safety.require_spoken_consent and not spoken:
            raise HTTPException(403, "This server requires the speaker to record the consent sentence.")
        if not files or len(files) > MAX_FILES:
            raise HTTPException(400, f"Upload between 1 and {MAX_FILES} clips")
        try:
            texts = json.loads(transcripts or "[]")
        except json.JSONDecodeError:
            texts = []
        clips = []
        for i, f in enumerate(files):
            data = await f.read(MAX_FILE_MB * 2**20 + 1)
            if len(data) > MAX_FILE_MB * 2**20:
                raise HTTPException(413, f"{f.filename}: larger than {MAX_FILE_MB} MB")
            text = texts[i] if i < len(texts) and isinstance(texts[i], str) else None
            clips.append(ClipInput(data=data, name=(f.filename or f"clip{i + 1}")[:80], transcript=text))
        try:
            record = ConsentRecord.create(True, label or "my voice", relationship)
        except ConsentError as exc:
            raise HTTPException(403, str(exc)) from exc

        def work(progress):
            try:
                cart, _ = engine.onboard(clips, record, label or None, progress=progress, consent_audio=spoken)
            finally:
                for c in clips:  # drop the uploaded bytes as soon as onboarding ends
                    c.data = b""
            store.add(cart)
            return cart.summary()

        return {"job_id": jobs.submit("onboard", work).id}

    @app.get("/api/cartridges")
    def list_cartridges():
        return [{"id": c.id, "label": c.label, "created_at": c.created_at, "expires_at": c.expires_at,
                 "n_anchors": len(c.anchors), "size_kb": round(c.size_bytes() / 1024, 1)} for c in store.list()]

    def _get(cid: str):
        cart = store.get(cid)
        if cart is None:
            raise HTTPException(404, "Voice cartridge not found (it may have expired or been deleted)")
        return cart

    @app.get("/api/cartridges/{cid}")
    def get_cartridge(cid: str):
        return _get(cid).summary()

    @app.patch("/api/cartridges/{cid}/anchors/{index}")
    def update_anchor(cid: str, index: int, body: TranscriptUpdate):
        cart = _get(cid)
        if not 0 <= index < len(cart.anchors):
            raise HTTPException(404, "No such anchor")
        engine.update_transcript(cart, index, body.text)
        store.add(cart)
        return cart.summary()

    @app.delete("/api/cartridges/{cid}")
    def delete_cartridge(cid: str):
        if not store.delete(cid):  # also evicts the engine's GPU prompt cache (on_delete hook)
            raise HTTPException(404, "Voice cartridge not found")
        return {"deleted": cid, "purged": True}

    @app.get("/api/cartridges/{cid}/export")
    def export_cartridge(cid: str):
        cart = _get(cid)
        data = cart.to_bytes(engine.secret)
        safe = "".join(ch for ch in cart.label if ch.isalnum() or ch in "-_")[:40] or "voice"
        return Response(data, media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{safe}-{cart.id}.mirage"'})

    @app.post("/api/cartridges/import")
    async def import_cartridge(file: UploadFile = File(...)):
        data = await file.read(32 * 2**20)
        try:
            cart = store.import_bytes(data)
        except (CartridgeError, ConsentError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return cart.summary()

    # -------------------------------------------------------- synthesis
    @app.post("/api/synthesize")
    def synthesize(req: SynthesisRequest):
        cart = _get(req.cartridge_id)
        if req.preset not in PRESETS:
            raise HTTPException(400, f"preset must be one of {sorted(PRESETS)}")
        adv = _sanitize_advanced(req.advanced)
        candidates = adv.pop("candidates", None)
        opts = SynthesisOptions(preset=req.preset, msfs=adv, gate=req.gate, seed=req.seed, watermark=True,
                                candidates=candidates)

        def work(progress):
            res = engine.synthesize(cart, req.text, opts, progress=progress)
            oid = uuid.uuid4().hex[:16]
            outputs.put(oid, res.wav_bytes, res.manifest)
            return {"output_id": oid, "audio_url": f"/api/outputs/{oid}.wav",
                    "manifest_url": f"/api/outputs/{oid}/manifest", "report": res.report}

        return {"job_id": jobs.submit("synthesize", work).id}

    @app.get("/api/outputs/{oid}.wav")
    def output_audio(oid: str):
        item = outputs.get(oid)
        if item is None:
            raise HTTPException(404, "Output expired")
        return Response(item[0], media_type="audio/wav",
                        headers={"Content-Disposition": f'inline; filename="mirage-{oid}.wav"',
                                 "X-Mirage-Disclosure": "AI-generated speech"})

    @app.get("/api/outputs/{oid}/manifest")
    def output_manifest(oid: str):
        item = outputs.get(oid)
        if item is None:
            raise HTTPException(404, "Output expired")
        return JSONResponse(item[1], headers={"Content-Disposition": f'attachment; filename="mirage-{oid}.json"'})

    # ----------------------------------------------------------- detect
    @app.post("/api/detect")
    async def detect(file: UploadFile = File(...)):
        data = await file.read(MAX_FILE_MB * 2**20 + 1)
        if len(data) > MAX_FILE_MB * 2**20:
            raise HTTPException(413, f"File larger than {MAX_FILE_MB} MB")
        return {"job_id": jobs.submit("detect", lambda progress: engine.detect(data)).id}

    @app.exception_handler(FrontEndError)
    async def _fe_error(_, exc: FrontEndError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    # ----------------------------------------------------------- static
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(host: str = "127.0.0.1", port: int = 7860, cfg: MirageConfig | None = None,
          api_token: str | None = None) -> None:
    import uvicorn

    token = api_token or os.environ.get("MIRAGE_API_TOKEN")
    if host not in ("127.0.0.1", "localhost") and not token:
        log.warning("Serving on %s WITHOUT authentication: anyone who can reach this address can use the voice "
                    "cloner. Set --token or MIRAGE_API_TOKEN (and use TLS) before exposing it.", host)
    uvicorn.run(create_app(cfg, api_token=token), host=host, port=port, log_level="info")
