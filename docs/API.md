# Mirage HTTP API

The server (`python -m mirage serve`) binds `127.0.0.1:7860` by default and serves the web app at `/`.
Interactive OpenAPI docs are available at `/docs`. Model work runs on a single worker thread; long operations
return a `job_id` that you poll.

## Authentication

Off by default (localhost). Start the server with `--token <secret>` or `MIRAGE_API_TOKEN=<secret>` to require
`Authorization: Bearer <secret>` (or the `mirage_token` cookie, which the web UI sets after prompting once) on every
`/api/*` route except `/api/health`. Tokens are compared in constant time. Put the server behind TLS when exposing it.

## Jobs

`GET /api/jobs/{job_id}` →

```json
{"id": "3f2a9c1b7d4e", "kind": "synthesize", "status": "running", "stage": "Chunk 1/2", "progress": 0.42,
 "error": null, "result": null}
```

`status` is `queued | running | done | error`; `result` is filled when `done`.

## Meta

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | device, GPU, which models are loaded |
| GET | `/api/config` | consent statement + version, presets, limits, advanced-option ranges |

## Voice cartridges

| Method | Path | Description |
|---|---|---|
| POST | `/api/cartridges` | multipart: `files[]` (1–10 audio clips, ≤25 MB each), `consent=true` (required), `relationship=self\|authorized`, `label` (speaker's name), `transcripts` (JSON list, optional, aligned with files), `consent_audio` (optional recording of the speaker reading the consent sentence from `/api/config` → `consent.spoken_template`) → `{job_id}`; job result = cartridge summary incl. `consent.verification` (`self-attested` \| `spoken-verified`) |
| GET | `/api/cartridges` | list (id, label, created/expiry, anchors, size) |
| GET | `/api/cartridges/{id}` | full summary: anchors (transcript, weight, SNR, F0…), subspace (rank, energy, radius), pitch range, size |
| PATCH | `/api/cartridges/{id}/anchors/{k}` | JSON `{"text": "..."}` — correct an anchor transcript |
| DELETE | `/api/cartridges/{id}` | purge (tensors zeroised, persisted copy removed) |
| GET | `/api/cartridges/{id}/export` | signed (and, with `cryptography`, encrypted) `.mirage` file |
| POST | `/api/cartridges/import` | multipart `file` — only cartridges signed by this installation's key are accepted |

Without `consent=true` the server answers **403**. Uploaded bytes are processed in memory and released when the job ends.

## Synthesis

`POST /api/synthesize`

```json
{
  "cartridge_id": "e9a9afe2efb94981",
  "text": "Hello! This voice was cloned with consent.",
  "preset": "quality",
  "gate": true,
  "seed": null,
  "advanced": {"nfe_steps": 32, "cfg_strength": 2.0, "speed": 1.0, "steer_strength": 0.5,
               "steer_final": 1.0, "steer_mode": "window", "anchor_schedule": "full", "candidates": 1}
}
```

`preset` defaults to `quality`, the most faithful voice: the exact barycentre over every clip of the voice at every
step. `advanced` keys are optional, range-clamped and validated; unknown keys are ignored. `candidates` (1–5) is the
number of takes generated per chunk; the gate keeps the one closest to the voice (best-of-N; needs `gate: true`).
Every preset uses 1. N takes cost N times the time, and their gain was not confirmed on held-out speakers
(EVALUATION.md, "Best-of-N take selection"). Watermarking cannot be disabled through the API. The job result contains:

```json
{"output_id": "…", "audio_url": "/api/outputs/….wav", "manifest_url": "/api/outputs/…/manifest",
 "report": {"text": "…", "chunks": [{"index": 0, "seconds": 3.4, "attempts": 3, "best_of": 3, "chosen_attempt": 1,
            "gate": {"wer": 0.0, "sim": 0.81, "f0_median_hz": 188.2, "passed": true},
            "takes": [{"sim": 0.78, "wer": 0.0, "passed": true}, {"sim": 0.81, "wer": 0.0, "passed": true},
                      {"sim": 0.79, "wer": 0.05, "passed": true}],
            "steering": {"active": true, "final_correction_rms": 0.05}}],
            "metrics": {"duration_sec": 3.4, "rtf": 0.62, "forward_passes": 32, "peak_vram_mb": 980},
            "identity": null, "watermark": {"backend": "audioseal", "payload_hex": "9f53", "verified": true},
            "disclosure": "AI-GENERATED SPEECH. …"}}
```

| Method | Path | Description |
|---|---|---|
| GET | `/api/outputs/{id}.wav` | 24 kHz 16-bit WAV with RIFF INFO disclosure; header `X-Mirage-Disclosure` |
| GET | `/api/outputs/{id}/manifest` | provenance manifest (audio SHA-256, text hash, cartridge id, consent hash, watermark payload, parameters, metrics) |

Outputs are kept in memory for one hour.

## Watermark detection

`POST /api/detect` (multipart `file`) → `{job_id}`; result:

```json
{"watermark": {"backend": "audioseal", "detected": true, "score": 1.0, "threshold": 0.5,
               "payload_hex": "9f53", "bit_confidence": 0.53, "curve": [0.98, 0.99, …], "curve_hop_sec": 0.06},
 "metadata": {"comment": "AI-GENERATED SPEECH. …"}, "duration_sec": 12.4, "disclosed_as_ai": true}
```

## Python API

```python
from pathlib import Path
from mirage import MirageEngine
from mirage.audio.frontend import ClipInput
from mirage.engine import SynthesisOptions
from mirage.safety.consent import ConsentRecord

engine = MirageEngine()
clips = [ClipInput(Path(p).read_bytes(), name=p) for p in ("a.wav", "b.wav", "c.wav")]
cart, report = engine.onboard(clips, ConsentRecord.create(True, "Me", "self"))
result = engine.synthesize(cart, "Hello from Mirage.", SynthesisOptions(preset="quality"))
Path("hello.wav").write_bytes(result.wav_bytes)
```
