"""Synthetic-audio disclosure: RIFF INFO metadata + a JSON provenance manifest."""

from __future__ import annotations

import time

from mirage import __version__
from mirage.utils.keys import sha256_hex

DISCLOSURE = "AI-GENERATED SPEECH. Synthesised by Mirage voice cloning with the speaker's attested consent."


def build_manifest(*, audio_bytes: bytes, text: str, cartridge_id: str, consent_sha256: str, watermark: dict | None,
                   params: dict, metrics: dict, models: dict) -> dict:
    return {
        "disclosure": DISCLOSURE,
        "generator": f"Mirage {__version__}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "audio_sha256": sha256_hex(audio_bytes),
        "text_sha256": sha256_hex(text.encode("utf-8")),
        "cartridge_id": cartridge_id,
        "consent_record_sha256": consent_sha256,
        "watermark": watermark,
        "params": params,
        "metrics": metrics,
        "models": models,
    }


def wav_info(cartridge_id: str, watermark_hex: str | None, backend: str | None) -> dict[str, str]:
    wm = f" Watermark: {backend} payload {watermark_hex}." if watermark_hex else " Not watermarked."
    return {
        "title": "Mirage synthetic speech",
        "software": f"Mirage {__version__} (F5-TTS + MSFS)",
        "comment": f"{DISCLOSURE}{wm} Cartridge {cartridge_id}.",
        "date": time.strftime("%Y-%m-%d"),
        "copyright": "Synthetic audio - disclose AI generation when sharing",
    }
