"""Speaker cartridges — the only thing Mirage keeps about a voice.

A cartridge holds, per anchor, the reference log-mel prompt and transcript that
F5-TTS needs for conditioning, plus the speaker subspace, pitch range, ECAPA
centroid and the consent record.  Raw audio is never stored.

Honest privacy note: a log-mel prompt can be vocoded back into intelligible
speech, so a cartridge is *personal data*.  Mirage therefore signs cartridges
(HMAC-SHA256 over the payload, binding anchors to their consent record),
encrypts them at rest when ``cryptography`` is installed, gives them a TTL and
zeroises tensors on deletion.
"""

from __future__ import annotations

import io
import json
import struct
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

from mirage.config import FRAMES_PER_SEC
from mirage.safety.consent import ConsentRecord
from mirage.speaker.subspace import SpeakerSubspace
from mirage.utils.keys import decrypt, encrypt, have_cryptography, hmac_hex, hmac_verify, key_id

MAGIC = b"MIRAGE-CARTRIDGE"
FORMAT_VERSION = 1


class CartridgeError(ValueError):
    pass


def f5_reference_text(text: str) -> str:
    """F5-TTS expects the prompt transcript to end with '. ' (or '。')."""
    text = (text or "").strip()
    if text.endswith("。"):
        return text
    if not text.endswith((".", "!", "?")):
        text += "."
    return text + " "


@dataclass
class Anchor:
    mel: torch.Tensor  # (L, d) float16 log-mel of the RMS-normalised clip
    speech_mask: torch.Tensor  # (L,) bool
    text: str
    weight: float
    duration_sec: float
    snr_db: float
    asr_confidence: float
    consistency: float
    quality: float
    f0: dict
    source: str
    source_index: int
    rms_dbfs: float
    denoised: bool = False
    novelty: float = 0.0  # acoustic variation this anchor adds beyond the others (diversity)

    @property
    def n_frames(self) -> int:
        return int(self.mel.shape[0])

    @property
    def prompt_text(self) -> str:
        return f5_reference_text(self.text)

    @property
    def frames_per_byte(self) -> float:
        return self.n_frames / max(1, len(self.prompt_text.encode("utf-8")))

    def meta(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("mel", "speech_mask")}

    def summary(self) -> dict:
        return {
            "text": self.text, "weight": round(self.weight, 4), "duration_sec": round(self.duration_sec, 2),
            "snr_db": round(self.snr_db, 1), "asr_confidence": round(self.asr_confidence, 3),
            "consistency": round(self.consistency, 3), "quality": round(self.quality, 3), "f0": self.f0,
            "source": self.source, "rms_dbfs": round(self.rms_dbfs, 1), "denoised": self.denoised,
            "novelty": round(self.novelty, 3),
        }


@dataclass
class SpeakerCartridge:
    label: str
    anchors: list[Anchor]
    subspace: SpeakerSubspace
    embedding: np.ndarray  # (192,) ECAPA centroid
    f0: dict
    self_similarity: float
    consent: ConsentRecord
    frontend: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    version: str = "1.0.0"

    # ------------------------------------------------------------------ views

    @property
    def weights(self) -> np.ndarray:
        w = np.array([a.weight for a in self.anchors], dtype=np.float64)
        return w / w.sum()

    def frames_per_byte(self, weighting: str = "quality") -> float:
        w = self.weights if weighting == "quality" else np.full(len(self.anchors), 1 / len(self.anchors))
        return float(sum(wi * a.frames_per_byte for wi, a in zip(w, self.anchors)))

    @property
    def max_anchor_sec(self) -> float:
        return max(a.n_frames for a in self.anchors) / FRAMES_PER_SEC

    @property
    def loudness_dbfs(self) -> float:
        return float(np.median([a.rms_dbfs for a in self.anchors]))

    def expired(self, now: float | None = None) -> bool:
        return self.expires_at is not None and (now or time.time()) > self.expires_at

    def size_bytes(self) -> int:
        return len(self._payload())

    def summary(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "n_anchors": len(self.anchors),
            "anchors": [a.summary() for a in self.anchors],
            "subspace": self.subspace.summary(),
            "f0": {k: round(v, 2) for k, v in self.f0.items()},
            "self_similarity": round(self.self_similarity, 4),
            "loudness_dbfs": round(self.loudness_dbfs, 1),
            "size_kb": round(self.size_bytes() / 1024, 1),
            "consent": {"relationship": self.consent.relationship, "timestamp": self.consent.timestamp,
                        "statement_version": self.consent.statement_version,
                        "verification": self.consent.verification,
                        "spoken": {k: v for k, v in (self.consent.spoken or {}).items()
                                   if k in ("verified", "wer", "similarity", "reasons")} or None},
            "frontend": self.frontend,
            "models": self.models,
            "raw_audio_retained": False,
        }

    # ---------------------------------------------------------- serialisation

    def _payload(self) -> bytes:
        tensors: dict[str, torch.Tensor] = {}
        for k, a in enumerate(self.anchors):
            tensors[f"anchor.{k}.mel"] = a.mel.detach().cpu().to(torch.float16).contiguous()
            tensors[f"anchor.{k}.mask"] = a.speech_mask.detach().cpu().to(torch.uint8).contiguous()
        tensors.update(self.subspace.tensors())
        tensors["embedding"] = torch.from_numpy(np.asarray(self.embedding, dtype=np.float32)).contiguous()
        meta = {
            "format": FORMAT_VERSION, "id": self.id, "label": self.label, "created_at": self.created_at,
            "expires_at": self.expires_at, "version": self.version, "f0": self.f0,
            "self_similarity": self.self_similarity, "consent": self.consent.to_dict(),
            "frontend": self.frontend, "models": self.models,
            "anchors": [a.meta() for a in self.anchors], "subspace": self.subspace.meta(),
        }
        return st_save(tensors, metadata={"mirage": json.dumps(meta)})

    def to_bytes(self, secret: bytes, encrypt_payload: bool | None = None) -> bytes:
        payload = self._payload()
        enc = have_cryptography() if encrypt_payload is None else encrypt_payload
        if enc:
            payload = encrypt(secret, payload)
        header = json.dumps({"format": FORMAT_VERSION, "kid": key_id(secret), "encrypted": bool(enc),
                             "sig": hmac_hex(secret, payload)}).encode()
        return MAGIC + struct.pack("<I", len(header)) + header + payload

    @classmethod
    def from_bytes(cls, data: bytes, secret: bytes) -> "SpeakerCartridge":
        if not data.startswith(MAGIC):
            raise CartridgeError("Not a Mirage cartridge")
        buf = io.BytesIO(data[len(MAGIC):])
        (hlen,) = struct.unpack("<I", buf.read(4))
        header = json.loads(buf.read(hlen))
        payload = buf.read()
        if not hmac_verify(secret, payload, header.get("sig", "")):
            raise CartridgeError("Cartridge signature is invalid (tampered, or created by another Mirage install)")
        if header.get("encrypted"):
            payload = decrypt(secret, payload)
        tensors = st_load(payload)
        meta = json.loads(_read_metadata(payload)["mirage"])
        anchors = []
        for k, am in enumerate(meta["anchors"]):
            anchors.append(Anchor(mel=tensors[f"anchor.{k}.mel"].float(),
                                  speech_mask=tensors[f"anchor.{k}.mask"].bool(), **am))
        cart = cls(
            label=meta["label"], anchors=anchors,
            subspace=SpeakerSubspace.from_parts(tensors, meta["subspace"]),
            embedding=tensors["embedding"].numpy(), f0=meta["f0"], self_similarity=meta["self_similarity"],
            consent=ConsentRecord.from_dict(meta["consent"]), frontend=meta.get("frontend", {}),
            models=meta.get("models", {}), id=meta["id"], created_at=meta["created_at"],
            expires_at=meta.get("expires_at"), version=meta.get("version", "1.0.0"),
        )
        cart.consent.validate()
        return cart

    def purge(self) -> None:
        """Best-effort zeroisation of all voice-derived tensors."""
        for a in self.anchors:
            a.mel.zero_()
            a.speech_mask.zero_()
        for name in SpeakerSubspace._TENSORS:
            getattr(self.subspace, name).zero_()
        self.embedding = np.zeros_like(self.embedding)
        self.anchors = []


def _read_metadata(payload: bytes) -> dict:
    """Read the safetensors JSON header's ``__metadata__`` block."""
    (n,) = struct.unpack("<Q", payload[:8])
    header = json.loads(payload[8: 8 + n])
    return header.get("__metadata__", {})
