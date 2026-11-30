"""Explicit, versioned, hash-anchored consent records."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from mirage.utils.keys import sha256_hex

CONSENT_VERSION = "1.0"
CONSENT_STATEMENT = (
    "I confirm that the voice in these recordings is my own, or that I hold the speaker's explicit, informed "
    "permission to create a synthetic copy of it for the purpose I intend. I understand that Mirage produces "
    "AI-generated speech, that every output is watermarked and labelled as synthetic, and that I must not use it "
    "to deceive, defraud, impersonate, harass or harm anyone."
)
RELATIONSHIPS = ("self", "authorized")
SPOKEN_CONSENT_TEMPLATE = ("I, {name}, confirm that this is my own voice and I consent to Mirage creating "
                           "a synthetic copy of it.")


class ConsentError(PermissionError):
    """Raised when synthesis is attempted without a valid consent attestation."""


def spoken_consent_text(name: str) -> str:
    """The sentence the *speaker* reads aloud to verify consent (industry practice: recorded consent)."""
    return SPOKEN_CONSENT_TEMPLATE.format(name=(name or "").strip() or "the speaker")


def assess_spoken_consent(transcript: str, expected: str, similarity: float, max_wer: float = 0.35,
                          min_similarity: float = 0.45) -> dict:
    """Decide whether a consent recording says the right words in the same voice as the cartridge."""
    from mirage.asr.whisper import normalize_for_wer, word_error_rate

    wer = word_error_rate(expected, transcript)
    hyp = set(normalize_for_wer(transcript).split())
    key_words = {"consent", "voice", "synthetic"}
    has_keys = key_words.issubset(hyp)
    words_ok = wer <= max_wer and has_keys
    voice_ok = similarity >= min_similarity
    reasons = []
    if not words_ok:
        reasons.append(f"the recording does not match the consent sentence (WER {wer:.2f})")
    if not voice_ok:
        reasons.append(f"the voice does not match the reference clips (similarity {similarity:.2f})")
    return {"verified": bool(words_ok and voice_ok), "wer": round(float(wer), 3), "similarity": round(float(similarity), 3),
            "transcript": transcript.strip()[:300], "expected": expected, "reasons": reasons}


@dataclass
class ConsentRecord:
    attested: bool
    speaker_label: str
    relationship: str
    statement_version: str = CONSENT_VERSION
    statement_sha256: str = field(default_factory=lambda: sha256_hex(CONSENT_STATEMENT.encode()))
    timestamp: float = field(default_factory=time.time)
    source_sha256: list[str] = field(default_factory=list)
    spoken: dict | None = None  # result of assess_spoken_consent + sha256 of the consent recording

    @property
    def verification(self) -> str:
        return "spoken-verified" if self.spoken and self.spoken.get("verified") else "self-attested"

    @classmethod
    def create(cls, attested: bool, speaker_label: str, relationship: str = "self",
               source_sha256: list[str] | None = None) -> "ConsentRecord":
        if not attested:
            raise ConsentError("Consent was not given: tick the consent statement to continue.")
        if relationship not in RELATIONSHIPS:
            raise ConsentError(f"relationship must be one of {RELATIONSHIPS}")
        label = (speaker_label or "").strip()[:64] or "unnamed speaker"
        return cls(attested=True, speaker_label=label, relationship=relationship, source_sha256=list(source_sha256 or []))

    def validate(self) -> None:
        if not self.attested:
            raise ConsentError("Cartridge has no consent attestation")
        if self.statement_sha256 != sha256_hex(CONSENT_STATEMENT.encode()) and self.statement_version == CONSENT_VERSION:
            raise ConsentError("Consent statement hash mismatch")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ConsentRecord":
        return cls(**data)
