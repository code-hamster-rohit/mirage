"""Verification gate: intelligibility, identity and pitch-range checks per chunk.

The poster's physiological F0 bounds are enforced here, as an *acceptance test*
on the vocoded waveform, rather than as a gradient on the mel endpoint: F0 is
a non-linear function of the spectrum that cannot be read reliably from a
blurry early-time estimate, whereas checking the final audio is exact and cheap.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from mirage.asr.whisper import Transcriber, word_error_rate
from mirage.audio.io import resample
from mirage.audio.pitch import f0_stats
from mirage.config import GateConfig
from mirage.speaker.embedding import SpeakerEncoder, cosine


@dataclass
class GateResult:
    passed: bool
    wer: float | None
    sim: float | None
    f0_median_hz: float | None
    f0_ok: bool
    hypothesis: str = ""
    reasons: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Higher is better; used to pick the best of several candidates."""
        s = (self.sim if self.sim is not None else 0.5) - 1.5 * (self.wer if self.wer is not None else 0.0)
        return s - (0.0 if self.f0_ok else 0.1)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("wer", "sim", "f0_median_hz"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 4)
        d["score"] = round(self.score, 4)
        return d


class QualityGate:
    def __init__(self, cfg: GateConfig, transcriber: Transcriber, encoder: SpeakerEncoder) -> None:
        self.cfg = cfg
        self.transcriber = transcriber
        self.encoder = encoder

    def evaluate(self, wave: np.ndarray, sr: int, text: str, embedding: np.ndarray, f0_bounds: dict,
                 check_asr: bool = True) -> GateResult:
        wave16 = resample(wave, sr, 16000)
        dur = len(wave16) / 16000
        reasons: list[str] = []
        wer = hyp = None
        if check_asr:
            hyp = self.transcriber.transcribe(wave16, beam_size=1).text
            wer = word_error_rate(text, hyp)
            if wer > self.cfg.wer_max:
                reasons.append(f"WER {wer:.2f} > {self.cfg.wer_max:.2f}")
        sim = None
        if dur >= self.cfg.min_sim_sec:
            sim = cosine(self.encoder.embed(wave16), embedding)
            if sim < self.cfg.sim_min:
                reasons.append(f"speaker similarity {sim:.2f} < {self.cfg.sim_min:.2f}")
        f0_ok, f0_med = True, None
        st = f0_stats(wave16, 16000)
        if st.valid and f0_bounds.get("lo_hz", 0) > 0:
            f0_med = st.median_hz
            tol = 2 ** (self.cfg.f0_tolerance_st / 12.0)
            lo, hi = f0_bounds["lo_hz"] / tol, f0_bounds["hi_hz"] * tol
            f0_ok = lo <= f0_med <= hi
            if not f0_ok:
                reasons.append(f"median F0 {f0_med:.0f} Hz outside speaker range [{lo:.0f}, {hi:.0f}] Hz")
        return GateResult(passed=not reasons, wer=wer, sim=sim, f0_median_hz=f0_med, f0_ok=f0_ok,
                          hypothesis=hyp or "", reasons=reasons)


def select_best(results: list[GateResult], wer_tolerance: float = 0.05) -> int:
    """Index of the take to keep when several were generated for one chunk (best-of-N).

    Order of preference:

    1. takes that pass the gate beat takes that fail it;
    2. intelligibility: takes more than ``wer_tolerance`` above the lowest WER are dropped, because a skipped
       or garbled word is far more noticeable than a small timbre difference. The tolerance stops ASR noise
       (one misheard word in a long chunk) from overriding a clearly better voice match;
    3. a median pitch inside the speaker's range;
    4. the highest speaker similarity to the voice cartridge, then the lowest WER.
    """
    if not results:
        raise ValueError("select_best needs at least one candidate")
    pool = [i for i, r in enumerate(results) if r.passed] or list(range(len(results)))
    wers = [results[i].wer for i in pool if results[i].wer is not None]
    if wers:
        ceiling = min(wers) + max(0.0, wer_tolerance) + 1e-9
        pool = [i for i in pool if results[i].wer is None or results[i].wer <= ceiling]

    def key(i: int) -> tuple:
        r = results[i]
        return (r.f0_ok, r.sim if r.sim is not None else -1.0, -(r.wer or 0.0), -i)

    return max(pool, key=key)


def semitone_distance(a_hz: float, b_hz: float) -> float:
    return abs(12 * math.log2(max(a_hz, 1e-6) / max(b_hz, 1e-6)))
