"""faster-whisper transcription + word error rate with consistent normalisation."""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from mirage.text.normalize import normalize_text


@dataclass
class Transcript:
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    words: list[tuple[float, float, str, float]] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        """Geometric-mean token probability in [0, 1]."""
        return float(math.exp(min(0.0, self.avg_logprob)))


class Transcriber:
    """Thread-safe lazy wrapper around ``faster_whisper.WhisperModel``."""

    def __init__(self, model: str = "small.en", device: str = "cpu", compute_type: str = "int8") -> None:
        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        if compute_type == "auto":
            compute_type = "int8_float16" if device == "cuda" else "int8"
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            import torch  # noqa: F401  (makes torch's CUDA DLLs visible to CTranslate2 on Windows)
            from faster_whisper import WhisperModel

            try:
                self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
            except Exception:
                if self.device == "cpu":
                    raise
                self.device, self.compute_type = "cpu", "int8"
                self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, wave16: np.ndarray, beam_size: int = 5, word_timestamps: bool = False,
                   initial_prompt: str | None = None) -> Transcript:
        model = self._load()
        lang = None if self.model_name.endswith(".en") else "en"
        with self._lock:
            segments, _info = model.transcribe(
                np.asarray(wave16, dtype=np.float32), language=lang or "en", beam_size=beam_size,
                word_timestamps=word_timestamps, vad_filter=False, condition_on_previous_text=False,
                initial_prompt=initial_prompt,
            )
            segments = list(segments)
        if not segments:
            return Transcript(text="", avg_logprob=-5.0, no_speech_prob=1.0)
        text = " ".join(s.text.strip() for s in segments).strip()
        durations = np.array([max(s.end - s.start, 1e-3) for s in segments])
        avg_lp = float(np.average([s.avg_logprob for s in segments], weights=durations))
        nsp = float(np.max([s.no_speech_prob for s in segments]))
        words = []
        if word_timestamps:
            for s in segments:
                for w in s.words or []:
                    words.append((float(w.start), float(w.end), w.word, float(w.probability)))
        return Transcript(text=text, avg_logprob=avg_lp, no_speech_prob=nsp, words=words)


_WER_PUNCT = re.compile(r"[^a-z0-9' ]+")


def normalize_for_wer(text: str) -> str:
    """Spoken-form, lower-case, punctuation-free text for WER comparison."""
    text = normalize_text(text or "").lower()
    text = text.replace("-", " ")
    text = _WER_PUNCT.sub(" ", text)
    text = re.sub(r"\b(\w+)'(s|re|ve|ll|d|m|t)\b", r"\1'\2", text)
    return re.sub(r"\s+", " ", text).strip()


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_for_wer(reference), normalize_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    try:
        import jiwer

        return float(jiwer.wer(ref, hyp))
    except Exception:  # pragma: no cover - minimal edit-distance fallback
        r, h = ref.split(), hyp.split()
        d = np.arange(len(h) + 1)
        for i in range(1, len(r) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(h) + 1):
                cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
                prev, d[j] = d[j], cur
        return float(d[len(h)] / len(r))
