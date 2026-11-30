"""Independent evaluation judges and statistics.

The judges are deliberately *different* from the models used inside the
generation loop (the gate uses faster-whisper small.en + ECAPA): WER is scored
by Whisper large-v3-turbo and similarity by both ECAPA-TDNN (poster metric) and
a second verifier, WavLM-base-plus-SV, so that a method cannot look good by
overfitting the gate's own judge (Goodhart).  Naturalness uses torchaudio's
SQUIM-MOS (weights only; the UTMOS torch.hub distribution executes remote code
and is therefore not used).
"""

from __future__ import annotations

import numpy as np
import torch

from mirage.asr.whisper import Transcriber, word_error_rate
from mirage.speaker.embedding import SpeakerEncoder, cosine


class Judges:
    def __init__(self, device: torch.device, asr_model: str = "large-v3-turbo", use_wavlm: bool = True,
                 use_squim: bool = True, encoder: SpeakerEncoder | None = None, aux_device: str = "cpu") -> None:
        # VRAM budget (4 GB laptop GPUs): the Whisper judge runs int8 on the GPU next to F5-TTS,
        # the small auxiliary judges (WavLM-SV, SQUIM) run on the CPU, ECAPA is shared with the engine.
        self.device = torch.device(aux_device)
        asr_device = "cuda" if device.type == "cuda" else "cpu"
        self.asr = Transcriber(asr_model, asr_device, "int8_float16" if asr_device == "cuda" else "int8")
        self.ecapa = encoder or SpeakerEncoder(device=device)
        self._wavlm = self._wavlm_fe = None
        self.use_wavlm = use_wavlm
        self._squim = None
        self.use_squim = use_squim

    # -- speaker verifiers -------------------------------------------------
    def ecapa_embed(self, wave16: np.ndarray) -> np.ndarray:
        return self.ecapa.embed(wave16)

    @torch.inference_mode()
    def wavlm_embed(self, wave16: np.ndarray) -> np.ndarray | None:
        if not self.use_wavlm:
            return None
        try:
            if self._wavlm is None:
                from transformers import AutoFeatureExtractor, WavLMForXVector

                self._wavlm_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
                self._wavlm = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device).eval()
            inp = self._wavlm_fe([np.asarray(wave16, np.float32)], sampling_rate=16000, return_tensors="pt", padding=True)
            emb = self._wavlm(**{k: v.to(self.device) for k, v in inp.items()}).embeddings[0].float().cpu().numpy()
            return emb / (np.linalg.norm(emb) + 1e-9)
        except Exception:
            self.use_wavlm = False
            return None

    # -- naturalness ---------------------------------------------------------
    @torch.inference_mode()
    def squim_mos(self, wave16: np.ndarray, nmr16: np.ndarray) -> float | None:
        if not self.use_squim:
            return None
        try:
            if self._squim is None:
                import torchaudio

                self._squim = torchaudio.pipelines.SQUIM_SUBJECTIVE.get_model().to(self.device).eval()
            x = torch.from_numpy(np.asarray(wave16, np.float32))[None].to(self.device)
            r = torch.from_numpy(np.asarray(nmr16, np.float32))[None].to(self.device)
            return float(self._squim(x, r)[0])
        except Exception:
            self.use_squim = False
            return None

    # -- intelligibility ---------------------------------------------------
    def wer(self, wave16: np.ndarray, text: str) -> tuple[float, str]:
        hyp = self.asr.transcribe(wave16, beam_size=5).text
        return word_error_rate(text, hyp), hyp


def sim(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return cosine(a, b)


# ----------------------------------------------------------------- statistics


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_test(a, b, n_boot: int = 4000, seed: int = 0) -> dict:
    """Paired comparison of b - a: mean difference, bootstrap 95% CI, Wilcoxon p-value."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    if len(pairs) < 3:
        return {"n": len(pairs)}
    d = np.array([y - x for x, y in pairs])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(1)
    try:
        from scipy.stats import wilcoxon

        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = float("nan")
    return {"n": int(d.size), "mean_diff": float(d.mean()), "ci_lo": float(np.quantile(means, 0.025)),
            "ci_hi": float(np.quantile(means, 0.975)), "p_wilcoxon": p, "win_rate": float(np.mean(d > 0))}
