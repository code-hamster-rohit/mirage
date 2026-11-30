"""F5-TTS / Vocos compatible log-mel features (24 kHz, 100 bands, hop 256).

Identical to ``f5_tts.model.modules.get_vocos_mel_spectrogram`` but without
importing F5-TTS, so the front-end and tests stay lightweight.
"""

from __future__ import annotations

import threading

import numpy as np
import torch
import torchaudio

from mirage.config import HOP_LENGTH, N_MELS, SAMPLE_RATE

_CACHE: dict[str, torchaudio.transforms.MelSpectrogram] = {}
_LOCK = threading.Lock()


def _extractor(device: torch.device) -> torchaudio.transforms.MelSpectrogram:
    key = str(device)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = torchaudio.transforms.MelSpectrogram(
                sample_rate=SAMPLE_RATE, n_fft=1024, win_length=1024, hop_length=HOP_LENGTH, n_mels=N_MELS,
                power=1, center=True, normalized=False, norm=None,
            ).to(device)
        return _CACHE[key]


@torch.no_grad()
def log_mel(wave24: np.ndarray | torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    """Return a (frames, 100) float32 log-mel spectrogram (natural log, floor 1e-5)."""
    device = torch.device(device)
    x = torch.as_tensor(np.asarray(wave24, dtype=np.float32) if not torch.is_tensor(wave24) else wave24)
    x = x.to(device=device, dtype=torch.float32)
    if x.ndim == 1:
        x = x[None]
    mel = _extractor(device)(x).clamp(min=1e-5).log()  # (1, 100, T)
    return mel[0].transpose(0, 1).contiguous()
