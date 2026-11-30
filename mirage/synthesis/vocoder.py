"""Vocos neural vocoder (24 kHz, 100-band mel) used by F5-TTS v1."""

from __future__ import annotations

import threading

import numpy as np
import torch


class VocosVocoder:
    def __init__(self, repo: str = "charactr/vocos-mel-24khz", device: torch.device | str = "cpu") -> None:
        from huggingface_hub import hf_hub_download
        from vocos import Vocos

        self.device = torch.device(device)
        model = Vocos.from_hparams(hf_hub_download(repo, "config.yaml"))
        state = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.model = model.eval().to(self.device)
        self._lock = threading.Lock()

    @torch.inference_mode()
    def decode(self, mel: torch.Tensor) -> np.ndarray:
        """(T, 100) log-mel -> float32 waveform at 24 kHz."""
        m = mel.to(self.device, torch.float32)
        if m.ndim == 2:
            m = m[None]
        with self._lock:
            y = self.model.decode(m.transpose(1, 2))
        return y.reshape(-1).float().cpu().numpy()
