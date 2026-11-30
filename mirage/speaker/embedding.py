"""ECAPA-TDNN speaker embeddings (SpeechBrain, VoxCeleb-trained)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch


class SpeakerEncoder:
    """Lazy, thread-safe wrapper returning L2-normalised 192-d ECAPA embeddings."""

    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb", savedir: str | Path | None = None,
                 device: str | torch.device = "cpu") -> None:
        self.source = source
        self.savedir = str(savedir or Path.home() / ".mirage" / "models" / "ecapa")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            self._model = EncoderClassifier.from_hparams(
                source=self.source, savedir=self.savedir, run_opts={"device": str(self.device)},
                local_strategy=LocalStrategy.COPY,
            )
            self._model.eval()
        return self._model

    @torch.inference_mode()
    def embed(self, wave16: np.ndarray) -> np.ndarray:
        return self.embed_batch([wave16])[0]

    @torch.inference_mode()
    def embed_batch(self, waves16: list[np.ndarray]) -> np.ndarray:
        model = self._load()
        out = []
        with self._lock:
            for w in waves16:
                x = torch.from_numpy(np.asarray(w, dtype=np.float32))[None].to(self.device)
                e = model.encode_batch(x).reshape(-1).float().cpu().numpy()
                out.append(e / (np.linalg.norm(e) + 1e-9))
        return np.stack(out)

    def embed_windows(self, wave16: np.ndarray, win_sec: float = 3.0, hop_sec: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
        """Sliding-window embeddings for identity-drift analysis -> (centre_times, embeddings)."""
        sr = 16000
        win, hop = int(win_sec * sr), int(hop_sec * sr)
        if len(wave16) <= win:
            return np.array([len(wave16) / sr / 2]), self.embed_batch([wave16])
        starts = list(range(0, len(wave16) - win + 1, hop))
        embs = self.embed_batch([wave16[s: s + win] for s in starts])
        return np.array([(s + win / 2) / sr for s in starts]), embs


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def centroid(embeddings: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    e = np.asarray(embeddings, dtype=np.float64)
    w = np.ones(len(e)) if weights is None else np.asarray(weights, dtype=np.float64)
    c = (w[:, None] * e).sum(0)
    return (c / (np.linalg.norm(c) + 1e-12)).astype(np.float32)
