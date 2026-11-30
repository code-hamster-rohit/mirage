"""Anchor quality scoring and barycentric weights.

The poster proposes SNR-weighted anchors.  Mirage scores each anchor on SNR,
duration, ASR confidence, clipping and — most importantly — *speaker
consistency*: the cosine between its ECAPA embedding and the leave-one-out
centroid of the other anchors.  This down-weights an off-mic or noisy clip and
lets the front-end reject a clip recorded by a different person outright.
"""

from __future__ import annotations

import numpy as np


def leave_one_out_consistency(embeddings: np.ndarray) -> np.ndarray:
    e = np.asarray(embeddings, dtype=np.float64)
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    n = len(e)
    if n == 1:
        return np.ones(1)
    out = np.empty(n)
    total = e.sum(0)
    for i in range(n):
        c = total - e[i]
        out[i] = e[i] @ c / (np.linalg.norm(c) + 1e-12)
    return out


def pairwise_mean_similarity(embeddings: np.ndarray) -> float:
    e = np.asarray(embeddings, dtype=np.float64)
    if len(e) < 2:
        return 1.0
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    s = e @ e.T
    iu = np.triu_indices(len(e), 1)
    return float(s[iu].mean())


def acoustic_novelty(mels: list, masks: list, rank: int = 8) -> np.ndarray:
    """Fraction of each anchor's own spectral variation NOT captured by the other anchors' PCA subspace.

    This is the "phonetic/prosodic spread" an anchor adds to the speaker manifold. Each anchor is centred on
    its *own* mean so that a channel/microphone offset is not mistaken for useful diversity.
    """
    import torch

    frames = [torch.as_tensor(m).double()[torch.as_tensor(k).bool()] if torch.as_tensor(k).any()
              else torch.as_tensor(m).double() for m, k in zip(mels, masks)]
    n = len(frames)
    if n == 1:
        return np.ones(1)
    out = np.empty(n)
    for i in range(n):
        others = torch.cat([f for j, f in enumerate(frames) if j != i])
        oc = others - others.mean(0)
        _, evecs = torch.linalg.eigh(oc.T @ oc / max(1, len(others) - 1))
        U = evecs[:, -min(rank, evecs.shape[1]):]
        x = frames[i] - frames[i].mean(0)
        total = float((x * x).sum())
        out[i] = 1.0 - float(((x @ U) ** 2).sum()) / total if total > 0 else 0.0
    return np.clip(out, 0.0, 1.0)


def quality_scores(snr_db: np.ndarray, duration: np.ndarray, consistency: np.ndarray, asr_conf: np.ndarray,
                   clipping: np.ndarray) -> np.ndarray:
    snr_term = np.clip((np.asarray(snr_db) - 10.0) / 25.0, 0.0, 1.0)
    dur_term = np.clip(np.asarray(duration) / 8.0, 0.0, 1.0)
    cons_term = np.clip((np.asarray(consistency) - 0.3) / 0.5, 0.0, 1.0)
    asr_term = np.clip(np.asarray(asr_conf), 0.0, 1.0)
    clip_pen = np.clip(np.asarray(clipping) / 0.01, 0.0, 1.0)
    return 1.0 * snr_term + 0.5 * dur_term + 1.5 * cons_term + 0.5 * asr_term - 1.0 * clip_pen


def barycentric_weights(scores: np.ndarray, temperature: float = 0.5, mode: str = "quality") -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if mode == "uniform" or scores.size == 1:
        return np.full(scores.size, 1.0 / scores.size)
    z = (scores - scores.max()) / max(temperature, 1e-3)
    w = np.exp(z)
    return w / w.sum()
