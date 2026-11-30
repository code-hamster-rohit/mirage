import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MIRAGE_LOG_LEVEL", "WARNING")


def make_speaker_frames(n_clips=3, frames=700, d=20, rank=3, noise=0.1, seed=0, mu_level=5.0):
    """Synthetic 'log-mel' frames: mu + low-rank variation + isotropic noise."""
    g = torch.Generator().manual_seed(seed)
    A, _ = torch.linalg.qr(torch.randn(d, rank, generator=g))
    scales = torch.tensor([3.0, 2.0, 1.5][:rank])
    mu = mu_level + 0.3 * torch.randn(d, generator=g)
    mels, masks = [], []
    for _ in range(n_clips):
        z = torch.randn(frames, rank, generator=g) * scales
        x = mu + z @ A.T + noise * torch.randn(frames, d, generator=g)
        mels.append(x)
        masks.append(torch.ones(frames, dtype=torch.bool))
    return mels, masks, mu, A


@pytest.fixture
def speaker_frames():
    return make_speaker_frames()


@pytest.fixture
def rng():
    return np.random.default_rng(0)
