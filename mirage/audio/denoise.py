"""SNR-gated speech enhancement.

A decision-directed Wiener filter (Ephraim–Malah a-priori SNR) whose noise PSD
is estimated from VAD-silence frames.  It is deliberately conservative (gain
floor, frequency smoothing): the cloned voice reproduces whatever artefacts a
denoiser introduces, so clean references are never processed at all.  If the
optional ``deepfilternet`` package is installed it is used instead.
"""

from __future__ import annotations

import numpy as np
import torch

from mirage.audio.vad import Segment, segments_to_frame_mask


def _deepfilter(x: np.ndarray, sr: int) -> np.ndarray | None:  # pragma: no cover - optional
    try:
        from df.enhance import enhance, init_df

        from mirage.audio.io import resample

        model, state, _ = init_df()
        y = resample(x, sr, state.sr())
        out = enhance(model, state, torch.from_numpy(y)[None]).squeeze(0).numpy()
        return resample(out, state.sr(), sr)
    except Exception:
        return None


def wiener_denoise(x: np.ndarray, sr: int, segments: list[Segment], floor_db: float = -15.0,
                   alpha: float = 0.98, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    window = torch.hann_window(n_fft)
    spec = torch.stft(torch.from_numpy(x), n_fft, hop, window=window, return_complex=True)  # (F, T)
    power = (spec.abs() ** 2).numpy().astype(np.float64)
    n_frames = power.shape[1]
    speech = segments_to_frame_mask(segments, n_frames, sr / hop)
    noise_frames = power[:, ~speech]
    if noise_frames.shape[1] >= 8:
        noise = noise_frames.mean(axis=1)
    else:  # minimum-statistics style fallback
        noise = np.percentile(power, 10, axis=1)
    noise = np.maximum(noise, 1e-12)[:, None]

    gamma = power / noise  # a-posteriori SNR
    gain = np.ones_like(power)
    g_min = 10 ** (floor_db / 20.0)
    prev = np.ones(power.shape[0])
    prev_gamma = np.ones(power.shape[0])
    for t in range(n_frames):  # decision-directed a-priori SNR
        xi = alpha * (prev ** 2) * prev_gamma + (1 - alpha) * np.maximum(gamma[:, t] - 1.0, 0.0)
        g = xi / (1.0 + xi)
        prev, prev_gamma = g, gamma[:, t]
        gain[:, t] = g
    kernel = np.array([0.25, 0.5, 0.25])  # frequency smoothing against musical noise
    gain = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, gain)
    gain = np.clip(gain, g_min, 1.0)
    out = torch.istft(spec * torch.from_numpy(gain.astype(np.float32)), n_fft, hop, window=window, length=x.size)
    return out.numpy().astype(np.float32)


def denoise(x: np.ndarray, sr: int, segments: list[Segment], prefer_deepfilter: bool = True) -> tuple[np.ndarray, str]:
    """Return (enhanced signal, backend name)."""
    if prefer_deepfilter:
        y = _deepfilter(x, sr)
        if y is not None:
            return y.astype(np.float32), "deepfilternet"
    return wiener_denoise(x, sr, segments), "wiener"
