"""Fundamental-frequency analysis (vectorised YIN, de Cheveigné & Kawahara 2002)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from mirage.audio.dsp import frame_signal


@dataclass
class F0Stats:
    median_hz: float
    q05_hz: float
    q95_hz: float
    std_st: float  # pitch variability in semitones (expressivity)
    voiced_ratio: float
    n_voiced: int

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @property
    def valid(self) -> bool:
        return self.n_voiced >= 10 and self.median_hz > 0


def yin(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0, hop_sec: float = 0.01,
        threshold: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-frame ``(f0_hz, aperiodicity, frame_rms)``.

    ``aperiodicity`` is the cumulative-mean-normalised difference at the chosen
    lag (0 = perfectly periodic, ~1 = noise).
    """
    x = np.asarray(x, dtype=np.float64)
    tau_min = max(2, int(np.floor(sr / fmax)))
    tau_max = int(np.ceil(sr / fmin))
    win = max(tau_max + 1, int(0.025 * sr))  # integration window
    n_tot = win + tau_max
    hop = max(1, int(hop_sec * sr))
    frames = frame_signal(x, n_tot, hop).astype(np.float64)
    n = frames.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(n_tot + win)))

    a = np.fft.rfft(frames[:, :win], n_fft)
    b = np.fft.rfft(frames, n_fft)
    r = np.fft.irfft(np.conj(a) * b, n_fft)[:, : tau_max + 1]  # r[tau] = sum_j x_j x_{j+tau}

    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e0 = cs[:, win]
    e_tau = cs[:, taus + win] - cs[:, taus]
    d = np.maximum(e0[:, None] + e_tau - 2.0 * r, 0.0)

    cmnd = np.ones_like(d)
    cums = np.cumsum(d[:, 1:], axis=1)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cums, 1e-12)

    sub = cmnd[:, tau_min: tau_max + 1]
    below = sub < threshold
    idx = np.where(below.any(axis=1), below.argmax(axis=1), sub.argmin(axis=1))
    rows = np.arange(n)
    for _ in range(sub.shape[1]):  # descend to the local minimum
        nxt = np.minimum(idx + 1, sub.shape[1] - 1)
        move = sub[rows, nxt] < sub[rows, idx]
        if not move.any():
            break
        idx = np.where(move, nxt, idx)

    # parabolic interpolation around the minimum
    left = sub[rows, np.maximum(idx - 1, 0)]
    mid = sub[rows, idx]
    right = sub[rows, np.minimum(idx + 1, sub.shape[1] - 1)]
    denom = left - 2 * mid + right
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / denom, 0.0)
    shift = np.clip(shift, -1.0, 1.0)
    tau = idx + tau_min + shift
    f0 = sr / np.maximum(tau, 1e-6)
    frame_rms = np.sqrt(np.mean(frames[:, :win] ** 2, axis=1))
    return f0.astype(np.float32), mid.astype(np.float32), frame_rms.astype(np.float32)


def voiced_f0(x: np.ndarray, sr: int, aperiodicity_max: float = 0.30, energy_range_db: float = 35.0,
              fmin: float = 60.0, fmax: float = 500.0) -> np.ndarray:
    """F0 values (Hz) of confidently voiced frames, octave-outliers removed."""
    f0, ap, frame_rms = yin(x, sr, fmin=fmin, fmax=fmax)
    if f0.size == 0:
        return f0
    level = 20 * np.log10(frame_rms + 1e-9)
    loud = level > (np.max(level) - energy_range_db)
    voiced = (ap < aperiodicity_max) & loud & (f0 >= fmin) & (f0 <= fmax)
    vals = f0[voiced]
    if vals.size >= 5:  # drop gross outliers (octave jumps) via a semitone MAD filter
        st = 12 * np.log2(vals / 55.0)
        med = np.median(st)
        mad = np.median(np.abs(st - med)) + 1e-6
        vals = vals[np.abs(st - med) <= max(4.0 * 1.4826 * mad, 5.0)]
    return vals


def f0_stats(x: np.ndarray, sr: int) -> F0Stats:
    vals = voiced_f0(x, sr)
    total = max(1, int(np.ceil(len(x) / (0.01 * sr))))
    if vals.size == 0:
        return F0Stats(0.0, 0.0, 0.0, 0.0, 0.0, 0)
    st = 12 * np.log2(vals / 55.0)
    return F0Stats(
        median_hz=float(np.median(vals)),
        q05_hz=float(np.percentile(vals, 5)),
        q95_hz=float(np.percentile(vals, 95)),
        std_st=float(np.std(st)),
        voiced_ratio=float(min(1.0, vals.size / total)),
        n_voiced=int(vals.size),
    )


def pooled_f0_bounds(stats: list[F0Stats], weights: list[float] | None = None) -> dict:
    """Combine per-clip F0 statistics into the speaker's physiological pitch range."""
    valid = [(s, w) for s, w in zip(stats, weights or [1.0] * len(stats)) if s.valid]
    if not valid:
        return {"median_hz": 0.0, "lo_hz": 0.0, "hi_hz": 0.0, "std_st": 0.0}
    ws = np.array([w for _, w in valid], dtype=np.float64)
    ws = ws / ws.sum()
    med = float(np.exp(np.sum(ws * np.log([s.median_hz for s, _ in valid]))))
    return {
        "median_hz": med,
        "lo_hz": float(min(s.q05_hz for s, _ in valid)),
        "hi_hz": float(max(s.q95_hz for s, _ in valid)),
        "std_st": float(np.sum(ws * np.array([s.std_st for s, _ in valid]))),
    }
