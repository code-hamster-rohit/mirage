"""Basic signal utilities (loudness, framing, fades, cross-fading, limiting)."""

from __future__ import annotations

import numpy as np


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + 1e-12)) if x.size else 0.0


def to_dbfs(value: float) -> float:
    return float(20.0 * np.log10(max(value, 1e-9)))


def from_dbfs(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def remove_dc(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x)).astype(np.float32) if x.size else x


def clipping_ratio(x: np.ndarray, threshold: float = 0.999) -> float:
    return float(np.mean(np.abs(x) >= threshold)) if x.size else 0.0


def frame_signal(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Return a (n_frames, frame) strided view of ``x`` (zero-padded at the end)."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))
    n = 1 + (x.size - frame + hop - 1) // hop
    pad = (n - 1) * hop + frame - x.size
    if pad > 0:
        x = np.pad(x, (0, pad))
    return np.lib.stride_tricks.sliding_window_view(x, frame)[::hop][:n]


def frame_power(x: np.ndarray, sr: int, frame_sec: float = 0.02, hop_sec: float = 0.01) -> np.ndarray:
    frames = frame_signal(x, int(frame_sec * sr), int(hop_sec * sr))
    return np.mean(frames.astype(np.float64) ** 2, axis=1)


def fade(x: np.ndarray, sr: int, fade_in: float = 0.01, fade_out: float = 0.01) -> np.ndarray:
    y = np.array(x, dtype=np.float32, copy=True)
    n_in, n_out = min(int(fade_in * sr), y.size // 2), min(int(fade_out * sr), y.size // 2)
    if n_in > 0:
        y[:n_in] *= np.sin(0.5 * np.pi * np.linspace(0, 1, n_in, dtype=np.float32)) ** 2
    if n_out > 0:
        y[-n_out:] *= np.cos(0.5 * np.pi * np.linspace(0, 1, n_out, dtype=np.float32)) ** 2
    return y


def crossfade_concat(chunks: list[np.ndarray], sr: int, xfade_sec: float = 0.1) -> np.ndarray:
    """Concatenate chunks with equal-power cross-fades."""
    chunks = [np.asarray(c, dtype=np.float32) for c in chunks if c is not None and len(c)]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = chunks[0]
    for nxt in chunks[1:]:
        n = min(int(xfade_sec * sr), out.size, nxt.size)
        if n <= 0:
            out = np.concatenate([out, nxt])
            continue
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        mixed = out[-n:] * np.cos(0.5 * np.pi * t) + nxt[:n] * np.sin(0.5 * np.pi * t)
        out = np.concatenate([out[:-n], mixed, nxt[n:]])
    return out


def soft_limit(x: np.ndarray, ceiling: float = 0.97) -> np.ndarray:
    """Transparent below ~0.8*ceiling, smooth tanh knee above it."""
    x = np.asarray(x, dtype=np.float32)
    knee = 0.8 * ceiling
    mag = np.abs(x)
    over = mag > knee
    if not np.any(over):
        return x
    y = x.copy()
    span = ceiling - knee
    y[over] = np.sign(x[over]) * (knee + span * np.tanh((mag[over] - knee) / span))
    return y


def normalize_loudness(x: np.ndarray, target_dbfs: float, peak_ceiling: float = 0.97) -> np.ndarray:
    gain = from_dbfs(target_dbfs) / max(rms(x), 1e-6)
    return soft_limit(x * gain, peak_ceiling)
