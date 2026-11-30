"""Voice activity detection: Silero VAD with an energy-based fallback."""

from __future__ import annotations

import threading

import numpy as np

from mirage.audio.dsp import frame_power

Segment = tuple[float, float]  # (start_sec, end_sec)


class VoiceActivityDetector:
    """Returns speech segments (seconds) for 16 kHz mono audio."""

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 200, min_silence_ms: int = 150,
                 speech_pad_ms: int = 40, use_silero: bool = True) -> None:
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self.speech_pad_ms = speech_pad_ms
        self._model = None
        self._lock = threading.Lock()
        self._use_silero = use_silero
        self.backend = "silero" if use_silero else "energy"

    def _load(self):
        if self._model is None and self._use_silero:
            try:
                from silero_vad import load_silero_vad

                self._model = load_silero_vad()
            except Exception:  # pragma: no cover - offline / missing package
                self._use_silero = False
                self.backend = "energy"
        return self._model

    def segments(self, wave16: np.ndarray) -> list[Segment]:
        wave16 = np.asarray(wave16, dtype=np.float32)
        model = self._load()
        if model is not None:
            try:
                import torch
                from silero_vad import get_speech_timestamps

                with self._lock:
                    ts = get_speech_timestamps(
                        torch.from_numpy(wave16), model, threshold=self.threshold, sampling_rate=16000,
                        min_speech_duration_ms=self.min_speech_ms, min_silence_duration_ms=self.min_silence_ms,
                        speech_pad_ms=self.speech_pad_ms,
                    )
                return [(t["start"] / 16000.0, t["end"] / 16000.0) for t in ts]
            except Exception:  # pragma: no cover
                pass
        return energy_vad(wave16, 16000, min_speech=self.min_speech_ms / 1000, min_silence=self.min_silence_ms / 1000)


def energy_vad(x: np.ndarray, sr: int, min_speech: float = 0.2, min_silence: float = 0.15) -> list[Segment]:
    """Adaptive-threshold energy VAD (fallback when Silero is unavailable)."""
    hop = 0.01
    p_db = 10 * np.log10(frame_power(x, sr, 0.03, hop) + 1e-12)
    if p_db.size == 0:
        return []
    floor = np.percentile(p_db, 10)
    peak = np.percentile(p_db, 99)
    thr = max(floor + 0.35 * (peak - floor), peak - 45.0)
    active = p_db > thr
    segs: list[Segment] = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append((start * hop, i * hop))
            start = None
    if start is not None:
        segs.append((start * hop, active.size * hop))
    return merge_segments(segs, min_gap=min_silence, min_len=min_speech)


def merge_segments(segs: list[Segment], min_gap: float = 0.15, min_len: float = 0.0) -> list[Segment]:
    out: list[list[float]] = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] < min_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= min_len]


def speech_duration(segs: list[Segment]) -> float:
    return float(sum(e - s for s, e in segs))


def segments_to_frame_mask(segs: list[Segment], n_frames: int, frames_per_sec: float, offset_sec: float = 0.0) -> np.ndarray:
    """Convert second-based segments to a boolean mask over feature frames."""
    mask = np.zeros(n_frames, dtype=bool)
    for s, e in segs:
        a = max(0, int(np.floor((s - offset_sec) * frames_per_sec)))
        b = min(n_frames, int(np.ceil((e - offset_sec) * frames_per_sec)))
        if b > a:
            mask[a:b] = True
    return mask
