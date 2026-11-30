"""VAD-informed signal-to-noise ratio estimation."""

from __future__ import annotations

import numpy as np

from mirage.audio.dsp import frame_power
from mirage.audio.vad import Segment, segments_to_frame_mask


def estimate_snr_db(x: np.ndarray, sr: int, segments: list[Segment]) -> float:
    """Estimate SNR (dB) from speech vs. non-speech frame power.

    Noise power comes from non-speech frames at least 30 ms away from speech
    (falling back to the 5th power percentile if there is too little silence);
    speech power is the mean speech-frame power minus the noise power.
    """
    hop = 0.01
    power = frame_power(x, sr, 0.02, hop)
    if power.size == 0:
        return 0.0
    speech = segments_to_frame_mask(segments, power.size, 1.0 / hop)
    guard = np.convolve(speech.astype(float), np.ones(7), mode="same") > 0  # +-30 ms guard band
    noise_frames = power[~guard]
    if noise_frames.size >= 10:
        p_noise = float(np.mean(noise_frames))
    else:
        p_noise = float(np.percentile(power, 5))
    p_speech = float(np.mean(power[speech])) if np.any(speech) else float(np.mean(power))
    if p_noise <= 1e-12:
        return 80.0
    snr = 10.0 * np.log10(max(p_speech - p_noise, 1e-12) / p_noise)
    return float(np.clip(snr, -10.0, 80.0))
