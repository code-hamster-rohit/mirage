import numpy as np

from mirage.safety.watermark import SpreadSpectrumWatermarker, bits_to_hex, payload_from_key


def speechlike(sr=24000, dur=4.0, seed=0):
    """Harmonic phrases with gaps and a little noise (enough spectral texture for the SS watermark)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 25))
    env = (np.sin(2 * np.pi * 1.3 * t) > -0.3).astype(float)
    return (0.1 * x * env + 0.002 * rng.standard_normal(t.size)).astype(np.float32)


def test_payload_is_deterministic_and_keyed():
    a = payload_from_key(b"k1", "ctx")
    assert a == payload_from_key(b"k1", "ctx") and a != payload_from_key(b"k2", "ctx") and len(a) == 16
    assert bits_to_hex([1, 0, 1, 0]) == "a"


def test_spread_spectrum_embed_detect():
    wm = SpreadSpectrumWatermarker(b"secret-key")
    x = speechlike()
    payload = payload_from_key(b"secret-key", "job-1")
    y = wm.embed(x, 24000, payload)
    snr = 10 * np.log10(np.mean(x**2) / np.mean((y - x) ** 2))
    assert snr > 20  # imperceptibility proxy
    det = wm.detect(y, 24000)
    assert det.detected
    assert np.mean(np.array(det.payload) == np.array(payload)) >= 0.8  # fallback payload is best-effort
    clean = wm.detect(x, 24000)
    assert not clean.detected
    other = SpreadSpectrumWatermarker(b"another-key").detect(y, 24000)
    assert not other.detected  # the watermark is keyed
    cropped = wm.detect(y[len(y) // 4:], 24000)  # survives trimming (alignment search)
    assert cropped.detected
