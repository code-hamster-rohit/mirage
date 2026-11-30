import numpy as np

from mirage.audio.dsp import crossfade_concat, normalize_loudness, rms, to_dbfs
from mirage.audio.frontend import assemble, plan_groups
from mirage.audio.io import encode_wav, load_audio, read_wav_metadata
from mirage.audio.mel import log_mel
from mirage.audio.pitch import f0_stats, yin
from mirage.audio.snr import estimate_snr_db
from mirage.audio.vad import energy_vad
from mirage.config import FrontEndConfig


def harmonic(f0=150.0, sr=16000, dur=1.5, seed=0):
    t = np.arange(int(sr * dur)) / sr
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    return (0.2 * x / np.abs(x).max()).astype(np.float32)


def test_yin_tracks_pitch():
    for f0 in (90.0, 150.0, 260.0):
        f, ap, _ = yin(harmonic(f0), 16000)
        assert abs(np.median(f) - f0) / f0 < 0.02
        assert np.median(ap) < 0.2
    st = f0_stats(harmonic(200.0), 16000)
    assert st.valid and abs(st.median_hz - 200) < 4


def test_energy_vad_and_snr(rng):
    sr = 16000
    x = 0.003 * rng.standard_normal(sr * 4).astype(np.float32)
    x[sr: 2 * sr] += harmonic(150, sr, 1.0)
    x[int(2.6 * sr): int(3.4 * sr)] += harmonic(180, sr, 0.8)
    segs = energy_vad(x, sr)
    assert len(segs) == 2 and abs(segs[0][0] - 1.0) < 0.1
    snr = estimate_snr_db(x, sr, segs)
    assert 25 < snr < 40  # signal rms ~0.08 vs noise 0.003 -> ~29 dB


def test_wav_metadata_roundtrip():
    y = harmonic(dur=0.5)
    data = encode_wav(y, 16000, {"comment": "AI-GENERATED SPEECH test", "software": "Mirage"})
    meta = read_wav_metadata(data)
    assert "AI-GENERATED" in meta["comment"]
    z, sr = load_audio(data)
    assert sr == 16000 and abs(len(z) - len(y)) <= 1 and np.max(np.abs(z - y)) < 1e-3


def test_crossfade_and_loudness():
    a, b = np.ones(24000, np.float32) * 0.1, np.ones(24000, np.float32) * 0.1
    out = crossfade_concat([a, b], 24000, 0.1)
    assert len(out) == 48000 - 2400
    y = normalize_loudness(harmonic(), -20.0)
    assert abs(to_dbfs(rms(y)) + 20.0) < 0.6 and np.max(np.abs(y)) <= 0.97


def test_plan_groups_and_assemble():
    cfg = FrontEndConfig(max_anchor_sec=10.0)
    speech = [(0.5 + 2.5 * i, 2.5 + 2.5 * i) for i in range(10)]  # 10 x 2 s islands, 0.5 s gaps
    groups = plan_groups(speech, cfg)
    assert len(groups) >= 2 and all(g for g in groups)
    x = np.zeros(int(30 * 24000), np.float32)
    audio, islands = assemble(x, 24000, groups[0], cfg.max_pause_sec, cfg.edge_pad_sec)
    assert len(audio) / 24000 <= cfg.max_anchor_sec + 0.5 and len(islands) == len(groups[0])


def test_log_mel_matches_f5_shape():
    y = harmonic(sr=24000, dur=1.0)
    mel = log_mel(y)
    assert mel.shape == (24000 // 256 + 1, 100)
    assert float(mel.min()) >= np.log(1e-5) - 1e-4
