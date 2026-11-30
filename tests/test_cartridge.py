import numpy as np
import pytest
import torch

from mirage.config import SubspaceConfig
from mirage.safety.consent import ConsentError, ConsentRecord
from mirage.speaker.cartridge import Anchor, CartridgeError, SpeakerCartridge, f5_reference_text
from mirage.speaker.subspace import fit_subspace
from mirage.speaker.weighting import barycentric_weights, leave_one_out_consistency, quality_scores
from tests.conftest import make_speaker_frames


def make_cartridge(d=100, n_clips=3):
    mels, masks, _, _ = make_speaker_frames(n_clips=n_clips, d=d, frames=300)
    weights = [0.4, 0.4, 0.2] if n_clips == 3 else [1.0 / n_clips] * n_clips
    sub = fit_subspace(mels, masks, weights, SubspaceConfig(rank="auto", rank_min=2))
    anchors = [Anchor(mel=m.half(), speech_mask=k, text=f"anchor number {i}", weight=w, duration_sec=3.2, snr_db=30.0,
                      asr_confidence=0.9, consistency=0.8, quality=2.5, f0={"median_hz": 150.0}, source=f"clip{i}.wav",
                      source_index=i, rms_dbfs=-20.0) for i, (m, k, w) in enumerate(zip(mels, masks, weights))]
    emb = np.random.default_rng(0).standard_normal(192).astype(np.float32)
    return SpeakerCartridge(label="test voice", anchors=anchors, subspace=sub, embedding=emb / np.linalg.norm(emb),
                            f0={"median_hz": 150.0, "lo_hz": 110.0, "hi_hz": 220.0, "std_st": 2.0},
                            self_similarity=0.8, consent=ConsentRecord.create(True, "test voice", "self", ["ab" * 32]))


@pytest.mark.parametrize("encrypt", [False, True])
def test_roundtrip_is_lossless_and_signed(encrypt):
    if encrypt:
        pytest.importorskip("cryptography")
    cart, key = make_cartridge(), b"k" * 32
    blob = cart.to_bytes(key, encrypt_payload=encrypt)
    back = SpeakerCartridge.from_bytes(blob, key)
    assert back.id == cart.id and back.label == cart.label and len(back.anchors) == 3
    assert torch.allclose(back.anchors[1].mel, cart.anchors[1].mel.float(), atol=1e-2)
    assert torch.allclose(back.subspace.basis, cart.subspace.basis, atol=1e-6)
    assert back.subspace.rank == cart.subspace.rank and back.consent.attested
    assert back.anchors[0].prompt_text == "anchor number 0. "


def test_tampering_and_foreign_keys_are_rejected():
    cart, key = make_cartridge(), b"k" * 32
    blob = bytearray(cart.to_bytes(key, encrypt_payload=False))
    blob[-10] ^= 0xFF
    with pytest.raises(CartridgeError):
        SpeakerCartridge.from_bytes(bytes(blob), key)
    with pytest.raises(CartridgeError):
        SpeakerCartridge.from_bytes(cart.to_bytes(key, encrypt_payload=False), b"x" * 32)


def test_consent_is_mandatory():
    with pytest.raises(ConsentError):
        ConsentRecord.create(False, "someone")
    with pytest.raises(ConsentError):
        ConsentRecord.create(True, "someone", relationship="found it online")


def test_spoken_consent_assessment():
    from mirage.safety.consent import assess_spoken_consent, spoken_consent_text

    expected = spoken_consent_text("Rohit Kumar")
    ok = assess_spoken_consent("I, Rohit Kumar, confirm that this is my own voice and I consent to Mirage creating a "
                               "synthetic copy of it.", expected, similarity=0.72)
    assert ok["verified"] and ok["wer"] == 0.0
    misheard_name = assess_spoken_consent("I, Rohith Cumar, confirm that this is my own voice and I consent to mirage "
                                          "creating a synthetic copy of it", expected, similarity=0.72)
    assert misheard_name["verified"]  # ASR name errors are tolerated
    wrong_words = assess_spoken_consent("The birch canoe slid on the smooth planks.", expected, similarity=0.9)
    assert not wrong_words["verified"] and "consent sentence" in wrong_words["reasons"][0]
    other_voice = assess_spoken_consent(expected, expected, similarity=0.12)
    assert not other_voice["verified"] and "voice does not match" in other_voice["reasons"][0]
    rec = ConsentRecord.create(True, "Rohit Kumar")
    assert rec.verification == "self-attested"
    rec.spoken = ok
    assert rec.verification == "spoken-verified"
    assert ConsentRecord.from_dict(rec.to_dict()).verification == "spoken-verified"


def test_purge_zeroises():
    cart = make_cartridge()
    mel = cart.anchors[0].mel
    cart.purge()
    assert float(mel.abs().sum()) == 0 and not cart.anchors and float(cart.subspace.basis.abs().sum()) == 0


def test_reference_text_convention():
    assert f5_reference_text("hello there") == "hello there. "
    assert f5_reference_text("Really?") == "Really? "


def test_acoustic_novelty_rewards_new_directions_not_channel_offsets():
    from mirage.speaker.weighting import acoustic_novelty

    mels, masks, mu, A = make_speaker_frames(n_clips=3, d=20, frames=400)
    g = torch.Generator().manual_seed(5)
    new_dir = torch.randn(20, generator=g)
    new_dir = new_dir - A @ (A.T @ new_dir)
    new_dir = new_dir / new_dir.norm()
    expressive = mels[0] + torch.randn(400, 1, generator=g) * 2.0 * new_dir  # varies along an unseen direction
    other_mic = mels[1] + 3.0  # same variation, different channel offset
    nov = acoustic_novelty([mels[2], other_mic, expressive], [masks[0]] * 3, rank=4)
    # expected for the expressive clip: var(new_dir) / total var = 4 / (9 + 4 + 2.25 + 4) ~ 0.21
    assert nov[2] > 0.15 and nov[2] > 3 * max(nov[0], nov[1])
    assert nov[1] < 0.05  # a pure channel offset is not counted as diversity


def test_weighting_downweights_outlier():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(192)
    embs = np.stack([base + 0.3 * rng.standard_normal(192) for _ in range(3)] + [rng.standard_normal(192)])
    cons = leave_one_out_consistency(embs)
    assert cons[3] < min(cons[:3]) - 0.3
    q = quality_scores(np.full(4, 30.0), np.full(4, 6.0), cons, np.full(4, 0.9), np.zeros(4))
    w = barycentric_weights(q, 0.5)
    assert w[3] < 0.1 and abs(w.sum() - 1) < 1e-9
    assert np.allclose(barycentric_weights(q, mode="uniform"), 0.25)
