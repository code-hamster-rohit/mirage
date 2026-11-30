"""Best-of-N take selection: the gate's rule and the offline study analysis (no neural models)."""

import csv

import pytest

from mirage.safety.gate import GateResult, select_best


def g(sim, wer, passed=True, f0_ok=True):
    return GateResult(passed=passed, wer=wer, sim=sim, f0_median_hz=None, f0_ok=f0_ok)


def test_single_take_is_kept():
    assert select_best([g(0.5, 0.3, passed=False)]) == 0
    with pytest.raises(ValueError):
        select_best([])


def test_similarity_decides_between_equally_intelligible_takes():
    assert select_best([g(0.80, 0.0), g(0.86, 0.0), g(0.83, 0.0)]) == 1
    # one misheard word in a long chunk (within tolerance) does not override a clearly better voice match
    assert select_best([g(0.80, 0.0), g(0.86, 0.04)], wer_tolerance=0.05) == 1


def test_intelligibility_comes_before_similarity():
    assert select_best([g(0.80, 0.0), g(0.90, 0.25)], wer_tolerance=0.05) == 0
    assert select_best([g(0.80, 0.0), g(0.86, 0.04)], wer_tolerance=0.0) == 0


def test_passing_takes_beat_failing_ones_and_pitch_matters():
    assert select_best([g(0.95, 0.0, passed=False, f0_ok=False), g(0.70, 0.0)]) == 1
    # nothing passes: the in-range pitch wins, then similarity
    assert select_best([g(0.39, 0.0, passed=False, f0_ok=False), g(0.35, 0.0, passed=False)]) == 1


def test_missing_similarity_falls_back_to_wer():
    assert select_best([g(None, 0.1), g(None, 0.0)], wer_tolerance=0.2) == 1


class _StubParts:
    """Stand-ins for the sampler, vocoder and gate so the engine's take loop runs without neural models."""

    def __init__(self, sims, passed=None):
        self.sims, self.passed, self.calls = list(sims), passed, 0
        self.anchor_weights: list[float] = []

    def sample(self, anchors, text, cfg, subspace=None, frames=None, seed=None, progress=None):
        import torch

        from mirage.synthesis.msfs import SampleOutput

        self.anchor_weights = [a.weight for a in anchors]
        return SampleOutput(mel=torch.zeros(20, 100), frames=20, seed=seed, forward_passes=1, elapsed_sec=0.0)

    def decode(self, mel):
        import numpy as np

        return np.random.default_rng(self.calls).standard_normal(24000).astype("float32") * 0.05

    def evaluate(self, wave, sr, text, embedding, f0_bounds, check_asr=True):
        i = self.calls
        self.calls += 1
        ok = True if self.passed is None else self.passed[i]
        return GateResult(passed=ok, wer=0.0, sim=self.sims[i], f0_median_hz=None, f0_ok=True)


def _stub_engine(tmp_path, parts, **gate):
    from mirage.config import GateConfig, MirageConfig
    from mirage.engine import MirageEngine

    class Engine(MirageEngine):
        gate = property(lambda self: parts)

    eng = Engine(MirageConfig(home=str(tmp_path), device="cpu", gate=GateConfig(**gate)))
    eng._sampler, eng._vocoder = parts, parts
    return eng


@pytest.mark.parametrize("takes,expect_attempts,expect_kept", [(1, 1, 0), (3, 3, 1)])
def test_engine_keeps_the_best_of_n_takes(tmp_path, takes, expect_attempts, expect_kept):
    from mirage.engine import SynthesisOptions
    from tests.test_cartridge import make_cartridge

    parts = _StubParts([0.70, 0.90, 0.80])
    res = _stub_engine(tmp_path, parts).synthesize(
        make_cartridge(), "Hello there.", SynthesisOptions(preset=None, gate=True, candidates=takes, seed=1, watermark=False))
    chunk = res.report["chunks"][0]
    assert chunk["attempts"] == expect_attempts and chunk["chosen_attempt"] == expect_kept
    assert res.report["params"]["best_of"] == takes
    assert chunk["gate"]["sim"] == pytest.approx([0.70, 0.90, 0.80][expect_kept])


def test_engine_retries_beyond_n_only_while_nothing_passes(tmp_path):
    from mirage.engine import SynthesisOptions
    from tests.test_cartridge import make_cartridge

    parts = _StubParts([0.30, 0.35, 0.60, 0.95], passed=[False, False, True, True])
    res = _stub_engine(tmp_path, parts).synthesize(make_cartridge(), "Hello there.", SynthesisOptions(
        preset=None, gate=True, candidates=2, max_retries=3, seed=1, watermark=False))
    chunk = res.report["chunks"][0]
    assert chunk["attempts"] == 3 and chunk["chosen_attempt"] == 2  # stops at the first pass after the 2 required takes


def test_default_quality_preset_uses_every_clip_and_one_take(tmp_path):
    from mirage.config import DEFAULT_PRESET, PRESETS
    from mirage.engine import SynthesisOptions
    from tests.test_cartridge import make_cartridge

    assert DEFAULT_PRESET == "quality" and PRESETS["quality"]["msfs"]["anchor_schedule"] == "full"
    # best-of-N is opt-in: its gain was not confirmed on the test speakers (docs/EVALUATION.md)
    assert all(p["gate"].get("candidates", 1) == 1 for p in PRESETS.values())
    parts = _StubParts([0.70, 0.90, 0.80])
    res = _stub_engine(tmp_path, parts).synthesize(make_cartridge(n_clips=5), "Hello there.",
                                                   SynthesisOptions(seed=1, watermark=False))  # default preset
    chunk = res.report["chunks"][0]
    assert res.report["params"]["best_of"] == 1 and chunk["attempts"] == 1 and chunk["chosen_attempt"] == 0
    assert res.report["params"]["n_anchors"] == 5  # no anchor cap


@pytest.mark.parametrize("n_clips,options,expect_takes", [
    (5, {}, 2),  # 10 // 5 anchors: every clip stays an anchor, two takes
    (5, {"candidates": 3}, 3),  # an explicit request overrides the budget
    (5, {"msfs": {"anchor_schedule": "cyclic"}}, 3),  # one anchor per step: the budget allows all three takes
    (2, {}, 3),
])
def test_take_budget_scales_with_the_number_of_clips(tmp_path, n_clips, options, expect_takes):
    from mirage.engine import SynthesisOptions
    from tests.test_cartridge import make_cartridge

    parts = _StubParts([0.70, 0.90, 0.80])
    eng = _stub_engine(tmp_path, parts, candidates=3, take_budget=10)  # a config that opts in to best-of-3
    res = eng.synthesize(make_cartridge(n_clips=n_clips), "Hello there.",
                         SynthesisOptions(seed=1, watermark=False, **options))  # Quality: full schedule
    assert res.report["params"]["best_of"] == expect_takes
    assert res.report["chunks"][0]["attempts"] == expect_takes and res.report["params"]["n_anchors"] == n_clips


def test_anchor_cap_keeps_the_highest_weight_clips(tmp_path):
    from mirage.engine import SynthesisOptions
    from tests.test_cartridge import make_cartridge

    parts = _StubParts([0.9])
    cart = make_cartridge()  # anchor weights 0.4, 0.4, 0.2
    res = _stub_engine(tmp_path, parts).synthesize(cart, "Hello there.", SynthesisOptions(
        preset=None, msfs={"max_anchors": 2}, gate=False, seed=1, watermark=False))
    assert res.report["params"]["n_anchors"] == 2
    assert parts.anchor_weights == pytest.approx([0.4, 0.4])


def test_study_analysis_simulates_best_of_k(tmp_path):
    from mirage.eval import selection_study as st

    fields = st.FIELDS
    rows = []
    for spk in ("s1", "s2", "s3", "s4", "s5", "s6"):
        for tgt in ("t1", "t2"):
            uid = f"{spk}_{tgt}"
            # full3: take 1 has the better gate similarity and is also better for the independent judge
            for take, (gsim, judge) in enumerate([(0.80, 0.90), (0.85, 0.93), (0.70, 0.91)]):
                rows.append({"speaker": spk, "target": uid, "base": "full3", "take": take, "seed": take, "duration": 5,
                             "compute_sec": 10, "gate_sec": 1, "gate_sim": gsim, "gate_wer": 0.0, "gate_f0_ok": 1,
                             "gate_passed": 1, "sim_ecapa_ref": gsim, "sim_ecapa_gt": judge - 0.3,
                             "sim_wavlm_ref": judge, "sim_wavlm_gt": judge, "wer": 0.0, "squim_mos": 4.3})
            rows.append({**rows[-3], "base": "A_1shot", "take": 0, "sim_wavlm_gt": 0.85, "compute_sec": 3})
    with open(tmp_path / "takes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    s = st.summarize(tmp_path)
    by = {(e["base"], e["k"], e["rule"]): e for e in s["table"]}
    assert by[("full3", 1, "first take")]["sim_wavlm_gt"] == pytest.approx(0.90)
    best2 = by[("full3", 2, "gate (tol 0.05)")]
    assert best2["sim_wavlm_gt"] == pytest.approx(0.93) and best2["d_sim_wavlm_gt"]["mean"] == pytest.approx(0.03)
    assert best2["cost_x"] == pytest.approx(22 / 10)  # two takes + two gate checks vs one take
    assert by[("full3", 3, "gate (tol 0.05)")]["sim_wavlm_gt"] == pytest.approx(0.93)  # take 2 is worse, not chosen
    assert by[("A_1shot", 1, "first take")]["d_sim_wavlm_gt"]["mean"] == pytest.approx(-0.05)
    assert (tmp_path / "selection_summary.md").exists()
    assert not s["timed"]  # runs without timing columns still summarise


def test_speech_timing_and_pace_columns(tmp_path):
    import math

    import numpy as np

    from mirage.audio.vad import VoiceActivityDetector
    from mirage.eval import selection_study as st

    sr = 16000
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    x = np.concatenate([np.zeros(sr // 2, np.float32), tone, np.zeros(int(0.3 * sr), np.float32)])
    tim = st.speech_timing(VoiceActivityDetector(use_silero=False), x)
    assert tim["lead_sec"] == pytest.approx(0.5, abs=0.05) and tim["trail_sec"] == pytest.approx(0.3, abs=0.05)
    assert tim["speech_sec"] == pytest.approx(1.0 + 2 * st.PACE_PAD, abs=0.06)

    rows = []
    for spk in ("s1", "s2", "s3", "s4", "s5"):
        real = {"speech_sec": 5.0}
        for base, speech, lead in (("full3", 4.5, 0.6), ("full3_pause0.5", 4.9, 0.7)):
            rows.append({"speaker": spk, "target": f"{spk}_t", "base": base, "take": 0, "compute_sec": 10,
                         "gate_sec": 1, "sim_wavlm_gt": 0.9, "wer": 0.0,
                         **st.pace_fields({"lead_sec": lead, "trail_sec": 0.0, "speech_sec": speech}, real)})
    with open(tmp_path / "takes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=st.FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    s = st.summarize(tmp_path)
    by = {(e["base"], e["k"], e["rule"]): e for e in s["table"]}
    pause = by[("full3_pause0.5", 1, "first take")]
    assert s["timed"] and by[("full3", 1, "first take")]["pace_log"] == pytest.approx(math.log(0.9))
    assert pause["d_pace_err"]["mean"] == pytest.approx(math.log(5 / 4.9) - math.log(5 / 4.5))
    assert pause["d_lead_sec"]["mean"] == pytest.approx(0.1)
    assert "opening pause" in (tmp_path / "selection_summary.md").read_text(encoding="utf-8")
