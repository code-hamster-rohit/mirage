"""Best-of-N take selection study.

Question: if the engine generates several takes of each chunk and keeps the one the quality gate prefers, does the
clone get closer to the real speaker? And is that better value than spending the same compute on more clips?

For every target utterance and base configuration, N takes are generated with the engine's own retry seeds. Each take
is scored twice:

* by the quality gate, exactly as the engine scores it (ECAPA similarity to the voice cartridge, faster-whisper
  small.en WER, pitch range);
* by the independent judges of the benchmark (Whisper-large-v3-turbo WER, ECAPA and WavLM similarity to a *held-out*
  recording of the speaker, SQUIM-MOS).

Best-of-k for every k <= N is then simulated offline with :func:`mirage.safety.gate.select_best`, the same function
the engine uses, so a single run measures the whole curve without generating anything twice. Because the gate
selects with ECAPA, the ECAPA-vs-references score is optimistic for selected takes; the similarity to the held-out
recording (especially WavLM, a different model) is the honest measure.

    python -m mirage.eval.selection_study --exclude-from runs/bench_main/results.csv --speakers 16 --targets 2 \
        --out runs/selection_dev
    python -m mirage.eval.selection_study --out runs/selection_dev --summarize-only

The same harness, with one take per base, compares sampler settings of the Quality preset:

    python -m mirage.eval.selection_study --exclude-from runs/bench_main/results.csv --speakers 16 --targets 2 \
        --bases full3,full3_nfe64,full3_cfg1.5,full3_cfg2.5,full3_cfg3 --takes 1 --out runs/steps_cfg_dev

and the time allowed for the opening pause the model makes before its first word (speaking-pace study):

    python -m mirage.eval.selection_study --exclude-from runs/bench_main/results.csv --speakers 16 --targets 2 \
        --bases full3,full3_pause0.25,full3_pause0.5 --takes 1 --out runs/pause_dev

Every take is also timed with voice-activity detection, and so is the held-out recording of the same sentence. The
ratio of their speech times measures the clone's pace (columns ``lead_sec``, ``speech_sec``, ``pace_log`` …).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mirage.audio.frontend import _compressed_duration
from mirage.audio.io import resample
from mirage.config import SAMPLE_RATE
from mirage.engine import SynthesisOptions
from mirage.eval.benchmark import Benchmark
from mirage.eval.data import build_cases, load_libritts_r
from mirage.eval.metrics import sim
from mirage.safety.gate import GateResult, select_best
from mirage.utils.log import get_logger

log = get_logger("mirage.selection")

RETRY_SEED_STEP = 104729  # the engine seeds chunk c, attempt a with base + 7919 * c + 104729 * a

_FULL = {"steer_mode": "window", "anchor_schedule": "full", "weighting": "quality"}
_CYC = {"steer_mode": "window", "anchor_schedule": "cyclic", "weighting": "quality"}
BASES: dict[str, dict] = {
    "A_1shot": {"k": 1, "n": 1, "msfs": {"steer_mode": "none", "anchor_schedule": "full", "weighting": "uniform"}},
    "full3": {"k": 3, "n": 3, "msfs": _FULL},  # = D_msfs3, the Quality preset with three clips
    "full5": {"k": 5, "n": 2, "msfs": _FULL},  # the Quality preset with five clips, every one an anchor
    "cyc5": {"k": 5, "n": 3, "msfs": _CYC},  # = D_msfs5_cyc
    # five clips, barycentre over the three highest-weight anchors (the subspace still uses all five)
    "cap3of5": {"k": 5, "n": 3, "msfs": {**_FULL, "max_anchors": 3}},
    # sampler settings of the Quality preset (the reference full3 uses F5-TTS's 32 steps and CFG 2); one take each
    "full3_nfe64": {"k": 3, "n": 1, "msfs": {**_FULL, "nfe_steps": 64}},
    "full3_cfg1.5": {"k": 3, "n": 1, "msfs": {**_FULL, "cfg_strength": 1.5}},
    "full3_cfg2.5": {"k": 3, "n": 1, "msfs": {**_FULL, "cfg_strength": 2.5}},
    "full3_cfg3": {"k": 3, "n": 1, "msfs": {**_FULL, "cfg_strength": 3.0}},
    # extra time for the pause the model makes before its first word (speaking-pace study); one take each
    "full3_pause0.25": {"k": 3, "n": 1, "msfs": {**_FULL, "opening_pause_sec": 0.25}},
    "full3_pause0.5": {"k": 3, "n": 1, "msfs": {**_FULL, "opening_pause_sec": 0.5}},
}
REFERENCE = ("full3", 1, "first take")
FIELDS = ["speaker", "target", "base", "take", "seed", "duration", "compute_sec", "gate_sec", "gate_sim", "gate_wer",
          "gate_f0_ok", "gate_passed", "sim_ecapa_ref", "sim_ecapa_gt", "sim_wavlm_ref", "sim_wavlm_gt", "wer",
          "squim_mos", "lead_sec", "trail_sec", "speech_sec", "real_speech_sec", "pace_log", "pace_err", "hyp",
          "gate_hyp"]
METRICS = ["sim_wavlm_gt", "sim_ecapa_gt", "sim_ecapa_ref", "wer", "squim_mos"]
# pace: pace_log = ln(speech time of the take / speech time of the held-out recording of the same sentence);
# pace_err = |pace_log|; lead/trail = silence before the first and after the last word (absent in older runs)
PACE_METRICS = ["pace_err", "pace_log", "lead_sec", "trail_sec"]
PACE_PAUSE_CAP, PACE_PAD = 0.40, 0.10  # the front-end's pause compression and edge padding


def speech_timing(vad, wave16: np.ndarray) -> dict:
    """Opening pause, closing silence and speech time of a 16 kHz clip.

    Speech time counts every pause up to 0.4 s plus 0.1 s at each edge, which is how the front-end cuts reference
    clips. It is measured alike on generated takes and on held-out recordings, so their ratio measures the clone's pace.
    """
    segs = vad.segments(np.asarray(wave16, dtype=np.float32))
    total = len(wave16) / 16000
    if not segs:
        return {"lead_sec": total, "trail_sec": 0.0, "speech_sec": 0.0}
    return {"lead_sec": float(segs[0][0]), "trail_sec": float(max(0.0, total - segs[-1][1])),
            "speech_sec": float(_compressed_duration(segs, PACE_PAUSE_CAP, PACE_PAD))}


def pace_fields(take: dict, real: dict) -> dict:
    """Timing columns of a take row, given the timing of the held-out recording."""
    row = {**take, "real_speech_sec": real["speech_sec"], "pace_log": None, "pace_err": None}
    if take["speech_sec"] > 0 and real["speech_sec"] > 0:
        row["pace_log"] = math.log(take["speech_sec"] / real["speech_sec"])
        row["pace_err"] = abs(row["pace_log"])
    return row
RULES: dict[str, object] = {
    "first take": None,  # no selection: what a single generation gives
    "gate (tol 0.05)": 0.05,  # the engine default
    "gate (tol 0)": 0.0,
    "gate (tol 0.10)": 0.10,
    "ECAPA only": "sim",
    "oracle WavLM-GT": "oracle",  # upper bound, not deployable (uses the held-out recording)
}


class SelectionStudy(Benchmark):
    def __init__(self, out: Path, n_speakers: int, n_targets: int, split: str, seed: int, exclude: set[str],
                 bases: dict[str, dict]) -> None:
        super().__init__(out, n_speakers=n_speakers, n_targets=n_targets, n_long=0, configs=[], ablations=False,
                         watermark=False, split=split, seed=seed, exclude=exclude)
        self.bases = bases
        self.takes_path = self.out / "takes.csv"
        self.done_takes: set[tuple] = set()
        if self.takes_path.exists():
            with open(self.takes_path, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.done_takes.add((r["speaker"], r["target"], r["base"], int(r["take"])))

    def _write_take(self, row: dict) -> None:
        new = not self.takes_path.exists()
        with open(self.takes_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def run(self) -> dict:
        t_start = time.time()
        utts = load_libritts_r(self.split)
        if self.exclude:
            utts = [u for u in utts if u.speaker not in self.exclude]
        cases = build_cases(utts, n_speakers=self.n_speakers, n_targets=self.n_targets, seed=self.seed)
        with open(self.out / "speakers.json", "w", encoding="utf-8") as fh:
            json.dump(sorted(c.speaker for c in cases), fh)
        log.info("selection study: %d speakers x %d targets, bases %s", len(cases), self.n_targets, list(self.bases))
        nmr = self._nmr(utts, {c.speaker for c in cases})
        gate = self.engine.gate
        for si, case in enumerate(cases):
            ctx = self._prepare(case)
            for ti, target in enumerate(case.targets):
                gt16 = resample(*target.wave(), 16000)
                gt_e, gt_w = self.judges.ecapa_embed(gt16), self.judges.wavlm_embed(gt16)
                real_timing = speech_timing(self.engine.vad, gt16)
                base_seed = 1000 * si + ti  # same seeds as the main benchmark
                for name, spec in self.bases.items():
                    cart = ctx["carts"].get(("multi", spec["k"], None))
                    if cart is None:
                        continue
                    for take in range(spec["n"]):
                        if (case.speaker, target.uid, name, take) in self.done_takes:
                            continue
                        seed = base_seed + RETRY_SEED_STEP * take
                        res = self.engine.synthesize(cart, target.text, SynthesisOptions(
                            preset=None, msfs=spec["msfs"], gate=False, watermark=False, seed=seed))
                        m = res.report["metrics"]
                        t0 = time.perf_counter()
                        g = gate.evaluate(res.wave, SAMPLE_RATE, res.report["text"], cart.embedding, cart.f0)
                        gate_sec = time.perf_counter() - t0
                        w16 = resample(res.wave, SAMPLE_RATE, 16000)
                        wer, hyp = self.judges.wer(w16, target.text)
                        e, wv = self.judges.ecapa_embed(w16), self.judges.wavlm_embed(w16)
                        row = {"speaker": case.speaker, "target": target.uid, "base": name, "take": take, "seed": seed,
                               "duration": m["duration_sec"], "compute_sec": m["sample_sec"] + m["vocode_sec"],
                               "gate_sec": gate_sec, "gate_sim": g.sim, "gate_wer": g.wer, "gate_f0_ok": int(g.f0_ok),
                               "gate_passed": int(g.passed), "sim_ecapa_ref": sim(e, ctx["ref_e"]),
                               "sim_ecapa_gt": sim(e, gt_e), "sim_wavlm_ref": sim(wv, ctx["ref_w"]),
                               "sim_wavlm_gt": sim(wv, gt_w), "wer": wer, "squim_mos": self.judges.squim_mos(w16, nmr),
                               **pace_fields(speech_timing(self.engine.vad, w16), real_timing),
                               "hyp": hyp, "gate_hyp": g.hypothesis}
                        self._write_take(row)
                        log.info("[%d/%d] %s %s %s take %d: gate SIM %.3f WER %.2f | WavLM-GT %.3f ECAPA-GT %.3f "
                                 "WER %.3f MOS %.2f | opening pause %.2f s, speech %.2f s vs real %.2f s",
                                 si + 1, len(cases), case.speaker, target.uid, name, take, g.sim or 0.0, g.wer or 0.0,
                                 row["sim_wavlm_gt"] or 0.0, row["sim_ecapa_gt"], wer, row["squim_mos"] or 0.0,
                                 row["lead_sec"], row["speech_sec"], row["real_speech_sec"])
        summary = summarize(self.out)
        summary["wall_clock_min"] = round((time.time() - t_start) / 60, 1)
        (self.out / "selection_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return summary


# --------------------------------------------------------------------------- analysis

def _num(v):
    if v in ("", "None", None):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load_takes(out: Path) -> dict[tuple[str, str, str], list[dict]]:
    """{(speaker, target, base): [take 0, take 1, ...]} with numeric fields parsed."""
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    with open(out / "takes.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {k: (_num(v) if k not in ("speaker", "target", "base", "hyp", "gate_hyp") else v) for k, v in r.items()}
            row["take"] = int(row["take"])
            groups[(r["speaker"], r["target"], r["base"])].append(row)
    for takes in groups.values():
        takes.sort(key=lambda t: t["take"])
    return groups


def pick(takes: list[dict], rule: object) -> int:
    """Index of the take a selection rule keeps (the engine's rule is select_best)."""
    if rule is None or len(takes) == 1:
        return 0
    if rule == "sim":
        return max(range(len(takes)), key=lambda i: takes[i]["gate_sim"] if takes[i]["gate_sim"] is not None else -1)
    if rule == "oracle":
        return max(range(len(takes)), key=lambda i: takes[i]["sim_wavlm_gt"] if takes[i]["sim_wavlm_gt"] is not None
                   else -1)
    results = [GateResult(passed=bool(t["gate_passed"]), wer=t["gate_wer"], sim=t["gate_sim"], f0_median_hz=None,
                          f0_ok=bool(t["gate_f0_ok"])) for t in takes]
    return select_best(results, float(rule))


def _cluster_ci(diffs: dict[str, list[float]], n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean paired difference, resampling *speakers* (targets of one speaker are not independent)."""
    spk = list(diffs)
    sums = np.array([np.sum(diffs[s]) for s in spk])
    counts = np.array([len(diffs[s]) for s in spk])
    idx = np.random.default_rng(seed).integers(0, len(spk), size=(n_boot, len(spk)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _speaker_wilcoxon(diffs: dict[str, list[float]]) -> float:
    means = np.array([np.mean(v) for v in diffs.values()])
    if len(means) < 5 or not np.any(means != 0):
        return float("nan")
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(means).pvalue)
    except Exception:
        return float("nan")


def summarize(out: Path) -> dict:
    groups = load_takes(out)
    bases = list(dict.fromkeys(b for (_, _, b) in groups))
    items = sorted({(s, t) for (s, t, _) in groups})
    selected: dict[tuple[str, int, str], dict[tuple[str, str], dict]] = {}
    for b in bases:
        n = max(len(groups[(s, t, bb)]) for (s, t, bb) in groups if bb == b)
        for k in range(1, n + 1):
            for rname, rule in RULES.items():
                if k == 1 and rname != "first take":
                    continue
                sel = {}
                for s, t in items:
                    takes = groups.get((s, t, b), [])[:k]
                    if len(takes) < k:
                        continue
                    chosen = dict(takes[pick(takes, rule)])
                    chosen["cost_sec"] = sum(x["compute_sec"] for x in takes) + (
                        sum(x["gate_sec"] or 0.0 for x in takes) if k > 1 else 0.0)
                    sel[(s, t)] = chosen
                selected[(b, k, rname)] = sel

    ref = selected.get(REFERENCE, {})
    ref_cost = np.mean([r["cost_sec"] for r in ref.values()]) if ref else float("nan")
    timed = any(t.get("pace_err") is not None for takes in groups.values() for t in takes)
    table = []
    for (b, k, rname), sel in selected.items():
        entry = {"base": b, "k": k, "rule": rname, "n": len(sel),
                 "cost_x": float(np.mean([r["cost_sec"] for r in sel.values()]) / ref_cost) if sel else None}
        for m in METRICS + (PACE_METRICS if timed else []):
            vals = [r.get(m) for r in sel.values() if r.get(m) is not None]
            entry[m] = float(np.mean(vals)) if vals else None
            diffs: dict[str, list[float]] = defaultdict(list)
            wins = []
            for key, r in sel.items():
                if key in ref and r.get(m) is not None and ref[key].get(m) is not None:
                    diffs[key[0]].append(r[m] - ref[key][m])
                    wins.append(r[m] > ref[key][m])
            if diffs and (b, k, rname) != REFERENCE:
                flat = [d for v in diffs.values() for d in v]
                lo, hi = _cluster_ci(diffs)
                entry[f"d_{m}"] = {"mean": float(np.mean(flat)), "lo": lo, "hi": hi,
                                   "p_speakers": _speaker_wilcoxon(diffs), "win": float(np.mean(wins))}
        table.append(entry)
    summary = {"reference": list(REFERENCE), "n_items": len(items), "n_speakers": len({s for s, _ in items}),
               "timed": timed, "table": table}
    write_markdown(out, summary)
    return summary


def _d(entry: dict, m: str, digits: int = 3) -> str:
    d = entry.get(f"d_{m}")
    if not d:
        return "—"
    p = d["p_speakers"]
    return f"{d['mean']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]" + (f" p={p:.2g}" if p == p else "")


def write_markdown(out: Path, s: dict) -> None:
    lines = [f"# Best-of-N selection study ({s['n_speakers']} speakers, {s['n_items']} targets)", "",
             f"Reference: {' / '.join(map(str, s['reference']))}. Δ = candidate − reference, paired by target; "
             "95% CI from a speaker-cluster bootstrap; p = Wilcoxon over per-speaker mean differences. "
             "ECAPA-ref is optimistic for gate-selected takes (the gate selects with ECAPA).", "",
             "| base | best of | rule | cost × | WavLM-GT | Δ WavLM-GT | ECAPA-GT | Δ ECAPA-GT | ECAPA-ref | WER | Δ WER | "
             "SQUIM | Δ SQUIM |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in s["table"]:
        f = lambda m, dg=3: "—" if e[m] is None else f"{e[m]:.{dg}f}"
        lines.append(f"| {e['base']} | {e['k']} | {e['rule']} | {e['cost_x']:.2f} | {f('sim_wavlm_gt')} | "
                     f"{_d(e, 'sim_wavlm_gt')} | {f('sim_ecapa_gt')} | {_d(e, 'sim_ecapa_gt')} | {f('sim_ecapa_ref')} | "
                     f"{f('wer')} | {_d(e, 'wer')} | {f('squim_mos', 2)} | {_d(e, 'squim_mos', 2)} |")
    if s.get("timed"):
        lines += ["", "## Pace (speech time vs the held-out recording of the same sentence)", "",
                  "Speech time = voice-activity span with pauses capped at 0.4 s, plus 0.1 s at each edge, measured "
                  "alike on takes and recordings. Ratio = exp(mean ln(take / recording)); below 1 = the clone speaks "
                  "faster than the speaker. Pace error = mean |ln ratio| (in %). Opening pause = silence before the "
                  "first word.", "",
                  "| base | best of | rule | speech ratio | Δ ln ratio | pace error % | Δ pace error | opening pause s | "
                  "Δ opening pause | closing silence s |", "|---|---|---|---|---|---|---|---|---|---|"]
        for e in s["table"]:
            if e.get("pace_err") is None:
                continue
            lines.append(f"| {e['base']} | {e['k']} | {e['rule']} | {math.exp(e['pace_log']):.3f} | "
                         f"{_d(e, 'pace_log')} | {100 * e['pace_err']:.1f} | {_d(e, 'pace_err')} | "
                         f"{e['lead_sec']:.2f} | {_d(e, 'lead_sec', 2)} | {e['trail_sec']:.2f} |")
    (out / "selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/selection")
    ap.add_argument("--speakers", type=int, default=16)
    ap.add_argument("--targets", type=int, default=2)
    ap.add_argument("--split", default="test.clean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bases", default=",".join(BASES), help="comma-separated subset of " + ", ".join(BASES))
    ap.add_argument("--takes", type=int, default=None, help="override the number of takes for every base")
    ap.add_argument("--exclude-from", help="results.csv/takes.csv of runs whose speakers must be excluded (comma list)")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # the tables contain Δ/≥, which a redirected Windows console cannot encode
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(a.out)
    if a.summarize_only:
        summarize(out)
        print((out / "selection_summary.md").read_text(encoding="utf-8"))
        return
    os.environ.setdefault("MIRAGE_LOG_LEVEL", "INFO")
    exclude: set[str] = set()
    for path in filter(None, (a.exclude_from or "").split(",")):
        with open(path, newline="", encoding="utf-8") as fh:
            exclude |= {r["speaker"] for r in csv.DictReader(fh)}
    bases = {k: dict(BASES[k]) for k in a.bases.split(",") if k}
    if a.takes:
        for name, spec in bases.items():
            spec["n"] = 1 if name == "A_1shot" else a.takes
    study = SelectionStudy(out, a.speakers, a.targets, a.split, a.seed, exclude, bases)
    s = study.run()
    print((out / "selection_summary.md").read_text(encoding="utf-8"))
    print("wall clock (min):", s.get("wall_clock_min"))


if __name__ == "__main__":
    main()
