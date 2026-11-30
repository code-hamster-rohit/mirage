"""Speaking-pace study: does the length formula give each sentence the time the speaker takes to say it?

F5-TTS must be told how long the new speech will be. Mirage sets that length by formula, as F5-TTS does:

    frames = sum_k w_k * frames_k / bytes(prompt_text_k) * bytes(new text)

This study rebuilds every benchmark voice exactly as the benchmarks do: the front-end runs on the same reference
clips, and quality weights are renormalised over the first K clips. It then compares the formula's length for other
sentences of the same speaker with the real recordings of those sentences. Nothing is synthesised, because the
generated length is fixed by the formula. Letters, syllables and words are scored on the same anchors as alternative
text units. An *oracle* gives the error floor that natural variation alone sets: each speaker's average rate over
all their other sentences.

Real recordings are timed like generated takes in the selection study: the voice-activity span, with pauses capped
at 0.4 s and 0.1 s at each edge (:func:`mirage.eval.selection_study.speech_timing`).

    python -m mirage.eval.pace_study --out runs/pace_formula
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mirage.audio.frontend import ClipInput
from mirage.audio.io import resample
from mirage.config import FRAMES_PER_SEC, load_config
from mirage.eval.data import build_cases, load_libritts_r
from mirage.eval.selection_study import speech_timing
from mirage.speaker.cartridge import f5_reference_text
from mirage.speaker.weighting import barycentric_weights
from mirage.text.normalize import normalize_text
from mirage.utils.log import get_logger

log = get_logger("mirage.pace")
UNITS = ("bytes", "letters", "syllables", "words")
_VOWELS = re.compile(r"[aeiouy]+")


def syllables(word: str) -> int:
    """Heuristic English syllable count: vowel groups, minus common silent endings."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(_VOWELS.findall(w)))


def count_units(text: str) -> dict[str, int]:
    words = text.split()
    return {"bytes": len(text.encode("utf-8")), "letters": sum(c.isalpha() for c in text),
            "syllables": sum(syllables(w) for w in words), "words": len(words)}


def predicted_sec(anchors: list[tuple[int, str, float]], text: str, unit: str = "bytes") -> float:
    """Formula length in seconds of ``text`` for anchors given as (mel frames, prompt text, weight)."""
    total_w = sum(w for _, _, w in anchors)
    rate = sum(w / total_w * frames / max(1, count_units(prompt)[unit]) for frames, prompt, w in anchors)
    return rate * count_units(text)[unit] / FRAMES_PER_SEC


def _boot(x: np.ndarray, n: int = 4000, seed: int = 0) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def _wilcoxon(d: np.ndarray) -> float:
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(d).pvalue) if np.any(d != 0) else float("nan")
    except Exception:
        return float("nan")


def run(out: Path, max_sentences: int = 40, seed: int = 0, realised: dict[str, Path] | None = None) -> dict:
    from mirage.engine import MirageEngine

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = load_config(overrides={"device": "cpu", "home": str(out / "home"), "safety": {"cartridge_ttl_hours": 0}})
    engine = MirageEngine(cfg)
    utts = load_libritts_r("test.clean")
    test_cases = build_cases(utts, n_speakers=20, n_targets=2, seed=seed)  # the main benchmark's speakers and clips
    test_spk = {c.speaker for c in test_cases}
    dev_cases = build_cases([u for u in utts if u.speaker not in test_spk], n_speakers=16, n_targets=2, seed=seed)
    by_spk: dict[str, list] = defaultdict(list)
    for u in utts:
        by_spk[u.speaker].append(u)

    rows = []
    for group, cases in (("dev", dev_cases), ("test", test_cases)):
        for case in cases:
            report = engine.qualify([ClipInput(data=u.audio_bytes, name=u.uid, transcript=u.text) for u in case.refs])
            segs = sorted(report.segments, key=lambda s: s.source_index)
            voices = {}
            for k in (1, 3, 5):
                if len(segs) >= k:
                    w = barycentric_weights(np.array([s.quality for s in segs[:k]]), cfg.frontend.weight_temperature)
                    voices[k] = [(int(s.mel.shape[0]), f5_reference_text(s.transcript), float(wi))
                                 for s, wi in zip(segs[:k], w)]
            refs, targets = {u.uid for u in case.refs}, [u.uid for u in case.targets]
            pool = [u for u in sorted(by_spk[case.speaker], key=lambda u: u.uid)
                    if u.uid not in refs and u.uid not in targets and 2.5 <= u.duration <= 15.0
                    and len(u.text.split()) >= 6]
            random.Random(f"{seed}-{case.speaker}").shuffle(pool)
            for u in list(case.targets) + pool[: max(0, max_sentences - len(case.targets))]:
                real = speech_timing(engine.vad, resample(*u.wave(), 16000))
                if real["speech_sec"] <= 0:
                    continue
                text = normalize_text(u.text)
                base = {"group": group, "speaker": case.speaker, "uid": u.uid,
                        "benchmark_target": int(u.uid in targets), "bytes": count_units(text)["bytes"],
                        "real_speech_sec": real["speech_sec"], "real_raw_sec": u.duration}
                for k, anchors in voices.items():
                    for unit in UNITS:
                        rows.append({**base, "k": k, "unit": unit, "pred_sec": predicted_sec(anchors, text, unit)})
            log.info("%s %s: %d anchors, %d sentences", group, case.speaker, len(segs),
                     len({r["uid"] for r in rows if r["speaker"] == case.speaker}))

    with open(out / "pace_rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, realised)
    summary["wall_clock_min"] = round((time.time() - t0) / 60, 1)
    (out / "pace_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_markdown(out, summary)
    return summary


def summarize(rows: list[dict], realised: dict[str, Path] | None = None) -> dict:
    """Bias (mean ln(formula / real)) and error (mean |ln|) per group, clip count and unit; speakers weigh equally."""
    table = []
    for group in ("dev", "test", "all"):
        for k in (1, 3, 5):
            per_unit = {}
            for unit in UNITS:
                by: dict[str, list[float]] = defaultdict(list)
                for r in rows:
                    if r["k"] == k and r["unit"] == unit and group in ("all", r["group"]):
                        by[r["speaker"]].append(math.log(r["pred_sec"] / r["real_speech_sec"]))
                if by:
                    spk = sorted(by)
                    per_unit[unit] = (np.array([np.mean(by[s]) for s in spk]),
                                      np.array([np.mean(np.abs(by[s])) for s in spk]), sum(map(len, by.values())))
            if "bytes" not in per_unit:
                continue
            err_bytes = per_unit["bytes"][1]
            for unit, (bias, err, n) in per_unit.items():
                entry = {"group": group, "k": k, "unit": unit, "n_speakers": len(bias), "n_sentences": n,
                         "bias": float(bias.mean()), "bias_ci": _boot(bias), "error": float(err.mean()),
                         "error_ci": _boot(err)}
                if unit != "bytes":
                    d = err - err_bytes
                    entry.update(d_error=float(d.mean()), d_error_ci=_boot(d), p=_wilcoxon(d))
                table.append(entry)

    # error floor: each speaker's own average bytes rate over their other sentences (leave-one-out)
    floor = {}
    for group in ("dev", "test", "all"):
        by: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in rows:
            if r["k"] == 5 and r["unit"] == "bytes" and group in ("all", r["group"]):
                by[r["speaker"]].append((math.log(r["real_speech_sec"] / r["bytes"]), r["bytes"]))
        errs = []
        for vals in by.values():
            logs = np.array([v for v, _ in vals])
            if len(logs) > 2:
                loo = (logs.sum() - logs) / (len(logs) - 1)
                errs.append(float(np.mean(np.abs(logs - loo))))
        floor[group] = {"error": float(np.mean(errs)), "n_speakers": len(errs)}

    # per-speaker bias of the formula with five clips, and the bias against the whole recording (with its silences)
    spk_bias: dict[str, list[float]] = defaultdict(list)
    raw: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["k"] == 5 and r["unit"] == "bytes":
            spk_bias[r["speaker"]].append(math.log(r["pred_sec"] / r["real_speech_sec"]))
            raw[r["speaker"]].append(math.log(r["pred_sec"] / r["real_raw_sec"]))
    sb = np.array([np.mean(v) for v in spk_bias.values()])
    rb = np.array([np.mean(v) for v in raw.values()])
    speakers = {"min": float(sb.min()), "max": float(sb.max()), "share_beyond_10pct": float(np.mean(np.abs(np.expm1(sb)) > 0.10)),
                "bias_vs_whole_recording": float(rb.mean()), "bias_vs_whole_recording_ci": _boot(rb)}

    # the formula against the lengths the engine actually generated (benchmark targets, Quality with three clips)
    check = {}
    pred = {r["uid"]: r["pred_sec"] for r in rows if r["k"] == 3 and r["unit"] == "bytes" and r["benchmark_target"]}
    for name, path in (realised or {}).items():
        if not path.exists():
            continue
        d = [abs(math.log(float(t["duration"]) / pred[t["target"]])) for t in csv.DictReader(open(path, encoding="utf-8"))
             if t.get("base") == "full3" and t.get("take") == "0" and t["target"] in pred]
        if d:
            check[name] = {"n": len(d), "mean_abs_diff": float(np.mean(d)), "max_abs_diff": float(np.max(d))}
    return {"n_sentences": len({r["uid"] for r in rows}), "n_speakers": len({r["speaker"] for r in rows}),
            "table": table, "floor": floor, "speakers_k5": speakers, "realised_vs_formula": check}


def _pct(x: float) -> str:
    return f"{100 * math.expm1(x):+.1f}%"


def write_markdown(out: Path, s: dict) -> None:
    lines = [f"# Speaking pace: the length formula vs real recordings ({s['n_speakers']} speakers, "
             f"{s['n_sentences']} sentences)", "",
             "Bias = exp(mean ln(formula / real speech time)) − 1 (negative = the formula allows less time than the "
             "speaker took). Error = mean |ln ratio| per sentence. Speakers weigh equally; 95% CIs bootstrap speakers; "
             "p = Wilcoxon over per-speaker error differences vs bytes.", "",
             "| speakers | clips | unit | bias [95% CI] | error | Δ error vs bytes |", "|---|---|---|---|---|---|"]
    for e in s["table"]:
        lo, hi = e["bias_ci"]
        d = "—" if "d_error" not in e else (f"{100 * e['d_error']:+.1f} pt [{100 * e['d_error_ci'][0]:+.1f}, "
                                            f"{100 * e['d_error_ci'][1]:+.1f}], p = {e['p']:.2g}")
        lines.append(f"| {e['group']} ({e['n_speakers']}) | {e['k']} | {e['unit']} | {_pct(e['bias'])} "
                     f"[{_pct(lo)}, {_pct(hi)}] | {100 * e['error']:.1f}% | {d} |")
    sp = s["speakers_k5"]
    lines += ["", "Error floor (each speaker's own average rate over all their other sentences): " +
              ", ".join(f"{g} {100 * v['error']:.1f}%" for g, v in s["floor"].items()) + ".",
              f"Per-speaker bias with five clips ranges from {_pct(sp['min'])} to {_pct(sp['max'])}; "
              f"{100 * sp['share_beyond_10pct']:.0f}% of speakers are beyond ±10%. Against the whole recording "
              f"(its own leading and trailing silence included) the bias is {_pct(sp['bias_vs_whole_recording'])}."]
    for name, c in s.get("realised_vs_formula", {}).items():
        lines.append(f"Formula vs the length the engine generated ({name}, {c['n']} takes): mean difference "
                     f"{100 * c['mean_abs_diff']:.2f}%, max {100 * c['max_abs_diff']:.2f}%.")
    (out / "pace_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/pace_formula")
    ap.add_argument("--sentences", type=int, default=40, help="sentences per speaker, the 2 benchmark targets included")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(a.out)
    realised = {"dev": Path("runs/steps_cfg_dev/takes.csv"), "test": Path("runs/selection_test/takes.csv")}
    if a.summarize_only:
        with open(out / "pace_rows.csv", newline="", encoding="utf-8") as fh:
            rows = [{**r, "k": int(r["k"]), "bytes": int(r["bytes"]), "benchmark_target": int(r["benchmark_target"]),
                     **{f: float(r[f]) for f in ("pred_sec", "real_speech_sec", "real_raw_sec")}}
                    for r in csv.DictReader(fh)]
        summary = summarize(rows, realised)
        (out / "pace_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        write_markdown(out, summary)
    else:
        os.environ.setdefault("MIRAGE_LOG_LEVEL", "INFO")
        if a.threads:
            import torch

            torch.set_num_threads(a.threads)
        run(out, a.sentences, a.seed, realised)
    print((out / "pace_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
