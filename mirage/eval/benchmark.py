"""Controlled, speaker-disjoint benchmark for MSFS (poster configs A-D + ablations).

    python -m mirage.eval.benchmark --speakers 20 --targets 2 --long 8 --out runs/bench

Configurations (same processed references, same seed per target -> paired):
  A_1shot       F5-TTS 1-shot baseline (reference 0), standard sampler
  B_concat      naive concatenation of references 0-2 into one prompt
  C_mean        uniform barycentric velocity over references 0-2 (multi-clip mean conditioning)
  D_msfs3       MSFS, K=3: quality-weighted barycentre + subspace steering (exact, K x cost)
  D_msfs3_cyc   MSFS, K=3, cyclic anchor schedule (1 x cost)
  D_msfs5_cyc   MSFS, K=5, cyclic anchor schedule
Ablations (K=3, full barycentre): quality weights without steering, the poster's
per-frame orthogonal projection, per-frame ellipsoid, and window steering (= D_msfs3).
The quality gate and watermark are OFF while generating (raw method quality);
the watermark is evaluated separately for robustness.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from mirage.audio.frontend import ClipInput
from mirage.audio.io import resample, save_wav
from mirage.audio.mel import log_mel
from mirage.config import F5_TARGET_RMS, SAMPLE_RATE, load_config
from mirage.engine import MirageEngine, SynthesisOptions
from mirage.eval.data import LONG_PASSAGES, SpeakerCase, build_cases, load_libritts_r
from mirage.eval.metrics import Judges, bootstrap_ci, paired_test, sim
from mirage.safety.consent import ConsentRecord
from mirage.speaker.cartridge import Anchor, SpeakerCartridge
from mirage.speaker.embedding import centroid
from mirage.utils.log import get_logger

log = get_logger("mirage.bench")

CONFIGS: dict[str, dict] = {
    "A_1shot": {"k": 1, "kind": "multi", "msfs": {"steer_mode": "none", "anchor_schedule": "full", "weighting": "uniform"}},
    "B_concat": {"k": 3, "kind": "concat", "msfs": {"steer_mode": "none", "anchor_schedule": "full", "weighting": "uniform"}},
    "C_mean": {"k": 3, "kind": "multi", "msfs": {"steer_mode": "none", "anchor_schedule": "full", "weighting": "uniform"}},
    "D_msfs3": {"k": 3, "kind": "multi", "msfs": {"steer_mode": "window", "anchor_schedule": "full", "weighting": "quality"}},
    "D_msfs3_cyc": {"k": 3, "kind": "multi", "msfs": {"steer_mode": "window", "anchor_schedule": "cyclic", "weighting": "quality"}},
    "D_msfs5_cyc": {"k": 5, "kind": "multi", "msfs": {"steer_mode": "window", "anchor_schedule": "cyclic", "weighting": "quality"}},
}
ABLATIONS: dict[str, dict] = {
    "abl_quality_nosteer": {"k": 3, "kind": "multi", "msfs": {"steer_mode": "none", "anchor_schedule": "full", "weighting": "quality"}},
    "abl_frame_orthogonal": {"k": 3, "kind": "multi", "msfs": {"steer_mode": "frame_orthogonal", "anchor_schedule": "full", "weighting": "quality"}},
    "abl_frame_ellipsoid": {"k": 3, "kind": "multi", "msfs": {"steer_mode": "frame_ellipsoid", "anchor_schedule": "full", "weighting": "quality"}},
}
_CYC = {"anchor_schedule": "cyclic", "weighting": "quality"}
# One-factor-at-a-time sweep of steering strength lambda, plausibility radius and subspace rank r (poster: "ablation
# over rank r and schedule lambda(t)"). Run on speakers disjoint from the main benchmark (--exclude-from).
SWEEP: dict[str, dict] = {
    "sw_lambda0": {"k": 3, "kind": "multi", "msfs": {**_CYC, "steer_mode": "none"}},
    "sw_default": {"k": 3, "kind": "multi", "msfs": {**_CYC, "steer_mode": "window"}},
    "sw_lambda1": {"k": 3, "kind": "multi", "msfs": {**_CYC, "steer_mode": "window", "steer_strength": 1.0}},
    "sw_lambda1_rad0.5": {"k": 3, "kind": "multi", "msfs": {**_CYC, "steer_mode": "window", "steer_strength": 1.0,
                                                             "radius_scale": 0.5}},
    "sw_lambda1_rad0.25": {"k": 3, "kind": "multi", "msfs": {**_CYC, "steer_mode": "window", "steer_strength": 1.0,
                                                              "radius_scale": 0.25}},
    "sw_rank8": {"k": 3, "kind": "multi", "rank": "8", "msfs": {**_CYC, "steer_mode": "window"}},
    "sw_rank16": {"k": 3, "kind": "multi", "rank": "16", "msfs": {**_CYC, "steer_mode": "window"}},
}
LONG_CONFIGS = ["A_1shot", "C_mean", "D_msfs3", "D_msfs3_cyc"]
FIELDS = ["speaker", "target", "config", "seed", "duration", "compute_sec", "rtf", "forward_passes", "peak_vram_mb",
          "sim_ecapa_ref", "sim_ecapa_gt", "sim_wavlm_ref", "sim_wavlm_gt", "wer", "squim_mos", "steer_corr_rms",
          "steer_active", "hyp"]


def _concat_cartridge(base: SpeakerCartridge, segs: list, max_sec: float = 20.0) -> SpeakerCartridge:
    """Config B: one long prompt = references joined by 0.25 s of silence (capped at ``max_sec``)."""
    gap = np.zeros(int(0.25 * SAMPLE_RATE), np.float32)
    used, total = [], 0.0
    for s in segs:
        dur = len(s.wave24) / SAMPLE_RATE
        if used and total + dur > max_sec:
            break
        used.append(s)
        total += dur + 0.25
    segs = used
    parts = []
    for i, s in enumerate(segs):
        parts.append(s.wave24)
        if i + 1 < len(segs):
            parts.append(gap)
    wave = np.concatenate(parts)
    wave = wave * (F5_TARGET_RMS / max(float(np.sqrt(np.mean(wave**2))), 1e-6))
    mel = log_mel(wave).cpu()
    mask = mel.mean(-1) > base.subspace.energy_floor
    text = " ".join(s.transcript.rstrip() for s in segs)
    a0 = base.anchors[0]
    anchor = Anchor(mel=mel.to(torch.float16), speech_mask=mask, text=text, weight=1.0,
                    duration_sec=len(wave) / SAMPLE_RATE, snr_db=a0.snr_db, asr_confidence=1.0, consistency=1.0,
                    quality=0.0, f0=a0.f0, source="concat", source_index=0, rms_dbfs=a0.rms_dbfs)
    return SpeakerCartridge(label=base.label + "-concat", anchors=[anchor], subspace=base.subspace,
                            embedding=base.embedding, f0=base.f0, self_similarity=base.self_similarity,
                            consent=base.consent, models=base.models, expires_at=None)


class Benchmark:
    def __init__(self, out: Path, n_speakers: int, n_targets: int, n_long: int, configs: list[str],
                 ablations: bool, watermark: bool, split: str, seed: int, sweep: bool = False,
                 exclude: set[str] | None = None) -> None:
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "audio").mkdir(exist_ok=True)
        self.n_speakers, self.n_targets, self.n_long = n_speakers, n_targets, n_long
        self.exclude = exclude or set()
        if sweep:
            self.configs = dict(SWEEP)
        else:
            self.configs = {k: CONFIGS[k] for k in configs if k}
            if ablations:
                self.configs.update(ABLATIONS)
        self.do_watermark = watermark
        self.split, self.seed = split, seed
        cfg = load_config(overrides={"home": str(self.out / "home"), "safety": {"cartridge_ttl_hours": 0}})
        self.engine = MirageEngine(cfg)
        self.judges = Judges(self.engine.device, encoder=self.engine.encoder)
        self.rows_path = self.out / "results.csv"
        self.done = set()
        if self.rows_path.exists():
            with open(self.rows_path, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.done.add((r["speaker"], r["target"], r["config"]))

    # ------------------------------------------------------------------ io
    def _write(self, row: dict) -> None:
        new = not self.rows_path.exists()
        with open(self.rows_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        t0 = time.time()
        if self.split.startswith("vctk"):  # e.g. "vctk" or "vctk:3,9,14" (parquet shard indices)
            from mirage.eval.data import load_vctk_parquet

            shards = [int(s) for s in self.split.split(":", 1)[1].split(",")] if ":" in self.split else None
            utts = load_vctk_parquet(shards)
        else:
            utts = load_libritts_r(self.split)
        if self.exclude:  # e.g. keep the sweep's speakers disjoint from the main benchmark
            utts = [u for u in utts if u.speaker not in self.exclude]
        cases = build_cases(utts, n_speakers=self.n_speakers, n_targets=self.n_targets, seed=self.seed)
        with open(self.out / "speakers.json", "w", encoding="utf-8") as fh:
            json.dump({c.speaker: c.refs[0].accent for c in cases}, fh, indent=1)
        log.info("benchmark: %d speakers x %d targets, %d configs", len(cases), self.n_targets, len(self.configs))
        nmr = self._nmr(utts, {c.speaker for c in cases})
        long_rows, wm_pool = [], []
        for si, case in enumerate(cases):
            ctx = self._prepare(case)
            for ti, target in enumerate(case.targets):
                gt16 = resample(*target.wave(), 16000)
                gt_e, gt_w = self.judges.ecapa_embed(gt16), self.judges.wavlm_embed(gt16)
                seed = 1000 * si + ti
                for name, spec in self.configs.items():
                    key = (case.speaker, target.uid, name)
                    if key in self.done:
                        continue
                    res = self.engine.synthesize(ctx["carts"][(spec["kind"], spec["k"], spec.get("rank"))], target.text,
                                                 SynthesisOptions(preset=None, msfs=spec["msfs"], gate=False,
                                                                  watermark=False, seed=seed))
                    w16 = resample(res.wave, SAMPLE_RATE, 16000)
                    wer, hyp = self.judges.wer(w16, target.text)
                    e, wv = self.judges.ecapa_embed(w16), self.judges.wavlm_embed(w16)
                    st = res.report["chunks"][0]["steering"]
                    m = res.report["metrics"]
                    row = {"speaker": case.speaker, "target": target.uid, "config": name, "seed": seed,
                           "duration": m["duration_sec"], "compute_sec": m["sample_sec"] + m["vocode_sec"],
                           "rtf": (m["sample_sec"] + m["vocode_sec"]) / max(m["duration_sec"], 1e-3),
                           "forward_passes": m["forward_passes"], "peak_vram_mb": m["peak_vram_mb"],
                           "sim_ecapa_ref": sim(e, ctx["ref_e"]), "sim_ecapa_gt": sim(e, gt_e),
                           "sim_wavlm_ref": sim(wv, ctx["ref_w"]), "sim_wavlm_gt": sim(wv, gt_w),
                           "wer": wer, "squim_mos": self.judges.squim_mos(w16, nmr),
                           "steer_corr_rms": st.get("final_correction_rms", 0.0),
                           "steer_active": st.get("mean_active_windows", 0.0), "hyp": hyp}
                    self._write(row)
                    if ti == 0 and si < 4:
                        save_wav(self.out / "audio" / f"{case.speaker}_{name}.wav", res.wave, SAMPLE_RATE)
                    if self.do_watermark and name in ("D_msfs3_cyc", "A_1shot") and len(wm_pool) < 48:
                        wm_pool.append((res.wave, target))
                    log.info("[%d/%d] %s %s %s: SIM %.3f WER %.3f RTF %.2f", si + 1, len(cases), case.speaker,
                             target.uid, name, row["sim_ecapa_ref"], wer, row["rtf"])
            if si < self.n_long:
                long_rows.extend(self._long_form(case, ctx, LONG_PASSAGES[si % len(LONG_PASSAGES)], seed=77 + si))
        if long_rows:
            with open(self.out / "longform.json", "w", encoding="utf-8") as fh:
                json.dump(long_rows, fh, indent=1)
        if self.do_watermark and wm_pool:
            self._watermark_robustness(wm_pool, cases)
        summary = summarize(self.out)
        summary["wall_clock_min"] = round((time.time() - t0) / 60, 1)
        with open(self.out / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
        try:
            from mirage.eval.plots import make_plots

            make_plots(self.out)
        except Exception as exc:  # plotting must never lose results
            log.warning("plotting failed: %s", exc)
        return summary

    def _nmr(self, utts, used: set[str]) -> np.ndarray:
        """Fixed clean non-matching reference for SQUIM-MOS (a speaker outside the test cases)."""
        for u in sorted(utts, key=lambda u: u.uid):
            if u.speaker not in used and 4.0 <= u.duration <= 8.0:
                return resample(*u.wave(), 16000)
        u = utts[0]
        return resample(*u.wave(), 16000)

    def _prepare(self, case: SpeakerCase) -> dict:
        consent = ConsentRecord.create(True, f"LibriTTS-R speaker {case.speaker}", "authorized")
        clips = [ClipInput(data=u.audio_bytes, name=u.uid, transcript=u.text) for u in case.refs]
        report = self.engine.qualify(clips)
        segs = sorted(report.segments, key=lambda s: s.source_index)
        carts = {("multi", 1, None): self.engine.build_cartridge(report, consent, segments=segs[:1]),
                 ("multi", 3, None): self.engine.build_cartridge(report, consent, segments=segs[:3])}
        if len(segs) >= 5:
            carts[("multi", 5, None)] = self.engine.build_cartridge(report, consent, segments=segs[:5])
        carts[("concat", 3, None)] = _concat_cartridge(carts[("multi", 3, None)], segs[:3])
        for spec in self.configs.values():  # subspace-rank variants (sweep)
            rank = spec.get("rank")
            if rank and ("multi", spec["k"], rank) not in carts:
                saved = self.engine.cfg.subspace.rank
                self.engine.cfg.subspace.rank = rank
                try:
                    carts[("multi", spec["k"], rank)] = self.engine.build_cartridge(report, consent,
                                                                                    segments=segs[: spec["k"]])
                finally:
                    self.engine.cfg.subspace.rank = saved
        raw16 = [resample(*u.wave(), 16000) for u in case.refs]
        ref_e = centroid(np.stack([self.judges.ecapa_embed(w) for w in raw16]))
        ws = [self.judges.wavlm_embed(w) for w in raw16]
        ref_w = centroid(np.stack(ws)) if all(w is not None for w in ws) else None
        for s in segs:
            s.wave16 = None
        return {"carts": carts, "ref_e": ref_e, "ref_w": ref_w}

    def _long_form(self, case: SpeakerCase, ctx: dict, passage: str, seed: int) -> list[dict]:
        rows = []
        for name in LONG_CONFIGS:
            spec = CONFIGS[name]
            res = self.engine.synthesize(ctx["carts"][(spec["kind"], spec["k"], None)], passage,
                                         SynthesisOptions(preset=None, msfs=spec["msfs"], gate=False, watermark=False,
                                                          seed=seed))
            w16 = resample(res.wave, SAMPLE_RATE, 16000)
            times, embs = self.judges.ecapa.embed_windows(w16, 3.0, 1.5)
            sims = (embs @ ctx["ref_e"]).tolist()
            n = len(sims)
            third = max(1, n // 3)
            wer, _ = self.judges.wer(w16, passage)
            rows.append({"speaker": case.speaker, "config": name, "duration": len(w16) / 16000, "times": times.tolist(),
                         "sims": sims, "mean": float(np.mean(sims)), "min": float(np.min(sims)),
                         "first_third": float(np.mean(sims[:third])), "last_third": float(np.mean(sims[-third:])),
                         "slope_per_min": float(np.polyfit(times, sims, 1)[0] * 60) if n >= 3 else 0.0,
                         "wer": wer, "rtf": res.report["metrics"]["rtf"]})
            log.info("long-form %s %s: %.1f s, mean SIM %.3f, slope %.3f/min", case.speaker, name, rows[-1]["duration"],
                     rows[-1]["mean"], rows[-1]["slope_per_min"])
        return rows

    def _watermark_robustness(self, pool: list, cases: list[SpeakerCase]) -> None:
        from sklearn.metrics import roc_auc_score

        from mirage.safety.watermark import payload_from_key

        wm = self.engine.watermarker
        attacks = {"none": lambda x: x, "noise_20db": _noise, "mp3_64k": _mp3, "resample_16k": _resample16,
                   "lowpass_4k": _lowpass, "gain_-6db": lambda x: x * 0.5, "crop_middle_50pct": _crop}
        positives, negatives, residual_snr = [], [], []
        for i, (wave, _t) in enumerate(pool):
            payload = payload_from_key(self.engine.secret, f"bench:{i}")
            marked = wm.embed(wave, SAMPLE_RATE, payload)
            r = marked - wave
            residual_snr.append(10 * np.log10(np.mean(wave**2) / max(np.mean(r**2), 1e-12)))
            positives.append((marked, payload))
            negatives.append(wave)
        for c in cases[: len(pool) // 2]:
            x, sr = c.targets[0].wave()
            negatives.append(resample(x, sr, SAMPLE_RATE))
        out = {"backend": wm.name, "n_pos": len(positives), "n_neg": len(negatives),
               "residual_snr_db": float(np.mean(residual_snr)), "attacks": {}}
        for name, fn in attacks.items():
            pos_scores, neg_scores, bit_acc = [], [], []
            for marked, payload in positives:
                det = wm.detect(fn(marked), SAMPLE_RATE)
                pos_scores.append(det.score)
                bit_acc.append(np.mean(np.array(det.payload) == np.array(payload)))
            for neg in negatives:
                neg_scores.append(wm.detect(fn(neg), SAMPLE_RATE).score)
            y = [1] * len(pos_scores) + [0] * len(neg_scores)
            s = pos_scores + neg_scores
            thr = float(np.quantile(neg_scores, 0.99))
            out["attacks"][name] = {"auc": float(roc_auc_score(y, s)), "tpr_at_1pct_fpr": float(np.mean(np.array(pos_scores) > thr)),
                                    "tpr_default_threshold": float(np.mean(np.array(pos_scores) >= wm.threshold)),
                                    "fpr_default_threshold": float(np.mean(np.array(neg_scores) >= wm.threshold)),
                                    "bit_accuracy": float(np.mean(bit_acc))}
            log.info("watermark %s: AUC %.4f TPR@1%%FPR %.3f bits %.3f", name, out["attacks"][name]["auc"],
                     out["attacks"][name]["tpr_at_1pct_fpr"], out["attacks"][name]["bit_accuracy"])
        with open(self.out / "watermark.json", "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


# ----------------------------------------------------------------- attacks
def _noise(x):
    rng = np.random.default_rng(0)
    p = np.mean(x**2)
    return (x + rng.normal(0, np.sqrt(p / 100.0), x.shape)).astype(np.float32)


def _resample16(x):
    return resample(resample(x, SAMPLE_RATE, 16000), 16000, SAMPLE_RATE)


def _lowpass(x):
    import torchaudio.functional as AF

    return AF.lowpass_biquad(torch.from_numpy(x.astype(np.float32)), SAMPLE_RATE, 4000.0).numpy()


def _crop(x):
    n = len(x)
    return x[n // 4: 3 * n // 4]


def _mp3(x):
    import subprocess

    from mirage.audio.io import encode_wav, ffmpeg_executable, load_audio

    exe = ffmpeg_executable()
    if exe is None:
        return x
    wav = encode_wav(x, SAMPLE_RATE)
    mp3 = subprocess.run([exe, "-loglevel", "error", "-i", "pipe:0", "-f", "mp3", "-b:a", "64k", "pipe:1"],
                         input=wav, capture_output=True).stdout
    y, _ = load_audio(mp3, SAMPLE_RATE)
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


# ----------------------------------------------------------------- summary
METRICS = ["sim_ecapa_ref", "sim_ecapa_gt", "sim_wavlm_ref", "sim_wavlm_gt", "wer", "squim_mos", "rtf", "forward_passes"]


def _rows(out: Path) -> list[dict]:
    with open(out / "results.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in FIELDS:
            if k in ("speaker", "target", "config", "hyp"):
                continue
            try:
                r[k] = float(r[k]) if r[k] not in ("", "None") else None
            except (TypeError, ValueError):
                r[k] = None
    return rows


def summarize(out: Path) -> dict:
    rows = _rows(out)
    configs = list(dict.fromkeys(r["config"] for r in rows))
    table = {}
    for c in configs:
        rc = [r for r in rows if r["config"] == c]
        table[c] = {"n": len(rc)}
        for m in METRICS:
            mean, lo, hi = bootstrap_ci([r[m] for r in rc])
            table[c][m] = {"mean": mean, "lo": lo, "hi": hi}
    paired = {}
    index = {(r["target"], r["config"]): r for r in rows}
    targets = sorted({r["target"] for r in rows})
    comparisons = [("A_1shot", c) for c in configs if c != "A_1shot"] + [("C_mean", "D_msfs3"),
                                                                          ("abl_quality_nosteer", "D_msfs3")]
    comparisons += [("sw_lambda0", c) for c in configs if c.startswith("sw_") and c != "sw_lambda0"]
    for base, cand in comparisons:
        if base not in configs or cand not in configs:
            continue
        paired[f"{cand}_vs_{base}"] = {
            m: paired_test([index.get((t, base), {}).get(m) for t in targets],
                           [index.get((t, cand), {}).get(m) for t in targets])
            for m in ("sim_ecapa_ref", "sim_ecapa_gt", "sim_wavlm_ref", "sim_wavlm_gt", "wer", "squim_mos")
        }
    summary = {"configs": table, "paired": paired, "n_targets": len(targets),
               "n_speakers": len({r["speaker"] for r in rows})}
    spk_file = out / "speakers.json"
    accents = json.loads(spk_file.read_text(encoding="utf-8")) if spk_file.exists() else {}
    if any(accents.values()):  # per-accent breakdown (VCTK)
        groups = sorted({a for a in accents.values() if a})
        summary["by_accent"] = {
            g: {c: {m: bootstrap_ci([r[m] for r in rows if r["config"] == c and accents.get(r["speaker"]) == g])[0]
                    for m in ("sim_ecapa_ref", "sim_wavlm_gt", "wer")} | {
                    "n": sum(1 for r in rows if r["config"] == c and accents.get(r["speaker"]) == g)}
                for c in configs}
            for g in groups}
    lf = out / "longform.json"
    if lf.exists():
        long_rows = json.loads(lf.read_text(encoding="utf-8"))
        summary["longform"] = {}
        for c in dict.fromkeys(r["config"] for r in long_rows):
            rc = [r for r in long_rows if r["config"] == c]
            summary["longform"][c] = {k: bootstrap_ci([r[k] for r in rc])[0] for k in
                                      ("duration", "mean", "min", "first_third", "last_third", "slope_per_min", "wer", "rtf")}
            summary["longform"][c]["n"] = len(rc)
    wmf = out / "watermark.json"
    if wmf.exists():
        summary["watermark"] = json.loads(wmf.read_text(encoding="utf-8"))
    write_markdown(out, summary)
    return summary


def _fmt(v: dict, digits: int = 3) -> str:
    if v is None or v.get("mean") is None or not np.isfinite(v["mean"]):
        return "-"
    return f"{v['mean']:.{digits}f} [{v['lo']:.{digits}f}, {v['hi']:.{digits}f}]"


def write_markdown(out: Path, s: dict) -> None:
    lines = [f"# Benchmark results ({s['n_speakers']} speakers, {s['n_targets']} target utterances)", "",
             "Mean [95% bootstrap CI]. SIM = cosine similarity (higher is better); WER lower is better.", "",
             "| Config | SIM-ECAPA (ref) | SIM-ECAPA (GT) | SIM-WavLM (ref) | WER | SQUIM-MOS | RTF | passes |",
             "|---|---|---|---|---|---|---|---|"]
    for c, t in s["configs"].items():
        lines.append(f"| {c} | {_fmt(t['sim_ecapa_ref'])} | {_fmt(t['sim_ecapa_gt'])} | {_fmt(t['sim_wavlm_ref'])} | "
                     f"{_fmt(t['wer'])} | {_fmt(t['squim_mos'], 2)} | {_fmt(t['rtf'], 2)} | "
                     f"{t['forward_passes']['mean']:.0f} |")
    lines += ["", "## Paired differences (candidate - baseline)", "",
              "| Comparison | Metric | mean diff [95% CI] | win rate | Wilcoxon p |", "|---|---|---|---|---|"]
    for comp, metrics in s["paired"].items():
        for m, r in metrics.items():
            if r.get("n", 0) >= 3:
                lines.append(f"| {comp} | {m} | {r['mean_diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
                             f"{r['win_rate']:.2f} | {r['p_wilcoxon']:.3g} |")
    if "by_accent" in s:
        configs = list(s["configs"])
        lines += ["", "## By accent (mean SIM-ECAPA vs references / WER)", "",
                  "| Accent | n | " + " | ".join(configs) + " |", "|---|---|" + "---|" * len(configs)]
        for g, per in s["by_accent"].items():
            n = max(v["n"] for v in per.values())
            cells = [f"{per[c]['sim_ecapa_ref']:.3f} / {per[c]['wer']:.3f}" if per[c]["n"] else "-" for c in configs]
            lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    if "longform" in s:
        lines += ["", "## Long-paragraph identity stability (ECAPA, 3 s windows)", "",
                  "| Config | duration s | mean SIM | min SIM | first third | last third | slope /min | WER |",
                  "|---|---|---|---|---|---|---|---|"]
        for c, r in s["longform"].items():
            lines.append(f"| {c} | {r['duration']:.1f} | {r['mean']:.3f} | {r['min']:.3f} | {r['first_third']:.3f} | "
                         f"{r['last_third']:.3f} | {r['slope_per_min']:+.4f} | {r['wer']:.3f} |")
    if "watermark" in s:
        w = s["watermark"]
        lines += ["", f"## Watermark robustness ({w['backend']}, {w['n_pos']} marked / {w['n_neg']} clean; "
                      f"residual SNR {w['residual_snr_db']:.1f} dB)", "",
                  "| Attack | AUC | TPR @ 1% FPR | TPR (default thr.) | FPR (default thr.) | bit accuracy |",
                  "|---|---|---|---|---|---|"]
        for a, r in w["attacks"].items():
            lines.append(f"| {a} | {r['auc']:.4f} | {r['tpr_at_1pct_fpr']:.3f} | {r['tpr_default_threshold']:.3f} | "
                         f"{r['fpr_default_threshold']:.3f} | {r['bit_accuracy']:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/bench")
    ap.add_argument("--speakers", type=int, default=20)
    ap.add_argument("--targets", type=int, default=2)
    ap.add_argument("--long", type=int, default=8, help="speakers used for the long-paragraph test")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--no-watermark", action="store_true")
    ap.add_argument("--split", default="test.clean",
                    help="LibriTTS-R split (test.clean | test.other) or 'vctk[:shard,shard,...]' for multi-accent VCTK")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="run the lambda / radius / rank sweep instead of A-D")
    ap.add_argument("--exclude-from", help="results.csv of another run whose speakers must be excluded")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.summarize_only:
        s = summarize(out)
        from mirage.eval.plots import make_plots

        make_plots(out)
        print(json.dumps({k: v for k, v in s.items() if k != "paired"}, indent=1)[:4000])
        return
    os.environ.setdefault("MIRAGE_LOG_LEVEL", "INFO")
    exclude = set()
    if a.exclude_from:
        with open(a.exclude_from, newline="", encoding="utf-8") as fh:
            exclude = {r["speaker"] for r in csv.DictReader(fh)}
    bench = Benchmark(out, a.speakers, a.targets, a.long, a.configs.split(","), not a.no_ablations,
                      not a.no_watermark, a.split, a.seed, sweep=a.sweep, exclude=exclude)
    s = bench.run()
    print((out / "summary.md").read_text(encoding="utf-8"))
    print("wall clock (min):", s.get("wall_clock_min"))


if __name__ == "__main__":
    main()
