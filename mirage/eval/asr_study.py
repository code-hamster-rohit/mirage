"""How accurate are the reference-clip transcripts? (they become the F5-TTS prompt text)

F5-TTS aligns the prompt text with the prompt audio implicitly, so every misheard word in a reference transcript is a
conditioning error. This compares the old onboarding model (faster-whisper small.en) with the new one
(large-v3-turbo) on VCTK, whose speakers cover eight English accents, against the corpus transcripts.

Two scores are reported. The raw WER uses the benchmark's normaliser. The *content* WER also treats British and
American spellings ("colour"/"color") and common contractions ("I'm"/"I am") as equal, since they sound the same and
are not errors for prompt conditioning. Neither can separate ASR mistakes from speakers departing from the script
("we will go *to* meet her"); clips where both models agree against the script are mostly the latter.

    python -m mirage.eval.asr_study --shards 5,16,21,26 --per-speaker 12 --out runs/asr_study
    python -m mirage.eval.asr_study --out runs/asr_study --summarize-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mirage.asr.whisper import Transcriber, normalize_for_wer, word_error_rate

MODELS = {"small.en": ("small.en", "cpu", "int8"), "large-v3-turbo": ("large-v3-turbo", "auto", "auto")}

_SPELLING = {"colour": "color", "colours": "colors", "coloured": "colored", "favourite": "favorite",
             "honour": "honor", "labour": "labor", "neighbour": "neighbor", "neighbours": "neighbors",
             "centre": "center", "theatre": "theater", "metre": "meter", "metres": "meters", "grey": "gray",
             "realise": "realize", "realised": "realized", "organise": "organize", "organised": "organized",
             "travelled": "traveled", "travelling": "traveling", "programme": "program", "behaviour": "behavior",
             "humour": "humor", "flavour": "flavor", "harbour": "harbor", "jewellery": "jewelry", "cheque": "check"}
_CONTRACTIONS = {"i'm": "i am", "he's": "he is", "she's": "she is", "it's": "it is", "that's": "that is",
                 "there's": "there is", "what's": "what is", "let's": "let us", "we'll": "we will",
                 "you'll": "you will", "they'll": "they will", "i'll": "i will", "he'll": "he will",
                 "she'll": "she will", "we're": "we are", "you're": "you are", "they're": "they are",
                 "i've": "i have", "we've": "we have", "you've": "you have", "they've": "they have",
                 "i'd": "i would", "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot",
                 "won't": "will not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
                 "weren't": "were not", "couldn't": "could not", "wouldn't": "would not", "shouldn't": "should not"}


def content_form(text: str) -> str:
    """Benchmark normalisation + spelling variants and contractions mapped to one form."""
    words = normalize_for_wer(text).split()
    out = []
    for w in words:
        w = _CONTRACTIONS.get(w, w)
        out.extend(_SPELLING.get(x, x) for x in w.split())
    return " ".join(out)


def _content_wer(ref: str, hyp: str) -> float:
    return word_error_rate(content_form(ref), content_form(hyp))


def _corpus(pairs: list[tuple[str, str]], wer_fn=word_error_rate) -> float:
    """Word errors summed over clips / reference words (not a mean of per-clip rates)."""
    errors = words = 0
    for ref, hyp in pairs:
        n = len(normalize_for_wer(ref).split())
        errors += wer_fn(ref, hyp) * n
        words += n
    return errors / max(words, 1)


def transcribe(shards: list[int], per_speaker: int) -> tuple[list[dict], dict]:
    from mirage.audio.io import resample
    from mirage.eval.data import load_vctk_parquet

    utts = load_vctk_parquet(shards)
    by_spk: dict[str, list] = defaultdict(list)
    for u in sorted(utts, key=lambda u: u.uid):
        by_spk[u.speaker].append(u)
    clips = [u for spk in sorted(by_spk) for u in by_spk[spk][:per_speaker]]
    waves = [resample(*u.wave(), 16000) for u in clips]
    rows = [{"speaker": u.speaker, "accent": u.accent, "uid": u.uid, "ref": u.text} for u in clips]
    timing = {}
    for name, (model, device, compute) in MODELS.items():
        tr = Transcriber(model, device, compute)
        tr.transcribe(waves[0])  # load + warm up
        t0 = time.perf_counter()
        for row, w in zip(rows, waves):
            row[name] = tr.transcribe(w).text
        timing[name] = {"device": tr.device, "sec_per_clip": (time.perf_counter() - t0) / len(waves)}
        del tr
    return rows, timing


def summarize(rows: list[dict], timing: dict, out: Path) -> dict:
    accents = sorted({r["accent"] for r in rows})
    m1, m2 = list(MODELS)
    summary = {"n_clips": len(rows), "n_speakers": len({r["speaker"] for r in rows}), "timing": timing, "wer": {},
               "content_wer": {}}
    for name in MODELS:
        summary["wer"][name] = {"all": _corpus([(r["ref"], r[name]) for r in rows])}
        summary["content_wer"][name] = {"all": _corpus([(r["ref"], r[name]) for r in rows], _content_wer)}
        for a in accents:
            sub = [(r["ref"], r[name]) for r in rows if r["accent"] == a]
            summary["wer"][name][a] = _corpus(sub)
            summary["content_wer"][name][a] = _corpus(sub, _content_wer)
        summary["wer"][name]["clips_with_errors"] = float(np.mean([word_error_rate(r["ref"], r[name]) > 0 for r in rows]))
        summary["content_wer"][name]["clips_with_errors"] = float(np.mean([_content_wer(r["ref"], r[name]) > 0
                                                                           for r in rows]))
    e1 = [_content_wer(r["ref"], r[m1]) > 0 for r in rows]
    e2 = [_content_wer(r["ref"], r[m2]) > 0 for r in rows]
    agree = [content_form(r[m1]) == content_form(r[m2]) for r in rows]
    summary["content_disagreement"] = {
        f"only {m1} wrong": int(sum(a and not b for a, b in zip(e1, e2))),
        f"only {m2} wrong": int(sum(b and not a for a, b in zip(e1, e2))),
        "both differ from the script, identically": int(sum(a and b and g for a, b, g in zip(e1, e2, agree))),
        "both differ from the script, differently": int(sum(a and b and not g for a, b, g in zip(e1, e2, agree))),
    }
    (out / "asr_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    lines = [f"# Reference-transcript accuracy on VCTK ({summary['n_clips']} clips, {summary['n_speakers']} speakers)", "",
             "Content WER treats spelling variants (colour/color) and contractions (I'm/I am) as equal.", "",
             "| Accent | n | " + " | ".join(f"WER {m}" for m in MODELS) + " | "
             + " | ".join(f"content WER {m}" for m in MODELS) + " |", "|---|---|" + "---|" * (2 * len(MODELS))]
    for a in ["all"] + accents:
        n = len(rows) if a == "all" else sum(r["accent"] == a for r in rows)
        lines.append(f"| {a} | {n} | " + " | ".join(f"{100 * summary['wer'][m][a]:.1f} %" for m in MODELS) + " | "
                     + " | ".join(f"{100 * summary['content_wer'][m][a]:.1f} %" for m in MODELS) + " |")
    lines += ["", "| Model | clips with ≥1 error (raw) | clips with ≥1 content error | device | s / clip |",
              "|---|---|---|---|---|"]
    for m in MODELS:
        lines.append(f"| {m} | {100 * summary['wer'][m]['clips_with_errors']:.0f} % | "
                     f"{100 * summary['content_wer'][m]['clips_with_errors']:.0f} % | {timing[m]['device']} | "
                     f"{timing[m]['sec_per_clip']:.2f} |")
    lines += ["", "Clips with a content error: " + ", ".join(f"{k}: {v}" for k, v in summary["content_disagreement"].items())]
    (out / "asr_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default="5,16,21,26")
    ap.add_argument("--per-speaker", type=int, default=12)
    ap.add_argument("--out", default="runs/asr_study")
    ap.add_argument("--summarize-only", action="store_true", help="re-score the saved transcripts")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # the table contains ≥, which a redirected Windows console cannot encode
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.summarize_only:
        rows = json.loads((out / "asr_rows.json").read_text(encoding="utf-8"))
        timing = json.loads((out / "asr_summary.json").read_text(encoding="utf-8"))["timing"]
    else:
        rows, timing = transcribe([int(s) for s in a.shards.split(",")], a.per_speaker)
        (out / "asr_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    summarize(rows, timing, out)
    print((out / "asr_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
