"""Measure every preset's speed and GPU memory on a real voice (default: the bundled sample clips).

    python scripts/preset_timings.py --out runs/preset_timings.json

Builds a voice from the clips *without* transcripts (so the reference-clip ASR runs, as in the web app),
then synthesises the same ~12 s passage with each preset, gate off and on, watermark on.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXT = ("Hello! This is a short demonstration of Mirage. The voice you are hearing was cloned from three short, "
        "consented recordings, and every sentence it produces carries an inaudible watermark.")


def gpu_used_mb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except Exception:
        return None


def main() -> int:
    from mirage import MirageEngine
    from mirage.asr.whisper import word_error_rate
    from mirage.audio.frontend import ClipInput
    from mirage.config import PRESETS
    from mirage.engine import SynthesisOptions
    from mirage.safety.consent import ConsentRecord

    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=sorted(str(p) for p in (ROOT / "samples").glob("*.wav")))
    ap.add_argument("--truth", nargs="*", help="known transcripts of the clips, in order (to score the ASR)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--takes", type=int, default=3, help="also time Quality with this many takes per chunk (1 = skip)")
    ap.add_argument("--out", default="runs/preset_timings.json")
    a = ap.parse_args()

    eng = MirageEngine()
    t0 = time.perf_counter()
    status = eng.warmup()
    info = {"warmup_sec": round(time.perf_counter() - t0, 1), "gpu": status.get("gpu"), "gpu_mb_after_warmup": gpu_used_mb(),
            "asr": eng.model_ids()["asr"], "asr_device": eng.transcriber.device}
    clips = [ClipInput(Path(p).read_bytes(), name=Path(p).name) for p in a.clips]
    t0 = time.perf_counter()
    cart, _ = eng.onboard(clips, ConsentRecord.create(True, "sample voice", "authorized"))
    info["onboard_sec"] = round(time.perf_counter() - t0, 1)
    info["n_anchors"] = len(cart.anchors)
    info["transcripts"] = [an.text for an in cart.anchors]
    if a.truth:  # score clips that became exactly one anchor (a long clip may be split into several)
        by_clip: dict[int, list] = {}
        for an in cart.anchors:
            by_clip.setdefault(an.source_index, []).append(an)
        info["transcript_wer"] = {Path(a.clips[i]).name: round(word_error_rate(t, by_clip[i][0].text), 3)
                                  for i, t in enumerate(a.truth) if len(by_clip.get(i, [])) == 1}
    print(json.dumps(info, indent=1))

    def run(preset: str, gate: bool, candidates: int | None = None) -> dict:
        t0 = time.perf_counter()
        res = eng.synthesize(cart, TEXT, SynthesisOptions(preset=preset, gate=gate, seed=a.seed, watermark=True,
                                                          candidates=candidates))
        wall = time.perf_counter() - t0
        m, chunks = res.report["metrics"], res.report["chunks"]
        sims = [c["gate"]["sim"] for c in chunks if c["gate"] and c["gate"]["sim"] is not None]
        row = {"preset": preset, "gate": gate, "best_of": res.report["params"]["best_of"],
               "audio_sec": m["duration_sec"], "wall_sec": round(wall, 2), "rtf_wall": round(wall / m["duration_sec"], 3),
               "rtf_generation": round((m["sample_sec"] + m["vocode_sec"]) / m["duration_sec"], 3),
               "passes": m["forward_passes"], "peak_vram_mb": m["peak_vram_mb"], "gpu_mb_nvidia_smi": gpu_used_mb(),
               "takes": sum(c["attempts"] for c in chunks), "chunks": len(chunks),
               "gate_sim": round(sum(sims) / len(sims), 4) if sims else None,
               "watermark_verified": (res.report["watermark"] or {}).get("verified")}
        print(json.dumps(row))
        return row

    rows = [run(preset, gate) for preset in PRESETS for gate in (False, True)]
    if a.takes > 1:  # opt-in best-of-N on the Quality preset (the web app's "Takes per chunk" slider)
        rows.append(run("quality", True, a.takes))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**info, "text": TEXT, "presets": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
