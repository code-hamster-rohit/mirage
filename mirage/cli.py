"""Mirage command-line interface.

  python -m mirage doctor                       # environment check
  python -m mirage download                     # fetch all model weights
  python -m mirage serve [--port 7860]          # web app on http://127.0.0.1:7860
  python -m mirage onboard a.wav b.wav --label me --consent --out me.mirage
  python -m mirage say --cartridge me.mirage --text "Hello there." --out hello.wav
  python -m mirage detect hello.wav
  python -m mirage bench --speakers 20          # controlled benchmark (configs A-D)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _engine(args):
    from mirage.config import load_config
    from mirage.engine import MirageEngine

    overrides = {}
    if getattr(args, "device", None):
        overrides["device"] = args.device
    return MirageEngine(load_config(getattr(args, "config", None), overrides))


def cmd_doctor(args) -> int:
    import importlib

    import torch

    from mirage import __version__
    from mirage.audio.io import ffmpeg_executable

    print(f"Mirage {__version__} | Python {sys.version.split()[0]} | torch {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}" + (f" ({torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)" if torch.cuda.is_available() else ""))
    for mod in ("f5_tts", "vocos", "faster_whisper", "speechbrain", "audioseal", "silero_vad", "fastapi", "num2words",
                "cryptography", "triton"):
        try:
            m = importlib.import_module(mod)
            print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
        except Exception as exc:
            optional = mod in ("cryptography", "triton")
            print(f"  [{'--' if optional else '!!'}] {mod}: {'optional, ' if optional else ''}{exc.__class__.__name__}")
    print(f"  ffmpeg (fallback decoder): {ffmpeg_executable() or 'not found'}")
    return 0


def cmd_download(args) -> int:
    eng = _engine(args)
    print(json.dumps(eng.warmup(), indent=1))
    return 0


def cmd_serve(args) -> int:
    from mirage.config import load_config
    from mirage.server.app import serve

    overrides = {"device": args.device} if args.device else {}
    if args.persist:
        overrides["safety"] = {"persist_cartridges": True}
    serve(args.host, args.port, load_config(args.config, overrides), api_token=args.token)
    return 0


def cmd_onboard(args) -> int:
    from mirage.audio.frontend import ClipInput
    from mirage.safety.consent import CONSENT_STATEMENT, ConsentRecord

    if not args.consent:
        print("Consent statement:\n  " + CONSENT_STATEMENT + "\nRe-run with --consent to confirm it.", file=sys.stderr)
        return 2
    eng = _engine(args)
    texts = args.transcript or []
    clips = [ClipInput(data=Path(p).read_bytes(), name=Path(p).name, transcript=texts[i] if i < len(texts) else None)
             for i, p in enumerate(args.clips)]
    consent = ConsentRecord.create(True, args.label, args.relationship)
    spoken = Path(args.consent_audio).read_bytes() if args.consent_audio else None
    cart, report = eng.onboard(clips, consent, args.label, progress=lambda s, f: print(f"  [{f:4.0%}] {s}"),
                               consent_audio=spoken)
    print(f"Consent: {cart.consent.verification}" + (f" ({'; '.join(cart.consent.spoken.get('reasons', []))})"
                                                     if cart.consent.spoken and not cart.consent.spoken.get("verified") else ""))
    Path(args.out).write_bytes(cart.to_bytes(eng.secret))
    print(json.dumps(cart.summary(), indent=1, default=str))
    print(f"\nSaved signed cartridge to {args.out} ({Path(args.out).stat().st_size / 1024:.0f} KB). Raw audio was not stored.")
    return 0


def cmd_say(args) -> int:
    from mirage.engine import SynthesisOptions
    from mirage.speaker.cartridge import SpeakerCartridge

    eng = _engine(args)
    cart = SpeakerCartridge.from_bytes(Path(args.cartridge).read_bytes(), eng.secret)
    text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
    if not text:
        print("Provide --text or --text-file", file=sys.stderr)
        return 2
    msfs = {}
    for key in ("steer_mode", "anchor_schedule"):
        if getattr(args, key):
            msfs[key] = getattr(args, key)
    for key in ("steer_strength", "nfe_steps", "cfg_strength", "speed"):
        if getattr(args, key) is not None:
            msfs[key] = getattr(args, key)
    opts = SynthesisOptions(preset=args.preset, msfs=msfs, gate=not args.no_gate, seed=args.seed, candidates=args.takes)
    res = eng.synthesize(cart, text, opts, progress=lambda s, f: print(f"\r  [{f:4.0%}] {s:<40}", end="", flush=True))
    print()
    Path(args.out).write_bytes(res.wav_bytes)
    Path(args.out).with_suffix(".json").write_text(json.dumps(res.manifest, indent=1), encoding="utf-8")
    m = res.report["metrics"]
    print(f"Wrote {args.out}: {m['duration_sec']} s audio, RTF {m['rtf']}, watermark "
          f"{'verified' if (res.report['watermark'] or {}).get('verified') else 'n/a'}; manifest -> "
          f"{Path(args.out).with_suffix('.json')}")
    return 0


def cmd_detect(args) -> int:
    eng = _engine(args)
    res = eng.detect(Path(args.file).read_bytes())
    res["watermark"].pop("curve", None)
    print(json.dumps(res, indent=1))
    return 0 if res["watermark"]["detected"] else 1


def cmd_bench(args, rest: list[str]) -> int:
    from mirage.eval.benchmark import main as bench_main

    bench_main(rest)
    return 0


def main(argv: list[str] | None = None) -> None:
    from mirage.utils.log import quiet_third_party

    quiet_third_party()
    ap = argparse.ArgumentParser(prog="mirage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config file (see configs/mirage.yaml)")
    ap.add_argument("--device", help="cuda:0 | cpu | auto")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check the environment")
    sub.add_parser("download", help="download and load all models")
    s = sub.add_parser("serve", help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--persist", action="store_true", help="persist cartridges (signed + encrypted) under MIRAGE_HOME")
    s.add_argument("--token", help="require this API token (or set MIRAGE_API_TOKEN); recommended for non-localhost")
    o = sub.add_parser("onboard", help="create a voice cartridge from consented clips")
    o.add_argument("clips", nargs="+")
    o.add_argument("--label", required=True)
    o.add_argument("--consent", action="store_true", help="confirm the consent statement")
    o.add_argument("--relationship", default="self", choices=["self", "authorized"])
    o.add_argument("--transcript", action="append", help="exact transcript for each clip, in order (optional)")
    o.add_argument("--consent-audio", dest="consent_audio",
                   help="recording of the speaker reading: " + "I, <label>, confirm that this is my own voice and I "
                        "consent to Mirage creating a synthetic copy of it.")
    o.add_argument("--out", required=True)
    y = sub.add_parser("say", help="synthesise speech with a cartridge")
    y.add_argument("--cartridge", required=True)
    y.add_argument("--text")
    y.add_argument("--text-file")
    y.add_argument("--out", default="mirage.wav")
    y.add_argument("--preset", default="quality", choices=["fast", "balanced", "quality"])
    y.add_argument("--takes", type=int, help="best-of-N takes per chunk (default 1; N takes cost N times the time and "
                                             "gave no confirmed gain, see docs/EVALUATION.md; needs the gate)")
    y.add_argument("--seed", type=int)
    y.add_argument("--no-gate", action="store_true")
    y.add_argument("--steer-mode", dest="steer_mode", choices=["none", "window", "frame_ellipsoid", "frame_orthogonal"])
    y.add_argument("--anchor-schedule", dest="anchor_schedule", choices=["full", "cyclic", "stochastic"])
    y.add_argument("--steer-strength", dest="steer_strength", type=float)
    y.add_argument("--nfe-steps", dest="nfe_steps", type=int)
    y.add_argument("--cfg-strength", dest="cfg_strength", type=float)
    y.add_argument("--speed", type=float)
    d = sub.add_parser("detect", help="check a file for a Mirage watermark")
    d.add_argument("file")
    sub.add_parser("bench", help="run the benchmark (extra args are passed through)", add_help=False)
    args, rest = ap.parse_known_args(argv)
    handlers = {"doctor": cmd_doctor, "download": cmd_download, "serve": cmd_serve, "onboard": cmd_onboard,
                "say": cmd_say, "detect": cmd_detect}
    if args.cmd == "bench":
        sys.exit(cmd_bench(args, rest))
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    sys.exit(handlers[args.cmd](args))


if __name__ == "__main__":
    main()
