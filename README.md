# Mirage — consent-first few-shot voice cloning

**Mirage** turns 1–5 short, consented recordings of a speaker into natural English speech in that voice,
with no per-user training. It implements and extends **Multi-Clip Subspace Flow Steering (MSFS)**, a training-free
inference layer over the pretrained F5-TTS conditional-flow-matching model, and packages it as a web app, a REST API,
a CLI and a reproducible benchmark.

> Research prototype for *“Voice Clone Application: Plug-and-Play Few-Shot Synthesis via Multi-Clip Subspace
> Flow Steering”* (Rohit Kumar, Dept. of Applied Mathematics and Scientific Computing, IIT Roorkee).

<!-- RESULTS-START -->
![Mirage web app](docs/screenshots/speak.png)

### Results at a glance

These come from 20 unseen LibriTTS-R speakers and 40 paired targets, run on an RTX 3050 Ti Laptop GPU (4 GB).
The table shows means with 95% CIs. Full protocol, significance tests, accent and sweep results are in
[docs/EVALUATION.md](docs/EVALUATION.md).

| | ECAPA SIM ↑ | WavLM SIM vs held-out ↑ | WER ↓ | SQUIM-MOS ↑ | RTF ↓ |
|---|---|---|---|---|---|
| F5-TTS 1-shot (baseline) | 0.702 [0.674, 0.728] | 0.938 | 1.6 % | 4.41 | 0.77 |
| **Mirage MSFS, 3 clips (full barycentre)** | **0.774** [0.750, 0.794] | **0.953** | 2.9 % | 4.36 | 2.35 |
| **Mirage MSFS, 5 clips (cyclic, 1× cost)** | **0.781** [0.754, 0.805] | **0.951** | 1.3 % | 4.26 | 1.02 |

* Multi-clip MSFS raises speaker similarity by **+0.072 to +0.079** over 1-shot F5-TTS (p < 10⁻⁸, 90–93 % win rate).
  The gain holds for both verifiers and against held-out recordings, with WER unchanged.
* The gain comes from the barycentric (product-of-experts) velocity. Subspace steering is neutral on clean speech
  at any strength or rank, and pulling harder toward the speaker centroid *hurts*. The proposal's original per-frame
  projection **halves** the gain, which is why Mirage replaces it with a minimal correction kept only as a guardrail.
* With VCTK's very short accented clips (2–3 s of speech), the gain shrinks to +0.026 (p = 0.03). Use clips with at
  least 5 s of speech.
* Keeping the best of three takes looked useful on development speakers but did **not** replicate on the held-out
  test speakers (WavLM vs held-out −0.000 [−0.004, +0.003]), so it is opt-in rather than the default.
* F5-TTS's sampler defaults are also best for Mirage. Neither 64 ODE steps nor guidance of 1.5, 2.5 or 3 brought
  the clone closer to held-out recordings, so Quality keeps 32 steps and CFG 2.
* The clone takes about 8% less time than the speaker's own reading of the same sentence. The length formula
  (characters × the clips' rate) beats letters, syllables and words but allows 3% too little time, and the model
  opens with a short pause. Allowing 0.5 s more brought the pace within 2% but lowered WavLM similarity (−0.009,
  p = 0.04), so it is opt-in (`opening_pause_sec`).
* The AudioSeal watermark is detected with ROC-AUC 1.000 under noise, MP3, resampling, low-pass and gain changes.
<!-- RESULTS-END -->

## What it does

```
 consented clips ─► front-end ─► speaker subspace ─► text front-end ─► MSFS + F5-TTS ─► Vocos ─► safety gate ─► WAV
   (1–5, any        VAD, SNR-     μ_id, U_r (SVD/    numbers, dates,   barycentric      24 kHz   WER · SIM · F0,
   format, or       gated denoise, PPCA), pitch       acronyms → words, velocity +               AudioSeal watermark,
   recorded in      split, Whisper range, signed      sentence chunks   endpoint                  disclosure metadata
   the browser)     transcripts    cartridge                            correction
```

* **Few-shot, zero retraining.** Every clip is an *anchor*. At each ODE step Mirage blends the frozen F5-TTS velocity
  of every anchor. For the rectified-flow path this equals sampling the *product of experts* of the clip-conditioned
  distributions: what all clips agree on (identity) is kept, and per-clip accidents average out.
* **Speaker subspace guardrail.** The clips define μ<sub>id</sub> (long-term average spectrum) and a rank-r basis U<sub>r</sub>
  (rank chosen by the Gavish–Donoho optimal threshold). During generation each ~1 s window of the endpoint estimate
  x̂₁ is checked. When a window drifts outside the speaker's natural range, it gets the *smallest* correction that brings
  it back. Plausible audio is never touched. In the benchmarks this guardrail is neutral; the identity gain comes from
  the barycentre.
* **Optional best of several takes.** With *Takes per chunk* above 1, the verifier scores every take on words,
  pitch and voice match and keeps the closest. The gain seen on development speakers did not replicate on held-out
  speakers, so the default is one take. A take that fails verification is still re-sampled.
* **Cheap on small GPUs.** The `cyclic` anchor schedule uses every clip at single-reference cost: about 1 GB of VRAM and
  real-time-or-faster on a 4 GB laptop RTX 3050 Ti.
* **Safety by default.** Explicit, hashed consent, plus optional **spoken-consent verification**: the speaker
  reads a sentence naming themselves, and Mirage checks both the words and the voice. Clips whose voice doesn't
  match the others are rejected. Every chunk is verified (Whisper WER, ECAPA similarity, pitch range) with
  automatic retries, and the AudioSeal watermark is checked before release. Outputs carry RIFF/HTTP AI-disclosure.
  Voice cartridges are signed, encrypted and expiring, and raw uploads are never stored.

The full method, including every deviation from the original proposal and why, is in [docs/METHOD.md](docs/METHOD.md).

## Quick start

Requirements: Python 3.10–3.12, an NVIDIA GPU with ≥4 GB of VRAM (CPU works, slowly), and about 6 GB of disk for models.

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1      # venv + CUDA PyTorch + models
.\scripts\serve.ps1                                              # http://127.0.0.1:7860
```

**Linux / macOS**

```bash
bash scripts/setup.sh            # or: bash scripts/setup.sh cpu
bash scripts/serve.sh            # http://127.0.0.1:7860
```

**Manual install**

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt && pip install -e . --no-deps
python -m mirage doctor && python -m mirage download
```

### Web app

1. **Create voice.** Read and accept the consent statement, then add clips (drag files, or record in the browser
   while reading the suggested passages; 3–5 clips of 6–10 s each clone best). Click *Build voice cartridge*. You
   get per-clip SNR, weights, transcripts (editable), pitch range and subspace rank.
2. **Speak.** Type text, pick *Fast / Balanced / Quality* (the default), and generate. The result shows speaker
   similarity, WER, which take was kept, real-time factor, the watermark check and an identity-over-time chart for
   long passages.
3. **Verify audio.** Drop any file to check it for a Mirage watermark and disclosure tag.
4. **My voices.** Export, import (same installation only), or permanently delete cartridges.

### Command line

```bash
python -m mirage onboard me1.wav me2.wav me3.wav --label "Me" --consent --out me.mirage
python -m mirage say --cartridge me.mirage --text "Hello from Mirage." --preset quality --out hello.wav
python -m mirage detect hello.wav
python -m mirage serve --port 7860 [--persist]                 # localhost only
python -m mirage serve --host 0.0.0.0 --token <secret>          # LAN: require an access token (use TLS too)
```

### Python

```python
from pathlib import Path
from mirage import MirageEngine
from mirage.audio.frontend import ClipInput
from mirage.engine import SynthesisOptions
from mirage.safety.consent import ConsentRecord

engine = MirageEngine()
cart, _ = engine.onboard([ClipInput(Path(p).read_bytes(), name=p) for p in ("a.wav", "b.wav")],
                         ConsentRecord.create(True, "Me", "self"))
Path("out.wav").write_bytes(engine.synthesize(cart, "It works!", SynthesisOptions(preset="quality")).wav_bytes)
```

REST endpoints are documented in [docs/API.md](docs/API.md) (and live at `/docs`).

## Presets

| Preset | ODE steps | Anchor schedule | Gate retries | RTF: generation / with gate |
|---|---|---|---|---|
| Fast | 16 (EPSS) | cyclic | 0 | 0.29 / 0.51 |
| Balanced | 32 | cyclic | 1 | 0.61 / 0.83 |
| Quality (default) | 32 | full barycentre | 2 | 1.77 / 2.00 |

These were measured on an RTX 3050 Ti Laptop GPU (4 GB) for 12.4 s of speech from a 3-clip voice. RTF < 1 is
faster than real time. Peak VRAM during synthesis is about 1.04 GB; the whole app, including the GPU transcriber,
uses 2.4 GB. Every preset keeps one take per chunk. *Takes per chunk* multiplies the time: Quality with three takes
runs at RTF 6.0.

## Reproducing the evaluation

```bash
python -m mirage bench --speakers 20 --targets 2 --long 8 --out runs/bench   # ≈2 h on a 4 GB laptop GPU
python -m mirage bench --split vctk:5,16,21,26 --speakers 16 --long 0 --no-ablations --no-watermark \
       --configs A_1shot,C_mean,D_msfs3,D_msfs3_cyc --out runs/bench_vctk       # multi-accent (VCTK)
python -m mirage bench --sweep --speakers 19 --targets 1 --long 0 --no-watermark \
       --exclude-from runs/bench/results.csv --out runs/bench_sweep             # lambda / radius / rank sweep
python -m mirage.eval.benchmark --out runs/bench --summarize-only             # tables + figures
python -m mirage.eval.selection_study --exclude-from runs/bench/results.csv --speakers 16 \
       --out runs/selection_dev                                               # best-of-N takes (dev speakers)
python -m mirage.eval.selection_study --speakers 20 --bases full3,full5 \
       --out runs/selection_test                                              # best-of-N (main speakers)
python -m mirage.eval.selection_study --exclude-from runs/bench/results.csv --speakers 16 --takes 1 \
       --bases full3,full3_nfe64,full3_cfg1.5,full3_cfg2.5,full3_cfg3 \
       --out runs/steps_cfg_dev                                               # ODE steps / guidance (dev)
python -m mirage.eval.pace_study --out runs/pace_formula                      # length formula vs real speech
python -m mirage.eval.selection_study --exclude-from runs/bench/results.csv --speakers 16 --takes 1 \
       --bases full3,full3_pause0.25,full3_pause0.5 --out runs/pause_dev      # opening-pause time (dev)
python -m mirage.eval.asr_study --out runs/asr_study                          # reference-transcript accuracy
python scripts/preset_timings.py --out runs/preset_timings.json              # preset speed and memory
python -m pytest                                                              # unit tests, CPU-only
python scripts/e2e_ui.py --clips a.wav b.wav c.wav                            # browser end-to-end test
```

The benchmark downloads the LibriTTS-R *test-clean* split, whose speakers are unseen by F5-TTS. It runs configs
A–D plus ablations with identical seeds (paired), scores them with judges that are independent of the generation
loop (Whisper-large-v3-turbo, ECAPA-TDNN, WavLM-SV, SQUIM-MOS), and reports bootstrap CIs and Wilcoxon tests.
See [docs/EVALUATION.md](docs/EVALUATION.md).

## Project layout

```
mirage/
  audio/       io (soundfile + bundled FFmpeg), VAD, SNR, denoise, YIN pitch, F5-compatible mel, front-end
  text/        English normalisation, sentence/clause chunking
  asr/         faster-whisper wrapper, WER
  speaker/     ECAPA embeddings, subspace (SVD/PPCA, steering operator), anchor weighting, cartridges
  synthesis/   F5-TTS backbone adapter, MSFS sampler, Vocos vocoder
  safety/      consent, verification gate, watermarking (AudioSeal + keyed fallback), provenance
  server/      FastAPI app, job queue, stores, static single-page UI (HTML/CSS/JS, no CDN)
  eval/        LibriTTS-R/VCTK loaders, judges, benchmark (A–D + ablations), best-of-N, pace and ASR studies, plots
  engine.py    end-to-end orchestration · cli.py command line · config.py presets/YAML
docs/          METHOD.md · EVALUATION.md · ASSESSMENT.md · API.md
tests/         76 CPU-only unit tests (math, DSP, text, cartridges, watermark, take selection, pace, API)
scripts/       setup/serve scripts, browser end-to-end test
```

## Responsible use

Mirage is for voices you own or have **explicit, informed permission** to use: accessibility, voice banking,
assistive speech restoration, personal narration. It must not be used to deceive, defraud, impersonate or harass.
Safeguards are on by default: consent capture, a mandatory watermark (not disableable through the API),
AI-disclosure metadata, rejection of mismatched speakers, and expiring cartridges. Spoken-consent verification
can be made mandatory with `safety.require_spoken_consent: true`. It stays optional by default so that people who
have already lost their voice, the assistive-restoration use case, can still bank it from old recordings. These
measures raise the bar but cannot stop a determined bad actor running the code offline; see
[docs/ASSESSMENT.md](docs/ASSESSMENT.md).

## Troubleshooting

* **Windows symlink warnings / SpeechBrain errors:** Mirage copies model files instead of symlinking, so no
  Developer Mode is needed.
* **`TritonMissing` from AudioSeal:** handled automatically (`torch.compile` is disabled when Triton is absent).
* **Uploads in unusual formats:** the browser converts clips to WAV; the server falls back to the FFmpeg binary
  bundled with `imageio-ffmpeg`.
* **Out of memory on 4 GB GPUs:** use the *Balanced* or *Fast* preset (one anchor per ODE step).
* **Quality feels slow:** it runs every clip at every ODE step, about 2.4× the time of *Balanced* for a 3-clip voice.
  For quick previews use *Balanced*, then switch back to Quality for the final render. Raising *Takes per chunk*
  multiplies the time.

## Licences and credits

Code: MIT ([LICENSE](LICENSE)). Model weights are downloaded at run time under their own licences. **F5-TTS v1 weights are
CC-BY-NC-4.0, so any deployment using them is non-commercial.** Built on F5-TTS (Chen et al., 2024), flow matching
(Lipman et al., 2022), Vocos (Siuzdak, 2023), ECAPA-TDNN (Desplanques et al., 2020; SpeechBrain), Whisper /
faster-whisper, AudioSeal (San Roman et al., 2024), Silero VAD and LibriTTS-R (Koizumi et al., 2023).
