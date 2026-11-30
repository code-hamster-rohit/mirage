# Evaluation

All numbers below were produced on one **NVIDIA RTX 3050 Ti Laptop GPU (4 GB)** by these runs of the harness
(commands in the README):

1. the main LibriTTS-R benchmark: 20 speakers, configs A–D plus ablations, long-form and watermark tests;
2. a VCTK multi-accent benchmark: 16 speakers, 8 accents;
3. a steering sweep on 16 further LibriTTS-R speakers, disjoint from run 1;
4. a best-of-N take-selection study: chosen on the run-3 speakers, then *not* confirmed on the run-1 speakers;
5. a sampler-settings check (ODE steps, guidance strength) on the run-3 speakers;
6. a reference-transcript (ASR) accuracy study on VCTK;
7. a speaking-pace study. It checks the length formula against real recordings of the run-1 and run-3 speakers. It
   also tests an opening-pause correction, which failed its dev criteria on the run-3 speakers.

Raw per-utterance results and summaries are in [results/](results/), and figures in [figures/](figures/).

## Protocol

**Data.** LibriTTS-R *test-clean* (24 kHz, restored read English). Its speakers are disjoint from F5-TTS's
training data (Emilia), so every voice is unseen by the backbone. 20 speakers were drawn with a fixed seed. Each
speaker gets 5 reference clips of 3–8 s and 2 held-out target utterances of 2.5–10 s with ≥ 6 words. The ground-truth
transcripts of the references are used as prompt text, isolating synthesis from ASR errors.

**Configurations.** Every configuration uses the *same* front-end-processed references, and every target uses the
*same random seed* across configurations, so comparisons are paired.

| Config | Description | Transformer passes / step |
|---|---|---|
| A_1shot | F5-TTS 1-shot baseline (reference 0), standard sampler | 1 |
| B_concat | references 0–2 concatenated into one prompt (≤ 20 s) | 1 (longer sequence) |
| C_mean | uniform barycentric velocity over references 0–2 ("mean conditioning") | 3 |
| D_msfs3 | MSFS: quality-weighted barycentre + window subspace steering, K = 3 | 3 |
| D_msfs3_cyc | MSFS, K = 3, cyclic anchor schedule | 1 |
| D_msfs5_cyc | MSFS, K = 5, cyclic anchor schedule | 1 |
| abl_quality_nosteer | quality weights, no steering (K = 3) | 3 |
| abl_frame_orthogonal | the poster's per-frame operator −(I−P_S)(x̂₁−μ) | 3 |
| abl_frame_ellipsoid | per-frame minimal ellipsoid projection | 3 |

All use 32 Euler steps with sway sampling (coef −1), CFG 2, speed 1. The **quality gate and watermark are disabled**
while generating, so the raw method is measured; the watermark is evaluated separately.

**Judges** (independent of the generation loop):

* **SIM-ECAPA (ref):** cosine between the output and the centroid of the five *raw* reference recordings
  (ECAPA-TDNN, the poster's metric).
* **SIM-ECAPA (GT) / SIM-WavLM (GT):** similarity to the speaker's *held-out* recording of the target sentence,
  which never conditions any configuration. This guards against rewarding prompt copying.
* **SIM-WavLM:** a second verifier (WavLM-base-plus-SV), so that gains are not an artefact of one embedding.
* **WER:** Whisper large-v3-turbo (the gate uses small.en, a different model) with a shared spoken-form normaliser.
* **Naturalness:** SQUIM-MOS (torchaudio) with a fixed clean non-matching reference. It replaces UTMOS, whose
  torch.hub distribution executes remote code.
* **Efficiency:** real-time factor (sampling + vocoding time / audio duration), transformer passes and peak VRAM.

**Statistics.** Means with 95% bootstrap CIs (2 000 resamples). Differences are paired by target, with 95% paired
bootstrap CIs, the Wilcoxon signed-rank p-value and the win rate.

**Long-paragraph test.** For 8 speakers, a 60–120-word original passage (≈30–40 s, chunked by the engine) is
generated with A_1shot, C_mean, D_msfs3 and D_msfs3_cyc. ECAPA similarity to the references is measured in 3 s
windows (1.5 s hop) to give the mean, minimum, first- vs last-third similarity and a linear drift slope per minute.

**Watermark robustness.** Up to 48 generated utterances are watermarked with AudioSeal (16-bit payload). They are
scored against unmarked outputs and real recordings under: none, white noise at 20 dB SNR, MP3 64 kb/s, 24→16→24 kHz
resampling, 4 kHz low-pass, −6 dB gain, and keeping only the middle 50%. Reported: ROC-AUC, TPR at 1% FPR, rates at
the default threshold, and payload bit accuracy.

## Results — LibriTTS-R test-clean (20 unseen speakers, 40 paired targets)

![Configs A–D](figures/main_metrics.png)

Mean [95% bootstrap CI]. SIM ↑ (cosine), WER ↓, SQUIM-MOS ↑ (1–5), RTF ↓ (generation time / audio duration on
the 4 GB laptop GPU). Full per-utterance data: [results/libritts_r_results.csv](results/libritts_r_results.csv).

| Config | SIM-ECAPA vs refs | SIM-ECAPA vs held-out GT | SIM-WavLM vs held-out GT | WER % | SQUIM-MOS | RTF | passes/step |
|---|---|---|---|---|---|---|---|
| A · F5-TTS 1-shot | 0.702 [0.674, 0.728] | 0.591 [0.555, 0.629] | 0.938 [0.925, 0.950] | 1.6 | **4.41** | **0.77** | 1 |
| B · naive concat | 0.765 [0.737, 0.789] | 0.647 [0.608, 0.685] | 0.953 [0.945, 0.961] | 2.6 | 4.33 | 1.54 | 1 |
| C · uniform barycentre | 0.775 [0.751, 0.795] | 0.648 [0.609, 0.684] | 0.952 [0.943, 0.960] | **1.1** | 4.40 | 2.20 | 3 |
| **D · MSFS-3 (full)** | 0.774 [0.750, 0.794] | 0.650 [0.612, 0.688] | 0.953 [0.945, 0.960] | 2.9 | 4.36 | 2.35 | 3 |
| **D · MSFS-3 cyclic** | 0.764 [0.740, 0.787] | 0.639 [0.602, 0.677] | 0.952 [0.943, 0.960] | 1.7 | 4.25 | 0.89 | 1 |
| **D · MSFS-5 cyclic** | **0.781** [0.754, 0.805] | **0.654** [0.614, 0.690] | 0.951 [0.942, 0.960] | 1.3 | 4.26 | 1.02 | 1 |
| ablation: weights, no steering | 0.772 [0.748, 0.794] | 0.649 [0.610, 0.688] | 0.953 [0.945, 0.960] | 2.6 | 4.39 | 2.13 | 3 |
| ablation: poster's frame ⊥ operator | 0.737 [0.714, 0.758] | 0.619 [0.584, 0.653] | 0.954 [0.946, 0.961] | 1.6 | 4.26 | 2.15 | 3 |
| ablation: frame ellipsoid | 0.773 [0.748, 0.794] | 0.649 [0.611, 0.688] | 0.953 [0.945, 0.960] | 2.7 | 4.39 | 2.22 | 3 |

**Paired differences** (candidate − baseline, same targets and seeds; Wilcoxon signed-rank):

| Comparison | ΔSIM-ECAPA refs | ΔSIM-ECAPA GT | ΔSIM-WavLM GT | ΔWER | ΔSQUIM-MOS |
|---|---|---|---|---|---|
| C vs A | **+0.073** [+0.056, +0.092], win 95 %, p = 3e-9 | **+0.057**, p = 2e-6 | **+0.014**, p = 7e-4 | −0.005 (n.s.) | −0.01 (n.s.) |
| D-3 vs A | **+0.072** [+0.053, +0.092], win 93 %, p = 5e-9 | **+0.059**, p = 3e-6 | **+0.015**, p = 2e-3 | +0.014 (n.s.) | −0.04 (n.s.) |
| D-3 cyclic vs A | **+0.063** [+0.042, +0.084], p = 2e-7 | **+0.048**, p = 5e-5 | **+0.014**, p = 0.01 | +0.002 (n.s.) | **−0.16**, p = 2e-4 |
| D-5 cyclic vs A | **+0.079** [+0.060, +0.098], win 90 %, p = 1e-9 | **+0.063**, p = 2e-5 | **+0.014**, p = 0.03 | −0.002 (n.s.) | **−0.15**, p = 6e-4 |
| B vs A | +0.063, p = 3e-6 | +0.057, p = 1e-4 | +0.016, p = 8e-3 | +0.010 (n.s.) | −0.08, p = 0.03 |
| poster ⊥ vs A | +0.036, p = 2e-3 | +0.029, p = 0.07 | +0.016 | 0.000 | **−0.15**, p = 2e-5 |
| D-3 vs C (weights + steering) | −0.001 (n.s.) | +0.002 (n.s.) | +0.001 (n.s.) | +0.018, p = 0.07 | −0.03 (n.s.) |
| D-3 vs weights-only (steering) | +0.001 (n.s.) | +0.001 (n.s.) | 0.000 (n.s.) | +0.004 (n.s.) | −0.03, p = 2e-3 |

**What the data say**

1. **Multi-clip conditioning works, and the barycentre carries the gain.** Every barycentric configuration beats
   1-shot F5-TTS on all four similarity measures, including both judges *and* the held-out recording that never
   conditions anything. D-3 gains +0.072 ECAPA SIM (≈ +10 % relative, 93 % win rate) with WER and naturalness
   statistically unchanged.
2. **More clips at 1× cost.** The cyclic schedule with five clips is the best configuration on similarity (0.781).
   It runs at RTF 1.02, versus 2.35 for the exact three-clip barycentre. The price is −0.15 SQUIM-MOS (significant):
   switching the conditioning clip between ODE steps costs a little smoothness.
3. **Subspace steering is neutral on clean read speech.** Window steering vs no steering: ΔSIM +0.001 (n.s.),
   ΔMOS −0.03. It behaves as designed, as a guardrail that rarely needs to act on in-distribution audio, but it
   does not improve similarity here. Quality weighting vs uniform weighting is also neutral, because LibriTTS-R
   clips are uniformly clean (weights ≈ 1/3).
4. **The proposal's own steering operator is harmful.** The per-frame hard projection $-(I-P_\mathcal S)(\hat x_1-\mu)$
   halves the multi-clip gain (+0.036 vs +0.071) and costs −0.15 MOS. The minimal ellipsoid correction used by
   Mirage does no such damage. This empirically confirms the method correction in METHOD.md §4.3.
5. **Naive concatenation is a strong baseline on similarity** (+0.063). It loses on cost (RTF 1.54, since the prompt
   is longer), on naturalness (−0.08) and on scalability, because the 30 s window caps it at about three short clips.

![Ablation](figures/ablation.png)

### Long-paragraph identity stability (8 speakers, ≈30 s passages)

![Long-form](figures/longform.png)

| Config | mean SIM | min SIM | first third → last third | drift slope / min | WER |
|---|---|---|---|---|---|
| A · 1-shot | 0.649 | 0.553 | 0.648 → 0.661 | +0.051 | 0.0 % |
| C · uniform barycentre | **0.710** | **0.593** | 0.712 → 0.718 | +0.019 | 0.0 % |
| D · MSFS-3 | 0.705 | 0.582 | 0.702 → 0.716 | +0.042 | 0.0 % |
| D · MSFS-3 cyclic | 0.691 | 0.554 | 0.682 → 0.706 | +0.061 | 0.3 % |

Multi-clip conditioning lifts identity throughout the passage (+0.06). **No configuration drifts.** Similarity in
the last third is equal to or higher than in the first, with all slopes ≥ 0, because the engine re-conditions every
≤18 s chunk on the same anchors. The poster's hypothesis that subspace projection *reduces long-utterance drift*
therefore cannot be confirmed at this length: there is no drift for it to remove. Testing it needs passages of
several minutes, or a backbone that conditions on its own previous output.

### Efficiency

![RTF](figures/rtf.png)

Transformer passes per ODE step set the cost: 1 for A, cyclic and stochastic schedules; K for the full barycentre.
Peak GPU memory for synthesis stayed around 1 GB in every configuration.

### Watermark robustness (AudioSeal, 48 marked vs 68 clean files)

The watermark residual sits 30.1 dB below the speech.

| Attack | ROC-AUC | TPR @ 1 % FPR | TPR / FPR at default threshold | payload bit accuracy |
|---|---|---|---|---|
| none | 1.000 | 1.00 | 1.00 / 0.00 | 1.000 |
| white noise, 20 dB SNR | 1.000 | 1.00 | 0.00 / 0.00 | 0.889 |
| MP3 64 kb/s | 1.000 | 1.00 | 1.00 / 0.00 | 0.891 |
| resample 24→16→24 kHz | 1.000 | 1.00 | 1.00 / 0.00 | 1.000 |
| low-pass 4 kHz | 1.000 | 1.00 | 1.00 / 0.00 | 0.996 |
| gain −6 dB | 1.000 | 1.00 | 1.00 / 0.00 | 1.000 |
| keep middle 50 % only | 0.925 | 0.85 | 0.54 / 0.00 | 0.609 |

Detection is perfectly separable under every attack except aggressive cropping of short (≈3–5 s) utterances.
Under 20 dB noise the score stays separable but falls below AudioSeal's default threshold of 0.5, so a
calibrated threshold (the 1 %-FPR operating point) should be used for noisy audio. The 16-bit payload survives
mild processing but not heavy cropping.

## Results — VCTK multi-accent subset (16 speakers, 8 accents, 32 paired targets)

Speakers and accents: Indian ×3, American ×5, Canadian ×2, Scottish ×2, and one each English, Irish,
South-African and Australian. The run used parquet shards 5, 16, 21 and 26 of `sanchit-gandhi/vctk`, keeping one
microphone take per sentence and excluding targets whose text appears among the references. VCTK clips are
**very short**: 3–5 s files, of which only about 2–3 s is speech.

| Config | SIM-ECAPA vs refs | SIM-ECAPA vs held-out GT | SIM-WavLM vs held-out GT | WER % | SQUIM-MOS | RTF |
|---|---|---|---|---|---|---|
| A · 1-shot | 0.661 [0.633, 0.689] | 0.618 [0.588, 0.650] | 0.902 | 0.8 | 4.35 | 1.02 |
| C · uniform barycentre | 0.684 [0.660, 0.708] | 0.625 [0.591, 0.657] | 0.914 | 0.8 | 4.33 | 2.78 |
| D · MSFS-3 | **0.686** [0.660, 0.711] | **0.627** [0.591, 0.661] | 0.915 | 0.8 | 4.29 | 3.08 |
| D · MSFS-3 cyclic | 0.666 [0.637, 0.694] | 0.614 [0.576, 0.648] | 0.917 | 0.8 | 4.34 | 1.22 |

Paired: D-3 vs A gives ΔSIM-ECAPA(refs) **+0.026** [+0.005, +0.046], p = 0.03, win 72 %. Against held-out
recordings it gives +0.009 [−0.010, +0.027] (n.s.), and WavLM gives +0.013 [+0.001, +0.026]. Cyclic vs A: +0.005
(n.s.). D-3 vs C: +0.002 (n.s.).

**Interpretation.** With 2–3 s clips the multi-clip benefit shrinks to roughly a third of the LibriTTS-R effect. It
remains significant only against the references, and the cyclic schedule no longer helps. Each extra clip adds little
new information when it is this short, and its prompt-to-target ratio is far from F5-TTS's training regime. Per-accent
cells (2–10 items each, in [results/vctk_summary.md](results/vctk_summary.md)) are too small for conclusions. The
direction is positive for American (+0.05), Indian (+0.04), English (+0.04) and South-African (+0.10) speakers and
negative for the 2-item Irish and Australian cells. **Practical guidance:** use clips of at least 5 s of speech; with
very short clips prefer the full barycentre to the cyclic schedule.

## Steering sweep — λ, plausibility radius ρ and rank r (16 *other* LibriTTS-R speakers)

The poster's "ablation over rank r and schedule λ(t)" was run on the test-clean speakers **not** used above
(`--exclude-from`), so nothing is tuned on the main test speakers. Settings: cyclic, K = 3, one target each.

![Sweep](figures/sweep.png)

| Setting | SIM-ECAPA | Δ vs λ = 0 [95% CI] | SQUIM-MOS | Δ vs λ = 0 |
|---|---|---|---|---|
| λ = 0 (no steering) | 0.728 | — | 4.32 | — |
| λ = 0.5, ρ × 1, r auto (shipped default) | 0.728 | −0.000 [−0.004, +0.004] | 4.31 | −0.004 (n.s.) |
| λ = 1 | 0.728 | +0.000 [−0.004, +0.005] | 4.31 | −0.007 (n.s.) |
| λ = 1, ρ × 0.5 | 0.726 | −0.002 [−0.008, +0.003] | 4.29 | −0.030, p = 0.02 |
| λ = 1, ρ × 0.25 (strong pull to μ_id) | **0.713** | **−0.016** [−0.031, −0.003], p = 0.02 | **4.23** | **−0.087**, p = 0.006 |
| r = 8 | 0.728 | −0.001 | 4.31 | −0.002 |
| r = 16 | 0.725 | −0.003 | 4.30 | −0.013 |

**Interpretation.** Steering strength and rank make no difference. Shrinking the plausibility ellipsoid, which
pulls generated windows towards the speaker's long-term average spectrum, *reduces* both similarity and
naturalness. F5-TTS's multi-clip outputs already sit inside the speaker's spectral envelope, and identity is
not captured by the average spectrum alone. The minimal-correction design is what keeps the shipped default
harmless: at ρ × 1 it almost never acts. The literal "attraction to the subspace" in the proposal is
counter-productive.

## Best-of-N take selection (dev: the 16 sweep speakers; confirmation: the 20 main speakers)

**Why.** Different seeds of the same sentence differ a lot. Over three takes from the three-clip barycentre,
similarity to the held-out recording varies by 0.021 WavLM / 0.048 ECAPA on average (max − min), about as much as
the whole multi-clip gain over 1-shot. The verification gate, however, passed 96.5 % of all 288 dev takes, so its
retries almost never fire and it never chose *between* voices. With `gate.candidates = N` the engine now always
generates N takes of each chunk and keeps the one `select_best` prefers (METHOD.md §6).

**Protocol** (`python -m mirage.eval.selection_study`). Every target is generated N times with the engine's own retry
seeds, with the gate off while generating. Each take is scored twice: by the gate, exactly as the engine scores it,
and by the independent judges. Best-of-k for every k ≤ N is then simulated offline with the engine's `select_best`,
so one run gives the whole curve. Because the gate selects with ECAPA, ECAPA-vs-references is optimistic for
selected takes. The pre-registered primary metric is therefore **WavLM similarity to the held-out recording** (a
different model, and a recording that never conditions anything), with ECAPA vs held-out as secondary and WER and
SQUIM-MOS as guardrails. Decisions were made on the 16 dev speakers and then checked once on the 20 main speakers,
where take 0 reproduces the main benchmark's D · MSFS-3 output (same seeds). CIs are speaker-cluster bootstraps;
p-values are Wilcoxon tests over per-speaker mean differences.

**Dev results** (16 speakers, 32 targets; Δ vs one take of the three-clip barycentre, i.e. the Quality preset;
compute includes the gate checks; full table: [results/selection_dev_summary.md](results/selection_dev_summary.md)):

| Configuration | compute × | WavLM vs held-out | ECAPA vs held-out | WER % | SQUIM-MOS |
|---|---|---|---|---|---|
| 1 clip, 1 take (F5-TTS 1-shot) | 0.33 | 0.927 (−0.016 [−0.026, −0.005]) | 0.592 (−0.047 [−0.069, −0.019]) | 1.6 | 4.32 |
| 3 clips, 1 take (Quality) | 1.00 | 0.942 | 0.639 | 0.6 | 4.35 |
| 3 clips, best of 2 | 2.26 | 0.944 (+0.002 [−0.003, +0.006]) | 0.647 (+0.008 [−0.004, +0.020]) | 1.4 | 4.38 |
| 3 clips, best of 3 (chosen on dev) | 3.38 | 0.946 (+0.004 [−0.002, +0.008], p = 0.07) | 0.654 (+0.016 [+0.001, +0.031], p = 0.06) | 1.3 | 4.37 |
| 3 clips, best of 3 chosen by the held-out judge (oracle) | 3.38 | 0.949 (+0.007 [+0.004, +0.010]) | 0.655 | 0.5 | 4.35 |
| 5 clips, 1 take | 1.68 | 0.938 (−0.004 [−0.017, +0.005]) | 0.651 (+0.013 [−0.006, +0.031]) | 1.5 | 4.33 |
| 5 clips, best of 2 | 3.60 | 0.940 (−0.002 [−0.015, +0.007]) | 0.664 (+0.025 [+0.009, +0.041], p = 0.01) | 0.8 | 4.34 |
| 5 clips → 3 highest-weight, 1 take | 1.10 | 0.933 (−0.009 [−0.019, −0.000]) | 0.641 (+0.002 [−0.011, +0.015]) | 2.5 | 4.33 |
| 5 clips → 3 highest-weight, best of 3 | 3.74 | 0.936 (−0.006 [−0.018, +0.003]) | 0.657 (+0.018 [−0.000, +0.036]) | 0.8 | 4.37 |
| 5 clips, cyclic, 1 take | 0.38 | 0.938 (−0.004 [−0.017, +0.006]) | 0.652 (+0.013 [−0.009, +0.034]) | 2.0 | 4.28 |
| 5 clips, cyclic, best of 3 | 1.57 | 0.938 (−0.004 [−0.014, +0.003]) | 0.654 (+0.015 [−0.012, +0.044]) | 2.4 | 4.27 |

**What the dev data said** (findings 1 and 2 did not survive the confirmation below)

1. **Three takes helped a three-clip voice on every realism judge.** WavLM +0.004 (borderline, p = 0.07), ECAPA vs
   held-out +0.016 (CI excludes 0) and SQUIM-MOS +0.03. The gate's choice captured about half of what an oracle that
   could see the held-out recording would gain (+0.0037 of +0.0071).
2. **The gain was in the bad takes.** The gate kept the take the independent WavLM judge ranks best in 18 of 32
   targets (chance: 11), and the worst in only 5 (chance: 11). All five targets whose first take was clearly off
   (≥ 0.02 below their best take) were rescued, e.g. 0.883 → 0.915 and 0.913 → 0.943. The 10th-percentile WavLM
   similarity rose from 0.898 to 0.912.
3. **WER is not harmed.** The mean rises from 0.6 % to 1.3 % because of a single target. There the judge heard
   "looks on approvingly" as "looks unapprovingly", while the gate's small.en heard the same take correctly; the two
   phrases are nearly homophones. No other target's WER got worse.
4. **For five-clip voices, keep every clip.** Restricting the barycentre to the three highest-weight anchors and
   spending the saved compute on a third take was worse than all five anchors with two takes, on both similarity
   judges and at equal cost (WavLM 0.936 vs 0.940, ECAPA 0.657 vs 0.664). Quality therefore keeps every clip, and the
   optional take budget (METHOD.md §6) limits takes, never clips.
5. **Best-of-N does not help the cyclic schedule** on the primary metric (0.938 → 0.938).

**Confirmation on the 20 main speakers** (40 targets, the dev choices fixed in advance). Take 0 reproduces the main
benchmark's D · MSFS-3 row exactly: same seeds, and identical scores and transcripts for all 40 targets. Δ is again
vs one take of three clips. Full table: [results/selection_test_summary.md](results/selection_test_summary.md).

| Configuration | compute × | WavLM vs held-out | ECAPA vs held-out | WER % | SQUIM-MOS |
|---|---|---|---|---|---|
| 3 clips, 1 take (Quality) | 1.00 | 0.953 | 0.650 | 2.9 | 4.36 |
| 3 clips, best of 2 | 2.26 | 0.954 (+0.000 [−0.002, +0.003]) | 0.656 (+0.006 [−0.005, +0.019]) | 2.9 | 4.43 |
| 3 clips, best of 3 (chosen on dev) | 3.37 | **0.953 (−0.000 [−0.004, +0.003], p = 0.81)** | 0.656 (+0.007 [−0.005, +0.019], p = 0.56) | 2.9 | 4.38 |
| 3 clips, best of 3 chosen by the held-out judge (oracle) | 3.37 | 0.962 (+0.009 [+0.005, +0.014]) | 0.650 (+0.001 [−0.008, +0.010]) | 3.1 | 4.39 |
| 5 clips, 1 take | 1.59 | 0.956 (+0.003 [−0.004, +0.008]) | 0.672 (+0.022 [+0.008, +0.036], p = 0.007) | 1.5 | 4.39 |
| 5 clips, best of 2 | 3.45 | 0.957 (+0.004 [−0.003, +0.010]) | 0.674 (+0.024 [+0.013, +0.037]) | 1.3 | 4.43 |

**What the confirmation says**

1. **Best of three does not replicate on the primary metric.** WavLM similarity to the held-out recording is
   unchanged (−0.000 [−0.004, +0.003], p = 0.81, against +0.004 on dev). ECAPA vs held-out (+0.007) and SQUIM-MOS
   (+0.02) keep their sign but are not significant. Five-clip voices gain nothing from a second take either: against
   one take of the same five clips, WavLM +0.001 [−0.001, +0.004] and ECAPA +0.002 [−0.004, +0.009].
2. **The gate's choice is no better than chance for the independent judge.** It kept the WavLM-best take in 12 of 40
   targets and the WavLM-worst in 11 (chance: 13 each). It rescued 2 of the 5 clearly-off first takes, and the
   10th-percentile WavLM similarity fell from 0.926 to 0.916.
3. **The judges disagree about which take is best.** Picking the WavLM-best take raises WavLM by +0.009 but ECAPA vs
   held-out by only +0.001. Picking by ECAPA (the gate) raises ECAPA by +0.007 but WavLM by −0.000. Pooled over both
   runs, the cross-judge gains are +0.008 and +0.002. Most of the take-to-take spread is therefore specific to each
   verifier rather than a difference in the voice that independent judges agree on, so re-rolling the seed has little
   real identity to win.
4. **More clips help, again.** On the same targets, five clips beat three on ECAPA vs held-out by +0.022
   [+0.008, +0.036] (p = 0.007), with WavLM +0.003 (n.s.) and WER falling from 2.9 % to 1.5 %. This supports keeping
   every clip in the barycentre (dev finding 4).

**Pooled** over both runs (36 speakers, 72 targets; post hoc,
[results/selection_pooled_summary.md](results/selection_pooled_summary.md)), best of three gives:
* WavLM +0.002 [−0.001, +0.004] (p = 0.17);
* ECAPA vs held-out +0.011 [+0.001, +0.021] (p = 0.06), partly inflated because the gate selects with ECAPA;
* SQUIM-MOS +0.02 [−0.00, +0.05] (p = 0.04), with WER unchanged;
* all at 3.4× the compute.

The one clearly significant pooled effect is SQUIM-MOS +0.05 for best of two (p = 0.009). It is one of many
comparisons made after the fact.

**Decision.** The pre-registered test failed, so best-of-N is not a default. Every preset keeps one take; the gate
still re-samples a take that fails. Quality is the exact barycentre over every clip. N takes remain available per
request (`candidates`, the web app's *Takes per chunk* slider, `--takes`) for users willing to wait N times as long
for a small and uncertain gain.

## ODE steps and guidance strength (Quality preset)

**Why.** Every benchmark above uses F5-TTS's standard sampler settings: 32 Euler steps with sway sampling, and
classifier-free guidance (CFG) strength 2. Neither was tuned for multi-clip conditioning. More steps follow the flow
more precisely. Stronger guidance pushes the output harder toward its conditioning (the voice and the text), at some
risk of harsher audio.

**Protocol** (`python -m mirage.eval.selection_study --bases full3,full3_nfe64,full3_cfg1.5,full3_cfg2.5,full3_cfg3
--takes 1`). Each target gets one take with the main benchmark's seeds. It is paired against the Quality preset's take
(32 steps, CFG 2), which the generator reproduces exactly. The settings tested are 64 steps at CFG 2, and CFG 1.5, 2.5
and 3 at 32 steps. The metrics are as above. The decision rule was fixed before generation:

* **Dev** (the 16 sweep speakers). A setting is eligible if:
  * WavLM vs held-out does not drop;
  * WER rises by at most 1 point;
  * SQUIM-MOS falls by at most 0.05.

  For each knob, the eligible setting with the largest WavLM gain goes forward. If no setting gains, the one with
  the largest SQUIM-MOS gain goes forward, provided that gain is at least +0.05.
* **Test** (the 20 main speakers). A setting becomes the Quality default only if all three hold:
  * it improves WavLM vs held-out or SQUIM-MOS with p < 0.025 (0.05 split over the two endpoints);
  * no similarity or naturalness metric gets worse with p < 0.05;
  * WER rises by at most 1 point.

  If both knobs pass, only the one with the larger WavLM gain is adopted, because their combination was not tested.

**Dev results** (16 speakers, 32 targets; Δ vs the Quality preset's 32 steps at CFG 2; generation RTF on the
evaluation GPU; full table: [results/steps_cfg_dev_summary.md](results/steps_cfg_dev_summary.md)). The 32-step,
CFG 2 takes are the first takes of the take-selection dev run, which the generator reproduces exactly.

| Setting | RTF | WavLM vs held-out | ECAPA vs held-out | WER % | SQUIM-MOS |
|---|---|---|---|---|---|
| 32 steps, CFG 2 (Quality) | 2.07 | 0.942 | 0.639 | 0.6 | 4.35 |
| 64 steps, CFG 2 | 4.10 | 0.940 (−0.002 [−0.004, +0.000], p = 0.07) | 0.641 (+0.003 [−0.003, +0.009]) | 0.6 | 4.35 (+0.01) |
| 32 steps, CFG 1.5 | 2.02 | 0.942 (−0.000 [−0.004, +0.003]) | **0.630 (−0.009 [−0.014, −0.003], p = 0.01)** | 0.8 | 4.35 (+0.00) |
| 32 steps, CFG 2.5 | 2.02 | 0.939 (−0.003 [−0.005, −0.000], p = 0.05) | 0.642 (+0.003 [−0.001, +0.007]) | 0.6 | 4.34 (−0.00) |
| 32 steps, CFG 3 | 2.02 | **0.935 (−0.007 [−0.012, −0.003], p = 0.008)** | 0.642 (+0.003 [−0.003, +0.010]) | 0.6 | 4.37 (+0.02) |

**What the data say**

1. **F5-TTS's defaults are the best of the settings tried.** No setting raised similarity to the held-out recording.
   Under the fixed rule none was eligible, nothing went on to the test speakers, and Quality keeps 32 steps and CFG 2.
2. **Guidance trades one verifier against the other.** Raising CFG lowers WavLM similarity steadily (2.5: −0.003,
   p = 0.05; 3: −0.007, p = 0.008), while ECAPA gains a non-significant +0.003. Lowering it to 1.5 costs ECAPA
   −0.009 (p = 0.01). CFG 2 is the only value that harms neither judge.
3. **64 steps doubles the time for nothing.** WavLM −0.002 (p = 0.07), ECAPA +0.003 and SQUIM-MOS +0.01 are all
   within noise. The 32-step sway-sampled solver already gives what 64 steps do.

## Speaking pace

**Why.** F5-TTS must be told how long the new speech will be. Mirage sets that length by formula, as F5-TTS does:
the reference clips' mel frames per byte of transcript, averaged over the clips with their weights, times the bytes
of the new text. The similarity judges barely notice pace, but a listener does. The length was therefore checked
against real recordings of the same speakers.

### The length formula

`python -m mirage.eval.pace_study` rebuilds every benchmark voice the way the benchmarks do: the front-end runs on
the same reference clips, with quality weights over the first 1, 3 or 5 clips. The formula's length is then compared
with real recordings of up to 40 other sentences per speaker, 1,310 sentences from the 36 speakers of runs 1 and 3.
Nothing is synthesised, because the formula fixes the generated length. It matched the lengths the engine produced
for the benchmark targets to 0.45% on average. Speech time is measured as in the opening-pause test below.
*Bias* is the mean ln(formula / real speech time), shown as a percentage; *error* is the mean |ln ratio| per
sentence. Speakers weigh equally. Full table: [results/pace_summary.md](results/pace_summary.md).

| Clips | Bias (bytes, as used) | Error: bytes | letters | syllables | words |
|---|---|---|---|---|---|
| 1 | −5.3% [−8.6, −1.7] | 12.9% | 13.3% | 14.5% | 19.9% |
| 3 | −3.3% [−5.4, −1.1] | 10.1% | 10.9% | 11.8% | 14.5% |
| 5 | −3.4% [−5.2, −1.6] | **9.5%** | 10.3% | 11.2% | 13.8% |

1. **Counting characters is the best unit.** On the same anchors, letters, syllables and words all err more: +0.8,
   +1.7 and +4.4 points with five clips (p < 0.001 each). Mirage keeps F5-TTS's bytes.
2. **Five clips nearly reach the floor.** Each speaker's own average rate over all their other sentences predicts the
   length with an error of 8.3%. Five clips come within 1.2 points of that. The rest is how much a person's pace
   varies from sentence to sentence, which no rate can predict from the text.
3. **The formula allows about 3% too little time.** With five clips the bias is −3.4% [−5.2, −1.6], or −1.4% against
   the whole recording, edge silences included. One speaker in 36 is off by more than 10%.

### The opening pause

**Why.** In the saved benchmark outputs the model began every clip with a pause of 0.4–1.3 s, as if a sentence had
just ended, and then spoke right up to the last frame. That pause comes out of the time the formula allows, so the
speech itself may run fast. The setting `opening_pause_sec` adds a fixed amount of time to every chunk's length.

**Protocol** (`python -m mirage.eval.selection_study --bases full3,full3_pause0.25,full3_pause0.5 --takes 1`). Each
target gets one take with the main benchmark's seeds, at +0 s (the Quality preset with three clips), +0.25 s and
+0.5 s. Every take is timed with the same voice-activity detector (Silero) as the held-out recording of the same
sentence. Speech time counts every pause up to 0.4 s, plus 0.1 s at each edge, which is how the front-end cuts
reference clips. The **pace error** of a take is |ln(speech time of the take / speech time of the recording)|. The
other metrics are as above. The decision rule was fixed before generation:

* **Dev** (the 16 sweep speakers). A setting is eligible if all of these hold:
  * it lowers the mean pace error and brings the mean speech-time ratio closer to 1;
  * WavLM vs held-out falls by at most 0.002 and ECAPA vs held-out by at most 0.005;
  * WER rises by at most 1 point and SQUIM-MOS falls by at most 0.05;
  * the opening pause stays under 1 s on average.

  The eligible setting with the lowest pace error goes forward.
* **Test** (the 20 main speakers). The setting becomes the default only if all three hold:
  * the pace error falls with p < 0.05 (Wilcoxon over per-speaker means, as above);
  * no similarity or naturalness metric gets worse with p < 0.05;
  * WER rises by at most 1 point.

**Dev results** (16 speakers, 32 targets; Δ vs +0 s; full table:
[results/pause_dev_summary.md](results/pause_dev_summary.md)). The +0 s takes reproduce the reference of the
sampler-settings check exactly.

| Extra time | Speech time ÷ recording | Pace error | Opening pause | WavLM vs held-out | ECAPA vs held-out | WER % | SQUIM-MOS |
|---|---|---|---|---|---|---|---|
| +0 s (Quality) | 0.918 | 11.8% | 0.37 s | 0.942 | 0.639 | 0.6 | 4.35 |
| +0.25 s | 0.946 | 9.4% (−2.4 pt [−3.8, −1.1], p = 0.003) | 0.46 s | **0.934 (−0.008 [−0.015, −0.002], p = 0.04)** | 0.643 (+0.005) | 1.7 | 4.34 (−0.00) |
| +0.5 s | 0.979 | **8.1% (−3.7 pt [−6.0, −1.6], p = 0.006)** | 0.54 s | **0.934 (−0.009 [−0.017, −0.002], p = 0.04)** | **0.653 (+0.014 [+0.004, +0.024], p = 0.02)** | 1.7 | 4.30 (−0.05) |

**What the data say**

1. **The catch is real.** With the formula's length, the clone's speech is 8% shorter than the speaker's own
   reading of the same sentence (ratio 0.918). That is the formula's −3% plus the opening pause: median 0.34 s,
   range 0.06–0.82 s. The model then speaks right up to the last frame, with no closing silence in any take.
2. **Extra time fixes the pace.** The model spends most of it on speech. With +0.5 s the ratio is 0.979 and the
   pace error falls from 11.8% to 8.1% (p = 0.006), while the opening pause grows by only 0.17 s.
3. **But WavLM similarity drops.** Both settings lower WavLM vs held-out by about 0.008 (p = 0.04), beyond the 0.002
   margin, while ECAPA rises (+0.014 at +0.5 s, p = 0.02). WER rises by 1.1 points (n.s.), mostly from two short
   sentences that were misheard. Post hoc, both effects concentrate in the shorter half of the sentences, where a
   fixed 0.5 s is a larger share of the length. At +0.5 s, WavLM falls by 0.016 for sentences of 2.7–8.3 s and by
   0.002 for 8.3–10.1 s.

**Decision.** No setting met the pre-registered criteria, so nothing went on to the test speakers, and
`opening_pause_sec` stays 0. It remains in the config (`msfs.opening_pause_sec: 0.5`) for users who value pace over
the WavLM score. A correction proportional to sentence length might avoid the cost on short sentences, but it would
need its own pre-registered test.

## Reference-transcript accuracy (VCTK, 249 clips, 21 speakers)

The benchmarks use ground-truth transcripts, but the app transcribes every reference clip, and F5-TTS conditions on
that text. `python -m mirage.eval.asr_study` transcribes 12 clips from each speaker in VCTK shards 5, 16, 21 and 26
with the previous onboarding model (small.en, CPU) and the new one (large-v3-turbo, GPU). Raw WER uses the
benchmark's normaliser. *Content* WER also counts British/American spellings ("colour"/"color") and contractions
("I'm"/"I am") as equal, since they sound the same. Full table: [results/asr_summary.md](results/asr_summary.md).

| Accent | clips | WER small.en | WER turbo | content WER small.en | content WER turbo |
|---|---|---|---|---|---|
| all | 249 | 1.2 % | 1.2 % | 0.9 % | **0.8 %** |
| American | 60 | 0.9 % | 0.8 % | 0.7 % | 0.5 % |
| Indian | 36 | 1.3 % | 1.3 % | 1.3 % | 0.9 % |
| Irish | 36 | 1.7 % | 1.8 % | 1.3 % | 1.5 % |
| Scottish | 33 | 1.2 % | 0.7 % | 0.7 % | 0.2 % |
| Canadian | 24 | 1.3 % | 2.0 % | 0.0 % | 0.7 % |
| Australian | 24 | 0.0 % | 0.3 % | 0.0 % | 0.0 % |
| English | 12 | 3.9 % | 3.4 % | 3.4 % | 2.8 % |
| British | 12 | 0.0 % | 0.6 % | 0.0 % | 0.0 % |
| South-African | 12 | 1.7 % | 1.1 % | 0.0 % | 0.6 % |

Clips with a content error: 9 % with small.en and 7 % with turbo. Turbo fixed 9 clips that small.en got wrong
("plastic snake" → "plastic stake", "position" → "possession", "red bags" → "rad bags") and erred on 3 of its own,
one badly ("no one ever finds it" → "now I never find this"). In a further 11 clips both models agree on the same
departure from the script, which is mostly the speaker's reading ("we will go *to* meet her") and is exactly what
the prompt text should contain. On clean read speech both models are nearly perfect. Turbo's advantage is
therefore small and not significant (sign test on the 12 discordant clips, p = 0.15), and whether it grows on
noisy, spontaneous browser recordings was not measured. Turbo transcribes a clip in 0.41 s on the GPU against
1.76 s for small.en on the CPU, so it is kept for onboarding.

## Application-level checks

**Preset latency** (12.4 s of speech, 3-clip voice, RTX 3050 Ti Laptop; [results/preset_timings.json](results/preset_timings.json)):

| Preset | transformer passes | RTF, generation only | RTF, with verification gate | peak VRAM |
|---|---|---|---|---|
| Fast (16 EPSS steps, cyclic) | 16 | 0.29 | 0.51 | 1.04 GB |
| Balanced (32 steps, cyclic) | 32 | 0.61 | 0.83 | 1.04 GB |
| Quality (32 steps, full barycentre; the default) | 96 | 1.77 | 2.00 | 1.04 GB |
| Quality with 3 takes per chunk (opt-in) | 288 | 5.39 | 6.00 | 1.04 GB |

Peak VRAM is PyTorch's peak during synthesis. The whole process, including the large-v3-turbo transcriber kept on
the GPU, used 2.4 GB of the card's 4 GB (nvidia-smi). Onboarding the three clips took 3.0 s, and their automatic
transcripts matched the known text exactly.

**Spoken-consent verification** with real models ([results/spoken_consent_test.json](results/spoken_consent_test.json)).
The candidate recordings were produced by synthesis, which makes the protocol fully reproducible:

| Consent recording | words (WER) | voice (ECAPA cos) | Mirage watermark | verified |
|---|---|---|---|---|
| right words, same voice, unwatermarked clone | 0.00 | 0.80 | no | **yes**, a spoof passes (limitation) |
| right words, same voice, Mirage output | 0.00 | 0.79 | yes | no: rejected as synthetic |
| wrong words, same voice | 0.95 | 0.76 | no | no: words do not match |
| right words, different speaker | 0.00 | 0.23 | no | no: voice does not match |

The check reliably binds "these words, in this voice". It cannot prove liveness: a clone produced by another,
unwatermarked system would pass, as the first row shows. Industry systems face the same limit and add anti-spoofing
classifiers.

**Browser end-to-end test** (`scripts/e2e_ui.py`, Playwright/Chromium, real server, Quality preset on GPU) walks
through consent → upload → build → speak → verify → delete with **zero console errors**. Onboarding three clips took
11 s. The app opened on the Quality preset with one take per chunk. Synthesising 12.4 s of speech took 26 s (RTF
1.99), giving ECAPA similarity 0.87, WER 0 % and a verified watermark. The downloaded file was then re-detected as
watermarked with its AI-disclosure tag ([results/e2e_ui_report.json](results/e2e_ui_report.json)). Screenshots
are in [screenshots/](screenshots/).

## Threats to validity

* **Scale.** 20 speakers × 2 targets (40 paired items) detects only moderate effects; CIs are reported for this reason.
* **Read speech only.** LibriTTS-R (clean audiobook speech) and VCTK (studio-read sentences, 8 accents, small
  per-accent groups) were evaluated. Noisy, emotional and conversational references were not; the quality
  weighting and SNR-gated front-end are designed for exactly those cases and remain untested at scale.
* **Automatic judges only.** No human MOS/ABX test was run. ECAPA/WavLM similarity and SQUIM-MOS correlate with,
  but are not, human judgements.
* **Selection and judging share a model.** Best-of-N picks takes with ECAPA, so ECAPA-vs-references overstates its
  gain. The take-selection results therefore rest on WavLM and on similarity to held-out recordings, which the
  selector never sees.
* **Hardware.** RTFs come from a 4 GB laptop GPU with the evaluation judges resident in memory. Absolute speed on
  a desktop GPU will be several times higher; relative costs (passes per step) are hardware-independent.
