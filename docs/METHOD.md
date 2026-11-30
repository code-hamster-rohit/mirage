# Mirage — method and design rationale

This document specifies what Mirage computes, how it relates to the MSFS proposal (poster + project
proposal), and **where and why the implementation deliberately departs from the proposal**.
Every claim marked *(tested)* is checked by the unit tests in `tests/`.

## 1. Pipeline

| # | Stage | Implementation | Trainable? |
|---|---|---|---|
| 01 | Consented audio | Versioned consent statement, SHA-256 of statement and of every source clip | – |
| 02 | Audio front-end | Silero VAD → VAD-informed SNR → SNR-gated Wiener/DeepFilterNet denoising → pause compression → split long recordings into ≤10 s anchors → faster-whisper transcripts → YIN F0 | frozen |
| 03 | Speaker subspace | Weighted truncated SVD/PPCA of reference log-mel frames + windowed statistics, Gavish–Donoho rank, pitch range, ECAPA centroid → signed cartridge | closed form |
| 04 | Text front-end | NFKC, numbers/currency/dates/ordinals/times/URLs/acronyms → words; sentence/clause-aware chunking under the 30 s window | rules |
| 05 | MSFS + CFM | Frozen F5-TTS v1 DiT; barycentric CFG velocity over anchors; endpoint-space minimal subspace correction; Euler + sway sampling | frozen |
| 06 | Vocoder | Vocos (24 kHz, 100 mel bands) | frozen |
| 07 | Safety gate | Whisper WER + ECAPA SIM + F0-range acceptance test; best-of-N take selection and bounded re-sampling; AudioSeal watermark (keyed spread-spectrum fallback); RIFF INFO disclosure + JSON manifest | frozen |

No network weights are trained or fine-tuned per user (zero per-user retraining, as proposed).

## 2. Notation

* Log-mel frames $h\in\mathbb R^d$, $d=100$ (F5-TTS/Vocos features: 24 kHz, hop 256, natural-log magnitude).
* $K$ anchors (qualified reference segments) $c_k=(M_k, y_k)$: log-mel prompt $M_k\in\mathbb R^{L_k\times d}$ and transcript $y_k$; barycentric weights $w_k\ge 0,\ \sum_k w_k=1$.
* Rectified-flow path $x_t=(1-t)x_0+t\,x_1$, $x_0\sim\mathcal N(0,I)$; $v_\theta(x_t,t;c,y)$ is the frozen F5-TTS velocity, used with classifier-free guidance $v=v_c+s(v_c-v_u)$, $s=2$.
* Generated region $x_t^{gen}\in\mathbb R^{G\times d}$ (shared by all anchors).

> **Space consistency fix.** The poster defines $h^{(n)}$ as "frame latents of the frozen F5-TTS encoder",
> but then applies the projector to the ODE state $x_t$. F5-TTS has no separate encoder and its DiT hidden states
> (1024-d) do not live in the space of $x_t$ (100-d log-mel). For $P_\mathcal S x_t$ to be defined, $h$ must be a
> log-mel frame — which is what Mirage uses.

## 3. Stage 3 — speaker subspace

**Speech frames.** Only VAD-speech frames enter the statistics (silence would otherwise dominate the mean).
Each frame of anchor $k$ carries weight $w_k$.

**Centroid and basis.** $\mu_{id}=\sum_n\omega_n h^{(n)}/\sum_n\omega_n$ — the long-term average spectrum (LTAS), the
classic acoustic correlate of vocal-tract geometry. The weighted covariance $C=\sum_n\omega_n(h^{(n)}-\mu)(h^{(n)}-\mu)^\top/\sum\omega$
is eigendecomposed (equivalent to the truncated SVD of $H_{ref}$); $U_r$ holds the top-$r$ eigenvectors *(tested: recovers a planted rank-3 subspace with principal-angle cosine > 0.99)*.

**Rank (improvement).** Instead of a hand-tuned $r$, Mirage uses the Gavish–Donoho optimal hard threshold for
singular values with unknown noise, $\tau=\omega(\beta)\,\mathrm{median}(\sigma_i)$, $\omega(\beta)\approx0.56\beta^3-0.95\beta^2+1.82\beta+1.43$,
$\beta=d/N_{eff}$, clamped to $[4,32]$ *(tested: ≤2 on pure noise; exact on planted rank)*. `rank: "energy:0.9"` or a
fixed integer are available for ablations.

**Probabilistic PCA.** The subspace is turned into a Gaussian plausibility model
$C=U_r\,\mathrm{diag}(\tau_1^2..\tau_r^2)\,U_r^\top+\tau_\perp^2(I-P_\mathcal S)$, $P_\mathcal S=U_rU_r^\top$, estimated twice:

* **frames** — $\tau_i^2=\lambda_i$, $\tau_\perp^2=\overline{\lambda}_{i>r}$ (PPCA ML estimate);
* **~1 s Hann windows** (local LTAS) — empirical variances of window means along each $u_i$ and off-subspace, shrunk
  towards $\lambda_i/W_{eff}$ (Bayesian pseudo-count 6, $W_{eff}=W/4$ for frame correlation) because a few clips give
  only tens of windows.

The plausibility radius $\rho$ is the 95th percentile of the reference windows' Mahalanobis distances (χ-based
fallback for very short references). Box bounds on window spectral tilt and per-band window energy are stored as
physiological envelope limits.

## 4. Stage 5 — the MSFS sampler

### 4.1 Barycentric velocity = product of experts

For the rectified-flow path, Tweedie's formula gives $v(x,t)=\big(x+(1-t)\nabla_x\log p_t(x)\big)/t$: the velocity
is *affine in the score with coefficients independent of the conditioning*. Therefore, with $\sum_k w_k=1$,

$$\bar v(x,t)=\sum_k w_k\,v_\theta(x,t;c_k,y)=\frac{x+(1-t)\nabla_x\log\prod_k p_t(x\mid c_k)^{w_k}}{t},$$

i.e. **the barycentric velocity is exactly the velocity associated with the per-time geometric mixture (product of
experts) of the clip-conditioned distributions** *(tested numerically)*. A product of experts concentrates on what
all experts agree on — the speaker's identity — and suppresses what only one clip exhibits (its room, its noise,
its one-off prosody). This is the principled reason multi-clip conditioning helps, and why it is *not* "mean pooling".
For equal-variance Gaussian experts the ODE transports $\mathcal N(0,1)$ exactly to the PoE target *(tested to
±0.02)*; in general it is the standard compositional approximation (as in score-composition for diffusion models).

**Implementation details.** Each anchor sees the *same* generated region; only its prompt differs:
`x_in^(k) = [x_ref^(k) | x_gen]`, `cond^(k) = [M_k | 0]`, `text^(k) = y_k + y_gen`. The prompt region either evolves
under the anchor's own velocity (`free`, exactly F5-TTS's behaviour) or is pinned to its analytic interpolant
$(1-t)\varepsilon_k+tM_k$ (`replace`, used by the 1×-cost schedules, matches the training distribution because
F5-TTS is trained on exactly this interpolant outside the infilling span). The duration is estimated from the
*pooled* speaking rate $\sum_k w_k\,L_k/\mathrm{bytes}(y_k)$, more robust than one clip's rate. Against real
recordings, bytes beat letters, syllables and words as the unit, and five clips come within 1.2 points of the error
floor. The model opens each chunk with a short pause, though, which leaves the clone's speech about 8% shorter than
the speaker's. `opening_pause_sec` adds time for it. It fixes the pace but lowered WavLM similarity, so it is off by
default (EVALUATION.md, "Speaking pace").

### 4.2 Anchor schedules (improvement: cost)

The proposal's barycentre costs $K$ transformer passes per step. Mirage offers:

* `full` — exact $\bar v$ (K× cost);
* `cyclic` — one anchor per step chosen by smooth weighted round-robin (visits ∝ $w_k$ exactly, *tested*);
* `stochastic` — one anchor per step sampled from $w$ — an unbiased random-batch estimate of $\bar v$
  (random-batch methods for interacting particle systems).

`cyclic`/`stochastic` run at **single-reference F5-TTS cost** while still using every clip.

### 4.3 Subspace steering on the endpoint estimate (improvement: correctness)

The poster steers the state: $-\lambda(t)(I-P_\mathcal S)(x_t-\mu_{id})$. At small $t$, $x_t$ is almost pure Gaussian
noise, which *should not* lie on a speaker subspace, so this term fights the probability-flow ODE. Mirage instead
corrects the **posterior endpoint estimate** $\hat x_1=x_t+(1-t)\bar v=\mathbb E[x_1\mid x_t]$ and converts the
correction back into a velocity:

$$\bar v\;\leftarrow\;\bar v+\lambda(t)\,\Delta(\hat x_1)/(1-t).$$

An Euler step of size $h$ then moves the trajectory a fraction $h/(1-t)$ of the way to the corrected endpoint; at the
final step ($h=1-t$) the output is exactly $\hat x_1+\lambda_{final}\Delta$.

**Why windows.** Window means (local LTAS) are *linear* in $\hat x_1$, so they commute with the posterior
expectation: steering them is meaningful at every $t$, even when $\hat x_1$ is blurry. Per-frame log-mel vectors,
in contrast, encode phonetic content; projecting each frame onto a rank-$r$ basis (the poster's operator) removes
detail the speaker never happened to say in the references.

**The minimal correction.** For each window mean $m$ with deviation $d=m-\mu_{id}$, Mirage solves

$$\min_{d'}\ \|d'-d\|^2\quad\text{s.t.}\quad d'^\top C^{-1}d'\le\rho^2 .$$

KKT gives $d'=(I+\nu C^{-1})^{-1}d$ with $\nu\ge0$; in the PPCA eigenbasis the in-subspace coordinates scale by
$\tau_i^2/(\tau_i^2+\nu)$ and the orthogonal residual by $\tau_\perp^2/(\tau_\perp^2+\nu)$, with $\nu$ the root of a
monotone 1-D secular equation (bisection). Properties *(all tested)*:

* **zero change for plausible audio** — inside the ellipsoid $\nu=0$; this resolves the proposal's own
  "over-constraint vs expressivity" challenge by construction;
* **minimal** — no other boundary point is closer (checked against 4 000 random boundary points);
* **dominated by $(I-P_\mathcal S)$** — because $\tau_\perp\ll\tau_i$, the orthogonal residual absorbs >10× more of the
  correction than in-subspace motion: the poster's orthogonal steering emerges as the dominant term;
* **the poster's operator is a limit** — $\tau_\perp,\rho\to0$ gives the hard projection onto $\mu_{id}+\mathrm{span}(U_r)$
  (`steer_mode: frame_orthogonal` implements it exactly for ablation);
* **smooth in time** — window corrections are spread back to frames with a Hann partition of unity, so the
  correction is a slowly varying spectral EQ, never an edit of phonetic detail; silence frames are untouched.

Schedule: $\lambda(t)$ ramps (raised cosine) from 0 at $t=0.1$ to $\lambda_{max}=0.5$, and $\lambda_{final}=1$ at the
last step, which guarantees that every speech window of the output satisfies the speaker model.

**Empirical status** ([EVALUATION.md](EVALUATION.md)):

* On clean read speech the window correction is **neutral**: ΔSIM +0.001 (n.s.) at any λ or rank on disjoint speakers.
* The proposal's per-frame hard projection **halves** the multi-clip gain and costs −0.15 SQUIM-MOS.
* Shrinking the ellipsoid, i.e. pulling harder towards μ<sub>id</sub>, lowers both similarity and naturalness.

The barycentre is what improves identity. The steering survives as a zero-cost guardrail precisely *because* it is
a minimal, inside-is-untouched correction. Whether it helps on noisy or out-of-domain references is untested.

### 4.4 Physiological guardrails (improvement: projections + acceptance test)

The proposal adds $-\eta(t)\nabla_x L_{phys}$ with $L_{phys}$ on F0 quantiles and spectral tilt. Mirage splits it:

* **spectral tilt and band energy** are linear in the window means, so they are enforced *exactly* as projections
  onto box constraints (the proximal operator of the constraint indicator) inside the same correction — no step
  size to tune, cannot overshoot, inactive when satisfied;
* **F0** is a non-linear function of the spectrum that cannot be read reliably from a blurry early-$t$ estimate, and
  a differentiable pitch tracker through the vocoder would add cost and fragility. Mirage therefore checks F0 on the
  final waveform (YIN) against the speaker's pooled range ±3 semitones as part of the verification gate, and
  re-samples the chunk if it fails.

## 5. Stage 2 — reference qualification (improvements)

* **SNR-gated denoising.** The cloned voice reproduces denoiser artefacts, so clean clips (SNR ≥ 20 dB) are never
  processed. Noisy clips get a conservative decision-directed Wiener filter (DeepFilterNet if installed).
* **Long recordings become several anchors.** Clips are split at VAD pauses into ≤10 s anchors with compressed pauses,
  and each is transcribed separately, so one 60 s recording yields up to five well-formed prompts.
* **Accurate prompt transcripts.** F5-TTS aligns the prompt text with the prompt audio implicitly, so a misheard
  word in a reference transcript causes timing errors, slurred words or prompt words leaking into the output. The
  reference clips (and the spoken consent) are therefore transcribed with Whisper large-v3-turbo. This runs once per
  voice, on the GPU when available. The per-take gate keeps the fast small.en model. On 249 VCTK clips in eight
  accents, turbo fixed 9 clips that small.en got wrong ("snake" → "stake", "position" → "possession") and erred on 3
  of its own, for a content WER of 0.8 % vs 0.9 %. On clean read speech both models are nearly perfect, so the
  difference is not significant (sign test p = 0.15). Turbo also runs 4× faster on the GPU (EVALUATION.md). The
  benchmarks use the corpora's ground-truth transcripts, so this does not appear in their numbers; it matters for the
  app, where nobody types transcripts.
* **Recording guidance.** One in-app recording becomes one prompt. The recorder therefore offers 8–10 s reading
  passages, mixing statements, questions and exclamations, and flags clips under 5 s, because very short prompts
  (VCTK, 2–3 s) gave a third of the multi-clip gain.
* **Consistency weighting and speaker-mismatch rejection.** Anchor quality combines SNR, duration, ASR confidence,
  clipping and the ECAPA cosine to the *leave-one-out centroid* of the other anchors. Weights are a softmax
  (temperature 0.5). A clip whose voice does not match the others (cosine < 0.3) is rejected, which prevents
  accidental (or deliberate) blending of two people into one voice *(tested)*.
* **Diversity ("phonetic spread").** Each anchor's *acoustic novelty* is the share of its own, self-centred spectral
  variation that the rank-8 PCA subspace of the other anchors does not capture: $1-\|X_kU^{(-k)}\|_F^2/\|X_k\|_F^2$.
  Self-centring means a different microphone (a mean offset) is not mistaken for diversity *(tested)*. When there are
  more qualified segments than anchor slots, selection ranks by quality + 0.5·novelty and first takes the best
  segment of every source clip. Novelty is reported per anchor ("Adds" in the UI), so users can see whether another
  speaking style would help.

## 6. Stage 1/7 — consent, verification, watermarking, disclosure

* **Consent (improvement).** Besides the versioned, hashed written statement, the speaker can read
  *"I, ⟨name⟩, confirm that this is my own voice and I consent to Mirage creating a synthetic copy of it."* Mirage
  transcribes it (WER ≤ 0.35 to the expected sentence, and the words *consent*, *voice* and *synthetic* must be present)
  and compares its ECAPA embedding with the cartridge centroid (cosine ≥ 0.45). The outcome, plus the recording's
  SHA-256 but not the audio, is stored in the HMAC-signed consent record (`self-attested` vs `spoken-verified`).
  This mirrors the recorded-consent practice of commercial personal-voice services. It is optional by default
  because people who have already lost their voice cannot record it, and mandatory with
  `safety.require_spoken_consent`. **Anti-spoofing:** a consent recording that carries a Mirage watermark is
  rejected as synthetic. A clone produced by *another* system (or by unwatermarked code) can still pass, so the
  check proves "the speaker's voice said these words", not liveness (see EVALUATION.md, spoken-consent test).

* **Gate (per chunk, not per utterance).** faster-whisper round-trip WER ≤ 0.20, ECAPA SIM ≥ 0.40 (chunks ≥ 1.5 s),
  median F0 inside the speaker range. A failing *chunk* is re-sampled with a new seed (≤2 retries) and the best
  candidate kept, which is cheaper than re-generating the whole utterance.
* **Best-of-N takes.** The gate passes almost every take, so retries alone never choose between voices. Yet two
  seeds of the same sentence can differ by several hundredths in speaker similarity. With `gate.candidates = N`, the
  engine always generates N takes of each chunk (seeds `base + 7919·chunk + 104729·take`) and keeps one by
  `select_best`. Passing takes come first. Takes more than `select_wer_tolerance` (0.05) above the lowest WER are
  dropped, because a garbled word is worse than a small timbre difference, and the tolerance keeps one misheard word
  in a long chunk from overriding a better voice match. Then a pitch inside the speaker's range comes first, and
  then the highest ECAPA similarity to the cartridge centroid. This is the same mechanism as reranking in
  TTS systems that sample several outputs and keep the best. Its value was measured with judges *independent*
  of the selection (WavLM similarity to a held-out recording). Three takes looked useful on the development
  speakers but did not replicate on the test speakers (WavLM −0.000 [−0.004, +0.003]; see EVALUATION.md). Best-of-N
  is therefore opt-in (`candidates`, default 1 in every preset).
* **Take budget (optional).** Under the full schedule a take costs K transformer passes per step. With
  `gate.take_budget = B`, a configuration that asks for N takes gives a voice with K anchors min(N, ⌊B/K⌋) takes.
  The budget never drops clips: on the development speakers, all five anchors with two takes beat the three
  highest-weight anchors with three takes at equal compute (WavLM 0.940 vs 0.936, ECAPA vs held-out 0.664 vs
  0.657). An explicit `candidates` in a request overrides the budget.
* **AudioSeal at 24 kHz.** AudioSeal ≥ 0.2 runs at 16 kHz only. Mirage computes the watermark residual on a 16 kHz copy
  and adds its band-limited upsampling to the 24 kHz output, then verifies detection and the 16-bit payload before
  release. On Windows (no Triton) AudioSeal's internal `torch.compile` is disabled.
* **Keyed fallback.** If AudioSeal is unavailable, a keyed spread-spectrum watermark modulates STFT magnitudes with
  secret ±1 patterns on 4-bin × 4-frame cells (wider than the Hann main lobe, longer than the 50 % overlap, so the
  pattern survives STFT re-synthesis); detection pools cells, applies the same 2-D high-pass to signal and template
  (matched filter), and searches 256 alignments *(tested: detects, survives trimming, rejects clean audio and foreign keys)*.
* **Disclosure.** RIFF `LIST/INFO` comment "AI-GENERATED SPEECH…", an `X-Mirage-Disclosure` HTTP header and a JSON
  provenance manifest (audio SHA-256, text hash, cartridge id, consent-record hash, watermark payload, parameters).

## 7. Privacy model (corrected claim)

The proposal promises "kilobyte-scale ephemeral speaker representations" with raw audio purged. F5-TTS, however,
*requires* the reference log-mel prompt for conditioning, and a log-mel prompt can be vocoded back into intelligible
speech. Mirage is therefore explicit:

* raw uploads are processed in memory and dropped after onboarding; nothing is written to disk;
* the cartridge keeps log-mel prompts (fp16: 938 frames × 100 bands × 2 B ≈ 190 KB per 10 s), transcripts, the
  subspace (~15 KB), pitch range and ECAPA centroid. A measured three-anchor cartridge (≈23 s of prompts) is 449 KB,
  i.e. **hundreds of kilobytes, not "kilobyte-scale"**, and it is **personal data**;
* cartridges are HMAC-signed (binding prompts to their consent record), Fernet-encrypted at rest when persisted,
  expire after 24 h by default, and are zeroised on deletion.

Only the subspace part (μ, U_r, spreads) is truly kilobyte-scale; on its own it cannot drive F5-TTS.

## 8. Proposal → implementation map

| Proposal item | Issue found | Mirage | Benefit |
|---|---|---|---|
| $h^{(n)}$ = encoder latents | F5-TTS has no encoder; latent space ≠ ODE state space | log-mel frames | projector well-defined on the state |
| steer $x_t$ | $x_t$ is mostly noise at small $t$ | steer $\hat x_1$, linear window statistics | consistent with the flow; meaningful at all $t$ |
| always-on $(I-P_\mathcal S)$ pull | erases phonetic detail; fights expressivity | minimal ellipsoid projection, zero inside | no-op on plausible audio; poster operator is a limit case |
| hand-set rank $r$ | arbitrary | Gavish–Donoho optimal threshold | data-driven, reproducible |
| $\eta\nabla L_{phys}$ incl. F0 | F0 not differentiable/reliable from blurry mel | tilt/band projections + F0 acceptance test | exact, tuning-free, robust |
| SNR-and-diversity weighted anchors, "phonetic spread" | ignores off-speaker / off-mic clips; diversity undefined | SNR + duration + ASR + clipping + LOO speaker consistency; mismatch rejection; acoustic-novelty-aware selection | robustness, safety, measurable diversity |
| consent checkbox | self-attestation only | optional spoken-consent verification (ASR words + ECAPA voice match), recorded in the signed consent record | aligns with recorded-consent practice |
| K× cost barycentre | slow on small GPUs | cyclic / stochastic schedules | 1× cost |
| "KB-scale cartridge" | mel prompts are invertible, ~MB-scale | signed, encrypted, TTL, zeroised; honest disclosure | truthful privacy claim |
| re-sample whole output on failure | wasteful | per-chunk gate and retries | lower latency |
| UTMOS via torch.hub | executes remote code | SQUIM-MOS (weights only) | supply-chain safety |
| single SIM judge (ECAPA) | gate and metric share a judge (Goodhart) | gate off during benchmarks; second verifier (WavLM-SV) and Whisper-large-v3-turbo as independent judges | unbiased evaluation |

## 9. Complexity

Per ODE step: `full` = K CFG passes (batch 2) over $L_k+G$ frames; `cyclic`/`stochastic` = 1 pass. The steering
operator is $O(JG d+Jdr)$ with $J\approx G/23$ windows — negligible next to the 336 M-parameter DiT. Subspace fitting is
one $d\times d$ eigendecomposition (≈0.1 s). Peak GPU memory for a 12 s utterance on an RTX 3050 Ti Laptop: ≈1 GB.

## 10. Known limitations

* The PoE argument is exact per time step; the induced endpoint distribution is an approximation for unequal-
  variance experts (as for every score-composition method without MCMC correction).
* The steering acts on the spectral envelope (timbre/LTAS); it does not model prosody explicitly — prosodic range
  comes from the anchors themselves through the barycentre.
* English-only text front-end; F5-TTS v1 weights are CC-BY-NC (non-commercial).
* The watermark proves provenance only for cooperative pipelines; it is not a defence against a determined attacker
  with access to the model.
