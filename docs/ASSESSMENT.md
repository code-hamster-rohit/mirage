# Mirage / MSFS — critical assessment

A candid rating of the project against **industry practice** (commercial voice-cloning services and leading open
models, as of late 2026) and against **academic standards** (a Master's project and a top-tier speech venue such as
Interspeech or ICASSP). Scores are out of 10. "Proposal" means the poster and project proposal as submitted;
"Mirage" means this implementation, including its corrections and its evaluation.

## Evidence the ratings rest on

Measured here; see [EVALUATION.md](EVALUATION.md):

* **The core idea works.** Multi-clip barycentric conditioning raises speaker similarity over 1-shot F5-TTS by
  +0.072 ECAPA (95% CI +0.053…+0.092, p = 5·10⁻⁹, 93% win rate) on 20 unseen speakers. The gain is corroborated
  by a second verifier and by held-out recordings, and WER and naturalness are statistically unchanged.
* **More clips at no extra cost.** Five clips on the cyclic schedule give the best similarity (0.781) at RTF ≈ 1.0
  on a 4 GB laptop GPU. They pay −0.15 SQUIM-MOS.
* **The "subspace" half of MSFS does not move the metrics.** Steering is neutral on clean read speech (ΔSIM
  +0.001, n.s.) at every λ and rank tried on disjoint speakers. Pulling harder toward the speaker centroid *hurts*
  (−0.016 SIM, −0.09 MOS), and no long-form drift occurs within 30 s for it to remove. The proposal's literal
  operator is harmful: it halves the gain and costs −0.15 MOS.
* **The effect depends on clip length.** On VCTK's 2–3 s accented clips the gain falls to +0.026 (p = 0.03).
* **Re-rolling takes does not reliably help.** Keeping the gate's best of three takes looked useful on 16
  development speakers (WavLM vs held-out +0.004, p = 0.07) but not on the 20 test speakers (−0.000 [−0.004,
  +0.003]). Pooled, the gain is +0.002 (n.s.) for 3.4× the compute, so best-of-N is opt-in. Five clips beat three
  again on the test speakers (ECAPA vs held-out +0.022, p = 0.007).
* **The sampler defaults are already the best tried.** Neither 64 ODE steps nor guidance of 1.5, 2.5 or 3 instead
  of 2 brought the clone closer to held-out speech on 16 speakers. CFG 3 made it less similar (WavLM −0.007,
  p = 0.008), and 64 steps doubled the time.
* **The clone's pace is close but slightly fast.** F5-TTS's length formula is the best of the four text units tried.
  With five clips it comes within 1.2 points of the error floor that people's own sentence-to-sentence variation
  sets. It allows 3% too little time, though, and the model opens with a short pause. The clone's speech therefore
  comes out 8% shorter than the speaker's reading of the same sentence. Allowing 0.5 s more brought it within 2% but
  cost WavLM similarity (−0.009, p = 0.04) on dev, so it stays opt-in.
* **Safety mechanisms work as specified.** The watermark reaches AUC 1.000 under noise, MP3, resampling, low-pass
  and gain changes, and 0.925 under heavy cropping. Spoken consent rejects wrong words, wrong voices and
  Mirage-made clones, but not clones from other tools.
* **The application works end to end.** The browser E2E test runs with zero console errors; 76 unit tests pass.

## 1. Against industry practice

| Dimension | Mirage today | What leading products do | Score |
|---|---|---|---|
| Voice similarity & naturalness | Inherits F5-TTS v1 zero-shot quality; multi-clip barycentre raises similarity over 1-shot (see evidence); clean read speech only | Highly expressive, robust clones from seconds to minutes of audio, emotion/style control, strong long-form prosody | **7** |
| Enrollment experience | 1–5 clips in any format or recorded in-browser with reading prompts; long recordings auto-split; auto-transcripts (editable); per-clip SNR/weight/novelty feedback | Similar guided flows, background-noise handling, instant previews | **7** |
| Latency & scale | Measured RTF 0.29 (Fast) / 0.61 (Balanced) / 1.77 (Quality, the default) for generation, 0.51 / 0.83 / 2.00 including verification, on a 4 GB laptop GPU; ~1 GB VRAM for synthesis, 2.4 GB for the whole app; no streaming; one GPU worker | Streaming with first audio in a few hundred ms; autoscaled fleets | **4** |
| Languages | English text front-end only (backbone also knows Mandarin) | Dozens of languages, cross-lingual cloning | **2** |
| Consent & identity | Versioned written consent + optional *spoken-consent verification* (ASR words + ECAPA voice match), speaker-mismatch rejection | Recorded consent verified against the cloned voice, identity/KYC checks, "no-go" voices of public figures | **6.5** |
| Provenance | AudioSeal watermark verified before release (survives MP3/resampling/low-pass in tests), RIFF + HTTP AI-disclosure, JSON manifest, standalone detector | Watermarks plus public AI-speech classifiers and abuse monitoring | **7.5** |
| Privacy & security | Raw audio never stored; signed, encrypted, expiring cartridges, zeroised on delete; optional API token; honest statement that prompts are invertible | Enterprise security programmes, audits, data-processing agreements | **6** |
| Engineering & operations | Modular package, 76 unit tests + browser E2E test, CLI/REST/web UI, YAML config, docs | Multi-tenant SaaS: auth/billing, monitoring, SLAs, CI/CD, containers | **5** |
| Commercial usability | MIT code, but **F5-TTS weights are CC-BY-NC** → non-commercial only | Commercially licensed models | **3** |

**Industry verdict: 5.5 / 10.** Mirage is a well-engineered, safety-conscious *research prototype*. It is
competitive with open-source voice-cloning demos and ahead of most of them on consent, provenance and privacy, but
it is not a commercial product. The gaps are languages, streaming latency, multi-tenant operations, anti-spoofing of
the consent recording (a voice clone made elsewhere could say the consent sentence), and the non-commercial backbone
licence.

## 2. Against academic standards

| Criterion | Proposal | Mirage | Notes |
|---|---|---|---|
| Problem & motivation | 8 | 8 | Multi-reference zero-shot TTS, long-form drift and consent are real, well-motivated problems. |
| Novelty | 6 | 6 | Velocity averaging over prompts is compositional guidance (product of experts), and mel-space speaker subspaces echo eigenvoices/LTAS. The new parts are their combination for multi-clip flow-matching TTS and, in Mirage, the endpoint-space *minimal ellipsoid correction*. Empirically the gain comes from the known part (the barycentre); the novel guardrail is principled but neutral on the metrics. |
| Technical soundness | 5 | 8 | The proposal mixes spaces (DiT latents vs. the mel ODE state), steers the *noisy* state $x_t$, assumes a differentiable F0 on a blurry mel, ignores the K× cost, and over-claims "kilobyte-scale" privacy. Mirage fixes each (METHOD.md §8) and proves/tests the key identities. |
| Theoretical grounding | 5 | 7.5 | Exact PoE identity for the barycentric velocity; KKT-derived minimal projection with the poster's operator as a limit case; Gavish–Donoho rank. No guarantee on the induced endpoint distribution for unequal-variance experts. |
| Empirical evidence | 1 | 7 | The poster has *no* results ("planned"). Mirage adds paired, speaker-disjoint benchmarks on two corpora (LibriTTS-R: 20 speakers × 9 configs; VCTK: 16 speakers, 8 accents), independent judges, bootstrap CIs and Wilcoxon tests. It also runs ablations, a λ/radius/rank sweep on disjoint speakers, a long-form drift test, watermark robustness, a spoken-consent test, a reference-ASR accuracy study, a sampler-settings check, a speaking-pace study against real recordings, and a dev/test take-selection study whose dev gain did not replicate. The headline gain replicates in direction on VCTK but shrinks by about 3× with 2–3 s clips. Still missing: human MOS/ABX, noisy and expressive references, other multi-reference systems as baselines. |
| Reproducibility | 3 | 9 | Code, seeds, configs, one-command benchmark, tests, pinned stack. |
| Ethics | 8 | 8.5 | Consent-first by design; watermark and disclosure enforced; honest privacy model. |
| Presentation | 7 | 7.5 | Clear, attractive poster. It over-claims ("achieves rapid plug-and-play synthesis", "zero word omissions"), and poster and proposal disagree (reference numbering; $L_{phys}(\hat x_1)$ vs $L_{phys}(x_t)$). |

**Academic verdict.**

* **As a Master's (M.Sc./M.Tech.) project: 8 / 10** with this implementation and evaluation. The proposal alone
  rates about 6 / 10: a good idea with unverified claims and several technical errors.
* **As a top-tier conference submission: about 5 / 10 today.** The contribution is real but incremental, and the
  experiments show that its distinctive half (subspace steering) is not what delivers the gain. Acceptance would need
  human listening tests (MOS + ABX with ≥ 20 raters), noisy, in-the-wild and expressive references, comparisons with
  other multi-reference strategies (latent/embedding averaging as in XTTS, multi-prompt CosyVoice/IndexTTS), and a
  sharper account of *when* the product of experts helps. The VCTK result suggests that clip length and the number
  of clips matter a great deal.

## 3. Highest-value next steps

1. **Human evaluation.** A MUSHRA/ABX study of A vs C vs D (similarity and naturalness), which is cheap with the existing harness.
2. **Broader data.** Noisy references (LibriTTS-R test-other or added noise), expressive and conversational clips,
   and longer accented clips than VCTK provides. Quality weighting and the SNR-gated front-end were built for these
   cases.
3. **Re-target or drop steering.** Tighter radii hurt and the default is neutral. Test the guardrail where it could
   matter: noisy or out-of-domain prompts and passages of several minutes. Otherwise present MSFS honestly as
   "barycentric multi-clip flow matching" with an optional guardrail.
4. **Anti-spoofing for spoken consent.** The watermark check already rejects Mirage-made clones. Add an AI-speech
   classifier for other tools' clones, and a randomised challenge word in the consent sentence.
5. **Streaming.** Chunk-wise generation with a distilled 4–8 step solver (EPSS/shortcut models) to reach sub-second
   first audio.
6. **Licensing.** Retrain or swap in a commercially licensed flow-matching backbone if deployment beyond research is
   intended.
