# Opening-pause time of the Quality preset (16 dev speakers, 32 targets)

Extra time added to every chunk's length for the pause the model makes before its first word, one take per target, paired against the Quality preset with three clips (base `full3`, +0 s, which reproduces the reference of the sampler-settings check exactly). Bases: `full3_pause0.25` and `full3_pause0.5` = +0.25 s and +0.5 s (`msfs.opening_pause_sec`). The tables below are the harness's standard output: "best of 1 / first take" means no selection, so the ECAPA-ref caveat does not apply. Decision rule and interpretation: [../EVALUATION.md](../EVALUATION.md), "Speaking pace".

Reference: full3 / 1 / first take. Δ = candidate − reference, paired by target; 95% CI from a speaker-cluster bootstrap; p = Wilcoxon over per-speaker mean differences. ECAPA-ref is optimistic for gate-selected takes (the gate selects with ECAPA).

| base | best of | rule | cost × | WavLM-GT | Δ WavLM-GT | ECAPA-GT | Δ ECAPA-GT | ECAPA-ref | WER | Δ WER | SQUIM | Δ SQUIM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full3 | 1 | first take | 1.00 | 0.942 | — | 0.639 | — | 0.755 | 0.006 | — | 4.35 | — |
| full3_pause0.25 | 1 | first take | 1.02 | 0.934 | -0.008 [-0.015, -0.002] p=0.044 | 0.643 | +0.005 [-0.005, +0.014] p=0.14 | 0.757 | 0.017 | +0.011 [+0.000, +0.025] p=0.11 | 4.34 | -0.00 [-0.06, +0.05] p=0.94 |
| full3_pause0.5 | 1 | first take | 1.05 | 0.934 | -0.009 [-0.017, -0.002] p=0.039 | 0.653 | +0.014 [+0.004, +0.024] p=0.021 | 0.764 | 0.017 | +0.011 [+0.000, +0.025] p=0.11 | 4.30 | -0.05 [-0.12, +0.02] p=0.6 |

## Pace (speech time vs the held-out recording of the same sentence)

Speech time = voice-activity span with pauses capped at 0.4 s, plus 0.1 s at each edge, measured alike on takes and recordings. Ratio = exp(mean ln(take / recording)); below 1 = the clone speaks faster than the speaker. Pace error = mean |ln ratio| (in %). Opening pause = silence before the first word.

| base | best of | rule | speech ratio | Δ ln ratio | pace error % | Δ pace error | opening pause s | Δ opening pause | closing silence s |
|---|---|---|---|---|---|---|---|---|---|
| full3 | 1 | first take | 0.918 | — | 11.8 | — | 0.37 | — | 0.00 |
| full3_pause0.25 | 1 | first take | 0.946 | +0.029 [+0.017, +0.042] p=0.00043 | 9.4 | -0.024 [-0.038, -0.011] p=0.0027 | 0.46 | +0.10 [+0.06, +0.13] p=0.0014 | 0.00 |
| full3_pause0.5 | 1 | first take | 0.979 | +0.064 [+0.046, +0.083] p=3.1e-05 | 8.1 | -0.037 [-0.060, -0.016] p=0.0063 | 0.54 | +0.17 [+0.12, +0.22] p=0.0008 | 0.00 |
