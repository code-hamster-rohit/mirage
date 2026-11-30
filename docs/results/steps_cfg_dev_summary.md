# Sampler settings of the Quality preset (16 dev speakers, 32 targets)

ODE steps and guidance (CFG) strength, one take per target, paired against the Quality preset's 32 steps at CFG 2 (base `full3`; its takes are the first takes of the take-selection dev run, which the generator reproduces exactly). Bases: `full3_nfe64` = 64 steps at CFG 2; `full3_cfgX` = 32 steps at CFG X. The table below is the harness's standard output: "best of 1 / first take" means no selection, so the ECAPA-ref caveat does not apply. Decision rule and interpretation: [../EVALUATION.md](../EVALUATION.md), "ODE steps and guidance strength".


Reference: full3 / 1 / first take. Δ = candidate − reference, paired by target; 95% CI from a speaker-cluster bootstrap; p = Wilcoxon over per-speaker mean differences. ECAPA-ref is optimistic for gate-selected takes (the gate selects with ECAPA).

| base | best of | rule | cost × | WavLM-GT | Δ WavLM-GT | ECAPA-GT | Δ ECAPA-GT | ECAPA-ref | WER | Δ WER | SQUIM | Δ SQUIM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full3 | 1 | first take | 1.00 | 0.942 | — | 0.639 | — | 0.755 | 0.006 | — | 4.35 | — |
| full3_nfe64 | 1 | first take | 1.98 | 0.940 | -0.002 [-0.004, +0.000] p=0.074 | 0.641 | +0.003 [-0.003, +0.009] p=0.94 | 0.755 | 0.006 | +0.000 [+0.000, +0.000] | 4.35 | +0.01 [-0.01, +0.02] p=0.6 |
| full3_cfg1.5 | 1 | first take | 0.98 | 0.942 | -0.000 [-0.004, +0.003] p=0.98 | 0.630 | -0.009 [-0.014, -0.003] p=0.013 | 0.747 | 0.008 | +0.001 [+0.000, +0.003] p=0.32 | 4.35 | +0.00 [-0.04, +0.04] p=0.74 |
| full3_cfg2.5 | 1 | first take | 0.98 | 0.939 | -0.003 [-0.005, -0.000] p=0.051 | 0.642 | +0.003 [-0.001, +0.007] p=0.21 | 0.757 | 0.006 | +0.000 [+0.000, +0.000] | 4.34 | -0.00 [-0.02, +0.01] p=0.5 |
| full3_cfg3 | 1 | first take | 0.98 | 0.935 | -0.007 [-0.012, -0.003] p=0.0076 | 0.642 | +0.003 [-0.003, +0.010] p=0.43 | 0.759 | 0.006 | +0.000 [+0.000, +0.000] | 4.37 | +0.02 [-0.02, +0.06] p=0.23 |
