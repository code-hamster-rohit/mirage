# Benchmark results (16 speakers, 16 target utterances)

Mean [95% bootstrap CI]. SIM = cosine similarity (higher is better); WER lower is better.

| Config | SIM-ECAPA (ref) | SIM-ECAPA (GT) | SIM-WavLM (ref) | WER | SQUIM-MOS | RTF | passes |
|---|---|---|---|---|---|---|---|
| sw_lambda0 | 0.728 [0.691, 0.771] | 0.609 [0.554, 0.665] | 0.962 [0.952, 0.971] | 0.020 [0.000, 0.056] | 4.32 [4.21, 4.41] | 0.98 [0.81, 1.15] | 32 |
| sw_default | 0.728 [0.692, 0.771] | 0.611 [0.556, 0.665] | 0.962 [0.953, 0.971] | 0.020 [0.000, 0.056] | 4.31 [4.21, 4.41] | 1.01 [0.83, 1.18] | 32 |
| sw_lambda1 | 0.728 [0.691, 0.771] | 0.611 [0.557, 0.666] | 0.962 [0.952, 0.970] | 0.020 [0.000, 0.056] | 4.31 [4.20, 4.41] | 1.01 [0.83, 1.19] | 32 |
| sw_lambda1_rad0.5 | 0.726 [0.689, 0.769] | 0.609 [0.554, 0.664] | 0.960 [0.950, 0.969] | 0.020 [0.000, 0.056] | 4.29 [4.18, 4.39] | 1.01 [0.83, 1.19] | 32 |
| sw_lambda1_rad0.25 | 0.713 [0.674, 0.757] | 0.593 [0.537, 0.650] | 0.961 [0.952, 0.969] | 0.029 [0.000, 0.065] | 4.23 [4.10, 4.34] | 1.01 [0.83, 1.19] | 32 |
| sw_rank8 | 0.728 [0.690, 0.771] | 0.609 [0.553, 0.665] | 0.961 [0.952, 0.970] | 0.020 [0.000, 0.056] | 4.31 [4.21, 4.41] | 1.01 [0.83, 1.18] | 32 |
| sw_rank16 | 0.725 [0.687, 0.769] | 0.609 [0.552, 0.666] | 0.961 [0.951, 0.970] | 0.020 [0.000, 0.056] | 4.30 [4.20, 4.40] | 1.02 [0.83, 1.20] | 32 |

## Paired differences (candidate - baseline)

| Comparison | Metric | mean diff [95% CI] | win rate | Wilcoxon p |
|---|---|---|---|---|
| sw_default_vs_sw_lambda0 | sim_ecapa_ref | -0.0000 [-0.0036, +0.0037] | 0.50 | 0.98 |
| sw_default_vs_sw_lambda0 | sim_ecapa_gt | +0.0017 [-0.0026, +0.0068] | 0.44 | 0.9 |
| sw_default_vs_sw_lambda0 | sim_wavlm_ref | +0.0003 [-0.0013, +0.0022] | 0.50 | 0.821 |
| sw_default_vs_sw_lambda0 | sim_wavlm_gt | +0.0029 [+0.0000, +0.0063] | 0.56 | 0.211 |
| sw_default_vs_sw_lambda0 | wer | +0.0000 [+0.0000, +0.0000] | 0.00 | 1 |
| sw_default_vs_sw_lambda0 | squim_mos | -0.0040 [-0.0113, +0.0039] | 0.50 | 0.375 |
| sw_lambda1_vs_sw_lambda0 | sim_ecapa_ref | +0.0002 [-0.0037, +0.0045] | 0.50 | 0.86 |
| sw_lambda1_vs_sw_lambda0 | sim_ecapa_gt | +0.0025 [-0.0026, +0.0083] | 0.56 | 0.669 |
| sw_lambda1_vs_sw_lambda0 | sim_wavlm_ref | -0.0005 [-0.0022, +0.0015] | 0.31 | 0.211 |
| sw_lambda1_vs_sw_lambda0 | sim_wavlm_gt | +0.0020 [-0.0007, +0.0053] | 0.50 | 0.375 |
| sw_lambda1_vs_sw_lambda0 | wer | +0.0000 [+0.0000, +0.0000] | 0.00 | 1 |
| sw_lambda1_vs_sw_lambda0 | squim_mos | -0.0066 [-0.0166, +0.0036] | 0.38 | 0.211 |
| sw_lambda1_rad0.5_vs_sw_lambda0 | sim_ecapa_ref | -0.0019 [-0.0075, +0.0031] | 0.44 | 0.669 |
| sw_lambda1_rad0.5_vs_sw_lambda0 | sim_ecapa_gt | +0.0004 [-0.0055, +0.0062] | 0.50 | 0.94 |
| sw_lambda1_rad0.5_vs_sw_lambda0 | sim_wavlm_ref | -0.0018 [-0.0052, +0.0016] | 0.44 | 0.528 |
| sw_lambda1_rad0.5_vs_sw_lambda0 | sim_wavlm_gt | +0.0013 [-0.0029, +0.0053] | 0.56 | 0.562 |
| sw_lambda1_rad0.5_vs_sw_lambda0 | wer | +0.0000 [+0.0000, +0.0000] | 0.00 | 1 |
| sw_lambda1_rad0.5_vs_sw_lambda0 | squim_mos | -0.0300 [-0.0573, -0.0027] | 0.25 | 0.0214 |
| sw_lambda1_rad0.25_vs_sw_lambda0 | sim_ecapa_ref | -0.0156 [-0.0310, -0.0026] | 0.25 | 0.0214 |
| sw_lambda1_rad0.25_vs_sw_lambda0 | sim_ecapa_gt | -0.0160 [-0.0286, -0.0031] | 0.31 | 0.0386 |
| sw_lambda1_rad0.25_vs_sw_lambda0 | sim_wavlm_ref | -0.0008 [-0.0043, +0.0025] | 0.44 | 0.744 |
| sw_lambda1_rad0.25_vs_sw_lambda0 | sim_wavlm_gt | +0.0026 [-0.0025, +0.0075] | 0.62 | 0.298 |
| sw_lambda1_rad0.25_vs_sw_lambda0 | wer | +0.0089 [+0.0000, +0.0268] | 0.06 | 0.317 |
| sw_lambda1_rad0.25_vs_sw_lambda0 | squim_mos | -0.0870 [-0.1445, -0.0319] | 0.12 | 0.00629 |
| sw_rank8_vs_sw_lambda0 | sim_ecapa_ref | -0.0005 [-0.0045, +0.0031] | 0.50 | 0.98 |
| sw_rank8_vs_sw_lambda0 | sim_ecapa_gt | -0.0001 [-0.0036, +0.0038] | 0.38 | 0.464 |
| sw_rank8_vs_sw_lambda0 | sim_wavlm_ref | -0.0010 [-0.0028, +0.0010] | 0.31 | 0.117 |
| sw_rank8_vs_sw_lambda0 | sim_wavlm_gt | +0.0006 [-0.0014, +0.0028] | 0.62 | 0.744 |
| sw_rank8_vs_sw_lambda0 | wer | +0.0000 [+0.0000, +0.0000] | 0.00 | 1 |
| sw_rank8_vs_sw_lambda0 | squim_mos | -0.0020 [-0.0128, +0.0101] | 0.38 | 0.495 |
| sw_rank16_vs_sw_lambda0 | sim_ecapa_ref | -0.0030 [-0.0069, +0.0003] | 0.31 | 0.231 |
| sw_rank16_vs_sw_lambda0 | sim_ecapa_gt | +0.0001 [-0.0042, +0.0046] | 0.50 | 0.9 |
| sw_rank16_vs_sw_lambda0 | sim_wavlm_ref | -0.0009 [-0.0033, +0.0018] | 0.25 | 0.105 |
| sw_rank16_vs_sw_lambda0 | sim_wavlm_gt | +0.0019 [-0.0010, +0.0059] | 0.38 | 0.86 |
| sw_rank16_vs_sw_lambda0 | wer | +0.0000 [+0.0000, +0.0000] | 0.00 | 1 |
| sw_rank16_vs_sw_lambda0 | squim_mos | -0.0133 [-0.0280, -0.0024] | 0.38 | 0.0654 |
