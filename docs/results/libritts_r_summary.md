# Benchmark results (20 speakers, 40 target utterances)

Mean [95% bootstrap CI]. SIM = cosine similarity (higher is better); WER lower is better.

| Config | SIM-ECAPA (ref) | SIM-ECAPA (GT) | SIM-WavLM (ref) | WER | SQUIM-MOS | RTF | passes |
|---|---|---|---|---|---|---|---|
| A_1shot | 0.702 [0.674, 0.728] | 0.591 [0.555, 0.629] | 0.958 [0.947, 0.968] | 0.016 [0.004, 0.031] | 4.41 [4.30, 4.52] | 0.77 [0.70, 0.85] | 32 |
| B_concat | 0.765 [0.737, 0.789] | 0.647 [0.608, 0.685] | 0.972 [0.967, 0.976] | 0.026 [0.010, 0.045] | 4.33 [4.23, 4.44] | 1.54 [1.38, 1.71] | 34 |
| C_mean | 0.775 [0.751, 0.795] | 0.648 [0.609, 0.684] | 0.973 [0.968, 0.977] | 0.011 [0.003, 0.021] | 4.40 [4.30, 4.49] | 2.20 [2.02, 2.39] | 96 |
| D_msfs3 | 0.774 [0.750, 0.794] | 0.650 [0.612, 0.688] | 0.972 [0.967, 0.976] | 0.029 [0.011, 0.050] | 4.36 [4.27, 4.47] | 2.35 [2.15, 2.55] | 96 |
| D_msfs3_cyc | 0.764 [0.740, 0.787] | 0.639 [0.602, 0.677] | 0.971 [0.967, 0.975] | 0.017 [0.005, 0.032] | 4.25 [4.14, 4.36] | 0.89 [0.81, 0.98] | 32 |
| D_msfs5_cyc | 0.781 [0.754, 0.805] | 0.654 [0.614, 0.690] | 0.972 [0.968, 0.977] | 0.013 [0.005, 0.024] | 4.26 [4.16, 4.37] | 1.02 [0.92, 1.13] | 32 |
| abl_quality_nosteer | 0.772 [0.748, 0.794] | 0.649 [0.610, 0.688] | 0.972 [0.969, 0.976] | 0.026 [0.008, 0.046] | 4.39 [4.30, 4.49] | 2.13 [1.97, 2.31] | 96 |
| abl_frame_orthogonal | 0.737 [0.714, 0.758] | 0.619 [0.584, 0.653] | 0.973 [0.968, 0.977] | 0.016 [0.005, 0.031] | 4.26 [4.15, 4.38] | 2.15 [1.99, 2.33] | 96 |
| abl_frame_ellipsoid | 0.773 [0.748, 0.794] | 0.649 [0.611, 0.688] | 0.972 [0.968, 0.975] | 0.027 [0.010, 0.048] | 4.39 [4.29, 4.49] | 2.22 [2.04, 2.40] | 96 |

## Paired differences (candidate - baseline)

| Comparison | Metric | mean diff [95% CI] | win rate | Wilcoxon p |
|---|---|---|---|---|
| B_concat_vs_A_1shot | sim_ecapa_ref | +0.0633 [+0.0407, +0.0868] | 0.82 | 2.92e-06 |
| B_concat_vs_A_1shot | sim_ecapa_gt | +0.0567 [+0.0301, +0.0876] | 0.72 | 0.000132 |
| B_concat_vs_A_1shot | sim_wavlm_ref | +0.0136 [+0.0048, +0.0238] | 0.68 | 0.013 |
| B_concat_vs_A_1shot | sim_wavlm_gt | +0.0155 [+0.0053, +0.0270] | 0.68 | 0.00826 |
| B_concat_vs_A_1shot | wer | +0.0103 [-0.0020, +0.0268] | 0.12 | 0.173 |
| B_concat_vs_A_1shot | squim_mos | -0.0822 [-0.2050, +0.0403] | 0.35 | 0.0259 |
| C_mean_vs_A_1shot | sim_ecapa_ref | +0.0732 [+0.0555, +0.0921] | 0.95 | 2.7e-09 |
| C_mean_vs_A_1shot | sim_ecapa_gt | +0.0570 [+0.0359, +0.0805] | 0.85 | 1.69e-06 |
| C_mean_vs_A_1shot | sim_wavlm_ref | +0.0147 [+0.0072, +0.0238] | 0.78 | 0.000452 |
| C_mean_vs_A_1shot | sim_wavlm_gt | +0.0143 [+0.0059, +0.0239] | 0.78 | 0.000675 |
| C_mean_vs_A_1shot | wer | -0.0045 [-0.0187, +0.0063] | 0.05 | 0.461 |
| C_mean_vs_A_1shot | squim_mos | -0.0142 [-0.1270, +0.1071] | 0.47 | 0.39 |
| D_msfs3_vs_A_1shot | sim_ecapa_ref | +0.0719 [+0.0533, +0.0918] | 0.93 | 5.03e-09 |
| D_msfs3_vs_A_1shot | sim_ecapa_gt | +0.0590 [+0.0364, +0.0849] | 0.85 | 3.19e-06 |
| D_msfs3_vs_A_1shot | sim_wavlm_ref | +0.0139 [+0.0062, +0.0230] | 0.68 | 0.00206 |
| D_msfs3_vs_A_1shot | sim_wavlm_gt | +0.0154 [+0.0074, +0.0246] | 0.68 | 0.00168 |
| D_msfs3_vs_A_1shot | wer | +0.0135 [-0.0006, +0.0321] | 0.12 | 0.173 |
| D_msfs3_vs_A_1shot | squim_mos | -0.0449 [-0.1525, +0.0667] | 0.40 | 0.103 |
| D_msfs3_cyc_vs_A_1shot | sim_ecapa_ref | +0.0625 [+0.0423, +0.0840] | 0.80 | 1.63e-07 |
| D_msfs3_cyc_vs_A_1shot | sim_ecapa_gt | +0.0484 [+0.0270, +0.0727] | 0.80 | 5.08e-05 |
| D_msfs3_cyc_vs_A_1shot | sim_wavlm_ref | +0.0134 [+0.0049, +0.0234] | 0.65 | 0.0224 |
| D_msfs3_cyc_vs_A_1shot | sim_wavlm_gt | +0.0142 [+0.0063, +0.0236] | 0.65 | 0.0125 |
| D_msfs3_cyc_vs_A_1shot | wer | +0.0015 [-0.0047, +0.0087] | 0.05 | 1 |
| D_msfs3_cyc_vs_A_1shot | squim_mos | -0.1643 [-0.2700, -0.0532] | 0.25 | 0.000181 |
| D_msfs5_cyc_vs_A_1shot | sim_ecapa_ref | +0.0790 [+0.0598, +0.0979] | 0.90 | 1.16e-09 |
| D_msfs5_cyc_vs_A_1shot | sim_ecapa_gt | +0.0629 [+0.0381, +0.0916] | 0.80 | 2.1e-05 |
| D_msfs5_cyc_vs_A_1shot | sim_wavlm_ref | +0.0146 [+0.0058, +0.0247] | 0.65 | 0.0111 |
| D_msfs5_cyc_vs_A_1shot | sim_wavlm_gt | +0.0136 [+0.0033, +0.0256] | 0.65 | 0.031 |
| D_msfs5_cyc_vs_A_1shot | wer | -0.0024 [-0.0151, +0.0063] | 0.05 | 1 |
| D_msfs5_cyc_vs_A_1shot | squim_mos | -0.1486 [-0.2555, -0.0450] | 0.30 | 0.00057 |
| abl_quality_nosteer_vs_A_1shot | sim_ecapa_ref | +0.0708 [+0.0517, +0.0911] | 0.90 | 1.04e-08 |
| abl_quality_nosteer_vs_A_1shot | sim_ecapa_gt | +0.0582 [+0.0351, +0.0850] | 0.82 | 6.36e-06 |
| abl_quality_nosteer_vs_A_1shot | sim_wavlm_ref | +0.0146 [+0.0067, +0.0238] | 0.70 | 0.000994 |
| abl_quality_nosteer_vs_A_1shot | sim_wavlm_gt | +0.0154 [+0.0077, +0.0245] | 0.70 | 0.000755 |
| abl_quality_nosteer_vs_A_1shot | wer | +0.0099 [-0.0044, +0.0284] | 0.10 | 0.463 |
| abl_quality_nosteer_vs_A_1shot | squim_mos | -0.0163 [-0.1188, +0.0923] | 0.53 | 0.545 |
| abl_frame_orthogonal_vs_A_1shot | sim_ecapa_ref | +0.0355 [+0.0150, +0.0572] | 0.70 | 0.00168 |
| abl_frame_orthogonal_vs_A_1shot | sim_ecapa_gt | +0.0287 [+0.0036, +0.0578] | 0.62 | 0.0682 |
| abl_frame_orthogonal_vs_A_1shot | sim_wavlm_ref | +0.0150 [+0.0074, +0.0236] | 0.72 | 0.000248 |
| abl_frame_orthogonal_vs_A_1shot | sim_wavlm_gt | +0.0161 [+0.0080, +0.0256] | 0.75 | 0.000638 |
| abl_frame_orthogonal_vs_A_1shot | wer | +0.0005 [-0.0052, +0.0061] | 0.05 | 1 |
| abl_frame_orthogonal_vs_A_1shot | squim_mos | -0.1469 [-0.2633, -0.0240] | 0.17 | 1.55e-05 |
| abl_frame_ellipsoid_vs_A_1shot | sim_ecapa_ref | +0.0709 [+0.0514, +0.0912] | 0.90 | 7.84e-09 |
| abl_frame_ellipsoid_vs_A_1shot | sim_ecapa_gt | +0.0585 [+0.0355, +0.0848] | 0.82 | 4.93e-06 |
| abl_frame_ellipsoid_vs_A_1shot | sim_wavlm_ref | +0.0139 [+0.0063, +0.0228] | 0.72 | 0.000941 |
| abl_frame_ellipsoid_vs_A_1shot | sim_wavlm_gt | +0.0150 [+0.0074, +0.0238] | 0.70 | 0.00105 |
| abl_frame_ellipsoid_vs_A_1shot | wer | +0.0117 [-0.0021, +0.0298] | 0.10 | 0.225 |
| abl_frame_ellipsoid_vs_A_1shot | squim_mos | -0.0226 [-0.1258, +0.0856] | 0.50 | 0.32 |
| D_msfs3_vs_C_mean | sim_ecapa_ref | -0.0013 [-0.0081, +0.0055] | 0.55 | 0.765 |
| D_msfs3_vs_C_mean | sim_ecapa_gt | +0.0019 [-0.0066, +0.0102] | 0.53 | 0.519 |
| D_msfs3_vs_C_mean | sim_wavlm_ref | -0.0008 [-0.0035, +0.0024] | 0.42 | 0.206 |
| D_msfs3_vs_C_mean | sim_wavlm_gt | +0.0011 [-0.0020, +0.0042] | 0.50 | 0.581 |
| D_msfs3_vs_C_mean | wer | +0.0180 [+0.0016, +0.0391] | 0.12 | 0.0747 |
| D_msfs3_vs_C_mean | squim_mos | -0.0307 [-0.0938, +0.0287] | 0.55 | 0.413 |
| D_msfs3_vs_abl_quality_nosteer | sim_ecapa_ref | +0.0010 [-0.0007, +0.0028] | 0.57 | 0.334 |
| D_msfs3_vs_abl_quality_nosteer | sim_ecapa_gt | +0.0007 [-0.0009, +0.0024] | 0.47 | 0.931 |
| D_msfs3_vs_abl_quality_nosteer | sim_wavlm_ref | -0.0006 [-0.0021, +0.0004] | 0.53 | 0.837 |
| D_msfs3_vs_abl_quality_nosteer | sim_wavlm_gt | -0.0000 [-0.0010, +0.0010] | 0.30 | 0.368 |
| D_msfs3_vs_abl_quality_nosteer | wer | +0.0036 [+0.0000, +0.0089] | 0.05 | 0.157 |
| D_msfs3_vs_abl_quality_nosteer | squim_mos | -0.0286 [-0.0460, -0.0132] | 0.33 | 0.00186 |

## Long-paragraph identity stability (ECAPA, 3 s windows)

| Config | duration s | mean SIM | min SIM | first third | last third | slope /min | WER |
|---|---|---|---|---|---|---|---|
| A_1shot | 29.0 | 0.649 | 0.553 | 0.648 | 0.661 | +0.0511 | 0.000 |
| C_mean | 30.0 | 0.710 | 0.593 | 0.712 | 0.718 | +0.0185 | 0.000 |
| D_msfs3 | 29.7 | 0.705 | 0.582 | 0.702 | 0.716 | +0.0424 | 0.000 |
| D_msfs3_cyc | 29.7 | 0.691 | 0.554 | 0.682 | 0.706 | +0.0605 | 0.003 |

## Watermark robustness (audioseal, 48 marked / 68 clean; residual SNR 30.1 dB)

| Attack | AUC | TPR @ 1% FPR | TPR (default thr.) | FPR (default thr.) | bit accuracy |
|---|---|---|---|---|---|
| none | 1.0000 | 1.000 | 1.000 | 0.000 | 1.000 |
| noise_20db | 1.0000 | 1.000 | 0.000 | 0.000 | 0.889 |
| mp3_64k | 1.0000 | 1.000 | 1.000 | 0.000 | 0.891 |
| resample_16k | 1.0000 | 1.000 | 1.000 | 0.000 | 1.000 |
| lowpass_4k | 1.0000 | 1.000 | 1.000 | 0.000 | 0.996 |
| gain_-6db | 1.0000 | 1.000 | 1.000 | 0.000 | 1.000 |
| crop_middle_50pct | 0.9252 | 0.854 | 0.542 | 0.000 | 0.609 |
