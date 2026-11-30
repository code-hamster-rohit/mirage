# Speaking pace: the length formula vs real recordings (36 speakers, 1310 sentences)

Bias = exp(mean ln(formula / real speech time)) − 1 (negative = the formula allows less time than the speaker took). Error = mean |ln ratio| per sentence. Speakers weigh equally; 95% CIs bootstrap speakers; p = Wilcoxon over per-speaker error differences vs bytes.

| speakers | clips | unit | bias [95% CI] | error | Δ error vs bytes |
|---|---|---|---|---|---|
| dev (16) | 1 | bytes | -7.0% [-10.5%, -3.2%] | 12.2% | — |
| dev (16) | 1 | letters | -6.7% [-10.4%, -3.0%] | 12.4% | +0.2 pt [-0.7, +0.9], p = 0.43 |
| dev (16) | 1 | syllables | -5.9% [-11.6%, -1.0%] | 13.7% | +1.5 pt [-0.8, +4.3], p = 0.5 |
| dev (16) | 1 | words | -8.1% [-15.0%, -0.1%] | 20.2% | +8.0 pt [+4.6, +11.4], p = 0.00076 |
| dev (16) | 3 | bytes | -3.4% [-6.7%, -0.3%] | 10.6% | — |
| dev (16) | 3 | letters | -2.1% [-5.9%, +1.5%] | 11.6% | +1.0 pt [+0.3, +1.6], p = 0.025 |
| dev (16) | 3 | syllables | -0.9% [-5.5%, +3.5%] | 12.6% | +2.0 pt [+1.0, +3.2], p = 0.00076 |
| dev (16) | 3 | words | -1.2% [-6.5%, +4.1%] | 15.4% | +4.8 pt [+2.8, +6.8], p = 0.00043 |
| dev (16) | 5 | bytes | -2.4% [-4.7%, +0.0%] | 9.5% | — |
| dev (16) | 5 | letters | -0.8% [-3.3%, +1.9%] | 10.6% | +1.0 pt [+0.5, +1.6], p = 0.0034 |
| dev (16) | 5 | syllables | +0.3% [-3.0%, +3.5%] | 11.6% | +2.1 pt [+1.2, +3.0], p = 0.00043 |
| dev (16) | 5 | words | -1.5% [-6.1%, +3.8%] | 15.1% | +5.6 pt [+4.0, +7.1], p = 3.1e-05 |
| test (20) | 1 | bytes | -3.8% [-9.0%, +1.8%] | 13.5% | — |
| test (20) | 1 | letters | -1.7% [-7.3%, +4.6%] | 14.0% | +0.5 pt [-0.8, +1.9], p = 0.78 |
| test (20) | 1 | syllables | -1.5% [-8.0%, +6.3%] | 15.2% | +1.6 pt [-1.4, +5.3], p = 0.31 |
| test (20) | 1 | words | -4.1% [-11.8%, +5.7%] | 19.7% | +6.2 pt [+2.4, +10.8], p = 0.0056 |
| test (20) | 3 | bytes | -3.1% [-5.9%, -0.3%] | 9.7% | — |
| test (20) | 3 | letters | -1.7% [-4.7%, +1.3%] | 10.4% | +0.7 pt [+0.0, +1.4], p = 0.14 |
| test (20) | 3 | syllables | -0.3% [-3.9%, +3.3%] | 11.1% | +1.4 pt [+0.3, +2.8], p = 0.0056 |
| test (20) | 3 | words | +0.6% [-4.2%, +5.9%] | 13.8% | +4.1 pt [+2.3, +6.3], p = 0.00013 |
| test (20) | 5 | bytes | -4.2% [-7.0%, -1.7%] | 9.4% | — |
| test (20) | 5 | letters | -3.0% [-6.0%, -0.3%] | 10.1% | +0.6 pt [+0.1, +1.1], p = 0.04 |
| test (20) | 5 | syllables | -1.8% [-5.2%, +1.5%] | 10.9% | +1.5 pt [+0.4, +2.6], p = 0.021 |
| test (20) | 5 | words | -0.8% [-4.7%, +3.2%] | 12.8% | +3.4 pt [+2.2, +4.7], p = 1.9e-06 |
| all (36) | 1 | bytes | -5.3% [-8.6%, -1.7%] | 12.9% | — |
| all (36) | 1 | letters | -4.0% [-7.4%, -0.1%] | 13.3% | +0.4 pt [-0.4, +1.3], p = 0.51 |
| all (36) | 1 | syllables | -3.5% [-7.8%, +1.6%] | 14.5% | +1.6 pt [-0.4, +4.0], p = 0.2 |
| all (36) | 1 | words | -5.9% [-11.3%, +0.2%] | 19.9% | +7.0 pt [+4.3, +10.0], p = 6.7e-06 |
| all (36) | 3 | bytes | -3.3% [-5.4%, -1.1%] | 10.1% | — |
| all (36) | 3 | letters | -1.9% [-4.2%, +0.4%] | 10.9% | +0.8 pt [+0.3, +1.3], p = 0.0049 |
| all (36) | 3 | syllables | -0.6% [-3.4%, +2.2%] | 11.8% | +1.7 pt [+0.9, +2.6], p = 2.3e-05 |
| all (36) | 3 | words | -0.2% [-3.8%, +3.7%] | 14.5% | +4.4 pt [+3.0, +5.9], p = 9.4e-08 |
| all (36) | 5 | bytes | -3.4% [-5.2%, -1.6%] | 9.5% | — |
| all (36) | 5 | letters | -2.0% [-4.0%, -0.1%] | 10.3% | +0.8 pt [+0.4, +1.2], p = 0.00031 |
| all (36) | 5 | syllables | -0.9% [-3.2%, +1.5%] | 11.2% | +1.7 pt [+1.0, +2.5], p = 4.7e-05 |
| all (36) | 5 | words | -1.1% [-4.0%, +2.1%] | 13.8% | +4.4 pt [+3.4, +5.4], p = 2.9e-11 |

Error floor (each speaker's own average rate over all their other sentences): dev 8.8%, test 7.9%, all 8.3%.
Per-speaker bias with five clips ranges from -21.9% to +8.8%; 3% of speakers are beyond ±10%. Against the whole recording (its own leading and trailing silence included) the bias is -1.4%.
Formula vs the length the engine generated (dev, 32 takes): mean difference 0.45%, max 3.07%.
Formula vs the length the engine generated (test, 40 takes): mean difference 0.44%, max 2.74%.
