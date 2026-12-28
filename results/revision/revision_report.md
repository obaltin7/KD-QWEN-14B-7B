# Revision run report

Generated: 2026-12-15T21:24:09Z · directory `results/revision`

These analyses are not pre-registered (exploratory). The report gives numbers only; it contains no statistical tests.

## Phases

| phase | steps | done | skipped (output exists) | failed / not run | time (min) |
|---|---|---|---|---|---|
| A | 13 | 13 | 0 | 0 | 45.0 |
| B | 30 | 30 | 0 | 0 | 268.4 |
| C | 16 | 16 | 0 | 0 | 171.2 |

### Steps

| phase | step | status | time (s) | UTC |
|---|---|---|---|---|
| A | rescore existing 0-shot outputs with flexible_v2 | done | 1 | 2026-12-14T11:33:25Z |
| A | A1 gsm8k val 0-shot S0 | done | 166 | 2026-12-14T11:36:11Z |
| A | A2 gsm8k test 0-shot chat template student_instruct | done | 211 | 2026-12-14T11:39:42Z |
| A | A2 gsm8k test 0-shot chat template teacher | done | 324 | 2026-12-14T11:45:06Z |
| A | A3 gsm8k test 0-shot S0 repeat 1 | done | 190 | 2026-12-14T11:48:16Z |
| A | A3 gsm8k test 0-shot S0 repeat 2 | done | 278 | 2026-12-14T11:52:54Z |
| A | A3 compare original vs repeat 1 | done | 1 | 2026-12-14T11:52:55Z |
| A | A3 compare original vs repeat 2 | done | 1 | 2026-12-14T11:52:56Z |
| A | A3 compare repeat 1 vs repeat 2 | done | 1 | 2026-12-14T11:52:57Z |
| A | A4 entropy student_instruct | done | 155 | 2026-12-14T11:55:32Z |
| A | A4 entropy teacher | done | 327 | 2026-12-14T12:00:59Z |
| A | A5 gsm-symbolic student_instruct | done | 281 | 2026-12-14T12:05:40Z |
| A | A5 gsm-symbolic teacher | done | 762 | 2026-12-14T12:18:22Z |
| B | train S1_seed42_rev | done | 1454 | 2026-12-14T12:42:47Z |
| B | gsm8k test 0-shot S1_seed42_rev | done | 340 | 2026-12-14T12:48:27Z |
| B | gsm8k test 4-shot S1_seed42_rev | done | 375 | 2026-12-14T12:54:42Z |
| B | gsm8k test 0-shot epoch-1 checkpoint (step 449) S1_seed42_rev | done | 297 | 2026-12-14T12:59:39Z |
| B | entropy S1_seed42_rev | done | 268 | 2026-12-14T13:04:07Z |
| B | gsm-symbolic S1_seed42_rev | done | 386 | 2026-12-14T13:10:33Z |
| B | general benchmarks S1_seed42_rev | done | 328 | 2026-12-14T13:16:01Z |
| B | train S2_seed42_rev | done | 2032 | 2026-12-14T13:49:53Z |
| B | gsm8k test 0-shot S2_seed42_rev | done | 356 | 2026-12-14T13:55:49Z |
| B | gsm8k test 4-shot S2_seed42_rev | done | 320 | 2026-12-14T14:01:10Z |
| B | gsm8k test 0-shot epoch-1 checkpoint (step 449) S2_seed42_rev | done | 308 | 2026-12-14T14:06:18Z |
| B | entropy S2_seed42_rev | done | 266 | 2026-12-14T14:10:44Z |
| B | gsm-symbolic S2_seed42_rev | done | 398 | 2026-12-14T14:17:22Z |
| B | general benchmarks S2_seed42_rev | done | 392 | 2026-12-14T14:23:54Z |
| B | gsm8k test 0-shot repeat S2_seed42_rev | done | 346 | 2026-12-14T14:29:40Z |
| B | compare S2_seed42_rev run vs repeat | done | 1 | 2026-12-14T14:29:41Z |
| B | train S1_seed1234_rev | done | 1411 | 2026-12-14T14:53:12Z |
| B | gsm8k test 0-shot S1_seed1234_rev | done | 550 | 2026-12-14T15:02:23Z |
| B | gsm8k test 4-shot S1_seed1234_rev | done | 336 | 2026-12-14T15:07:59Z |
| B | gsm8k test 0-shot epoch-1 checkpoint (step 449) S1_seed1234_rev | done | 347 | 2026-12-14T15:13:47Z |
| B | entropy S1_seed1234_rev | done | 350 | 2026-12-14T15:19:37Z |
| B | gsm-symbolic S1_seed1234_rev | done | 438 | 2026-12-14T15:26:55Z |
| B | general benchmarks S1_seed1234_rev | done | 444 | 2026-12-14T15:34:19Z |
| B | train S2_seed1234_rev | done | 2191 | 2026-12-14T16:10:50Z |
| B | gsm8k test 0-shot S2_seed1234_rev | done | 355 | 2026-12-14T16:16:46Z |
| B | gsm8k test 4-shot S2_seed1234_rev | done | 342 | 2026-12-14T16:22:28Z |
| B | gsm8k test 0-shot epoch-1 checkpoint (step 449) S2_seed1234_rev | done | 393 | 2026-12-14T16:29:01Z |
| B | entropy S2_seed1234_rev | done | 303 | 2026-12-14T16:34:04Z |
| B | gsm-symbolic S2_seed1234_rev | done | 413 | 2026-12-14T16:40:57Z |
| B | general benchmarks S2_seed1234_rev | done | 361 | 2026-12-14T16:46:58Z |
| C | train S1h_seed42_rev | done | 1542 | 2026-12-14T17:12:53Z |
| C | gsm8k test 0-shot S1h_seed42_rev | done | 336 | 2026-12-14T17:18:29Z |
| C | gsm8k test 4-shot S1h_seed42_rev | done | 338 | 2026-12-14T17:24:07Z |
| C | general benchmarks S1h_seed42_rev | done | 326 | 2026-12-14T17:29:33Z |
| C | train S1_seed42_lr5e-5_rev | done | 1472 | 2026-12-14T17:54:05Z |
| C | gsm8k test 0-shot S1_seed42_lr5e-5_rev | done | 336 | 2026-12-14T17:59:41Z |
| C | gsm8k test 4-shot S1_seed42_lr5e-5_rev | done | 463 | 2026-12-14T18:07:24Z |
| C | general benchmarks S1_seed42_lr5e-5_rev | done | 425 | 2026-12-14T18:14:29Z |
| C | train S1h_seed1234_rev | done | 1525 | 2026-12-14T18:39:54Z |
| C | gsm8k test 0-shot S1h_seed1234_rev | done | 310 | 2026-12-14T18:45:04Z |
| C | gsm8k test 4-shot S1h_seed1234_rev | done | 316 | 2026-12-14T18:50:20Z |
| C | general benchmarks S1h_seed1234_rev | done | 336 | 2026-12-14T18:55:56Z |
| C | train S1_seed1234_lr5e-5_rev | done | 1497 | 2026-12-14T19:20:53Z |
| C | gsm8k test 0-shot S1_seed1234_lr5e-5_rev | done | 337 | 2026-12-14T19:26:30Z |
| C | gsm8k test 4-shot S1_seed1234_lr5e-5_rev | done | 366 | 2026-12-14T19:32:36Z |
| C | general benchmarks S1_seed1234_lr5e-5_rev | done | 347 | 2026-12-14T19:38:23Z |

## GSM8K — S0 and T controls (A1–A3)

| output | split | chat template | n | strict % [95% Wilson] | flexible (pre-registered) % | flexible_v2 (exploratory) % | format error | truncated at 512 |
|---|---|---|---|---|---|---|---|---|
| student_instruct_0shot_chat | test | yes | 1319 | 0.00 [0.00, 0.29] | 84.15 [82.09, 86.03] | 85.97 [84.00, 87.74] | 1.0000 | 0.0182 |
| student_instruct_0shot_rep1 | test | no | 1319 | 0.00 [0.00, 0.29] | 77.26 [74.92, 79.44] | 79.15 [76.88, 81.26] | 0.9992 | 0.0591 |
| student_instruct_0shot_rep2 | test | no | 1319 | 0.00 [0.00, 0.29] | 77.26 [74.92, 79.44] | 79.15 [76.88, 81.26] | 0.9992 | 0.0591 |
| student_instruct_0shot_val | val | no | 300 | 0.00 [0.00, 1.26] | 83.00 [78.34, 86.83] | 84.67 [80.15, 88.30] | 1.0000 | 0.0633 |
| teacher_0shot_chat | test | yes | 1319 | 0.00 [0.00, 0.29] | 84.84 [82.80, 86.67] | 84.99 [82.96, 86.81] | 1.0000 | 0.0076 |

## GSM8K — trained models (B, C, D)

| run | evaluation | n | strict % [95% Wilson] | flexible (pre-registered) % | flexible_v2 (exploratory) % | format error | truncated at 512 |
|---|---|---|---|---|---|---|---|
| S1_seed1234_lr5e-5_rev | gsm8k_test_0shot | 1319 | 74.98 [72.57, 77.24] | 75.51 [73.12, 77.76] | 75.51 [73.12, 77.76] | 0.0061 | 0.0000 |
| S1_seed1234_lr5e-5_rev | gsm8k_test_4shot | 1319 | 76.80 [74.45, 79.00] | 76.88 [74.52, 79.07] | 76.88 [74.52, 79.07] | 0.0061 | 0.0030 |
| S1_seed1234_rev | gsm8k_test_0shot | 1319 | 75.06 [72.65, 77.32] | 75.66 [73.28, 77.90] | 75.66 [73.28, 77.90] | 0.0061 | 0.0000 |
| S1_seed1234_rev | gsm8k_test_0shot_epoch1 | 1319 | 77.03 [74.68, 79.22] | 77.41 [75.07, 79.58] | 77.41 [75.07, 79.58] | 0.0045 | 0.0000 |
| S1_seed1234_rev | gsm8k_test_4shot | 1319 | 76.04 [73.67, 78.27] | 76.72 [74.37, 78.93] | 76.72 [74.37, 78.93] | 0.0281 | 0.0159 |
| S1_seed42_lr5e-5_rev | gsm8k_test_0shot | 1319 | 74.98 [72.57, 77.24] | 75.21 [72.81, 77.46] | 75.21 [72.81, 77.46] | 0.0038 | 0.0000 |
| S1_seed42_lr5e-5_rev | gsm8k_test_4shot | 1319 | 77.26 [74.92, 79.44] | 77.33 [74.99, 79.51] | 77.33 [74.99, 79.51] | 0.0106 | 0.0030 |
| S1_seed42_rev | gsm8k_test_0shot | 1319 | 76.35 [73.98, 78.56] | 76.88 [74.52, 79.07] | 76.88 [74.52, 79.07] | 0.0053 | 0.0000 |
| S1_seed42_rev | gsm8k_test_0shot_epoch1 | 1319 | 77.56 [75.23, 79.73] | 77.79 [75.46, 79.95] | 77.79 [75.46, 79.95] | 0.0038 | 0.0008 |
| S1_seed42_rev | gsm8k_test_4shot | 1319 | 75.59 [73.20, 77.83] | 75.59 [73.20, 77.83] | 75.59 [73.20, 77.83] | 0.0099 | 0.0030 |
| S1h_seed1234_rev | gsm8k_test_0shot | 1319 | 75.13 [72.73, 77.39] | 75.66 [73.28, 77.90] | 75.66 [73.28, 77.90] | 0.0053 | 0.0000 |
| S1h_seed1234_rev | gsm8k_test_4shot | 1319 | 74.75 [72.34, 77.02] | 75.21 [72.81, 77.46] | 75.21 [72.81, 77.46] | 0.0159 | 0.0015 |
| S1h_seed42_rev | gsm8k_test_0shot | 1319 | 76.57 [74.21, 78.78] | 76.80 [74.45, 79.00] | 76.80 [74.45, 79.00] | 0.0030 | 0.0000 |
| S1h_seed42_rev | gsm8k_test_4shot | 1319 | 76.35 [73.98, 78.56] | 76.42 [74.06, 78.63] | 76.42 [74.06, 78.63] | 0.0083 | 0.0000 |
| S2_seed1234_rev | gsm8k_test_0shot | 1319 | 35.03 [32.50, 37.64] | 83.02 [80.90, 84.95] | 83.02 [80.90, 84.95] | 0.5557 | 0.0015 |
| S2_seed1234_rev | gsm8k_test_0shot_epoch1 | 1319 | 37.45 [34.88, 40.10] | 82.11 [79.95, 84.08] | 82.18 [80.03, 84.15] | 0.5163 | 0.0015 |
| S2_seed1234_rev | gsm8k_test_4shot | 1319 | 81.65 [79.47, 83.65] | 82.71 [80.58, 84.66] | 82.87 [80.74, 84.80] | 0.0311 | 0.0205 |
| S2_seed42_rev | gsm8k_test_0shot | 1319 | 33.51 [31.01, 36.10] | 83.02 [80.90, 84.95] | 83.02 [80.90, 84.95] | 0.5732 | 0.0045 |
| S2_seed42_rev | gsm8k_test_0shot_epoch1 | 1319 | 40.56 [37.94, 43.23] | 83.93 [81.85, 85.81] | 83.93 [81.85, 85.81] | 0.5080 | 0.0023 |
| S2_seed42_rev | gsm8k_test_0shot_rep1 | 1319 | 33.59 [31.09, 36.18] | 82.94 [80.82, 84.88] | 83.02 [80.90, 84.95] | 0.5716 | 0.0023 |
| S2_seed42_rev | gsm8k_test_4shot | 1319 | 80.67 [78.45, 82.71] | 81.20 [79.00, 83.21] | 81.20 [79.00, 83.21] | 0.0296 | 0.0258 |

## New runs vs. original runs (same configuration and seed)

| new run | evaluation | strict new % | strict original % | difference (points) | flexible new % | flexible original % | difference (points) |
|---|---|---|---|---|---|---|---|
| S1_seed1234_rev | gsm8k_test_0shot | 75.06 | 75.82 | -0.76 | 75.66 | 76.35 | -0.68 |
| S1_seed1234_rev | gsm8k_test_4shot | 76.04 | 75.74 | +0.30 | 76.72 | 76.65 | +0.08 |
| S1_seed42_rev | gsm8k_test_0shot | 76.35 | 76.88 | -0.53 | 76.88 | 77.33 | -0.45 |
| S1_seed42_rev | gsm8k_test_4shot | 75.59 | 76.50 | -0.91 | 75.59 | 76.50 | -0.91 |
| S2_seed1234_rev | gsm8k_test_0shot | 35.03 | 35.48 | -0.45 | 83.02 | 83.09 | -0.08 |
| S2_seed1234_rev | gsm8k_test_4shot | 81.65 | 81.58 | +0.08 | 82.71 | 82.56 | +0.15 |
| S2_seed42_rev | gsm8k_test_0shot | 33.51 | 34.34 | -0.83 | 83.02 | 83.02 | +0.00 |
| S2_seed42_rev | gsm8k_test_4shot | 80.67 | 80.44 | +0.23 | 81.20 | 80.82 | +0.38 |

| new run (general benchmarks) | MMLU new / original | HellaSwag new / original | ARC-C new / original | WikiText-2 PPL new / original |
|---|---|---|---|---|
| student_instruct_S1_seed1234_rev | 0.7000 / 0.7000 | 0.7970 / 0.7970 | 0.5341 / 0.5341 | 6.3830 / 6.3830 |
| student_instruct_S1_seed42_rev | 0.7000 / 0.7000 | 0.8030 / 0.8030 | 0.5230 / 0.5230 | 6.3798 / 6.3798 |
| student_instruct_S2_seed1234_rev | 0.7140 / 0.7140 | 0.7940 / 0.7940 | 0.5674 / 0.5674 | 6.6738 / 6.6738 |
| student_instruct_S2_seed42_rev | 0.7080 / 0.7080 | 0.7950 / 0.7950 | 0.5631 / 0.5631 | 6.6667 / 6.6667 |

## Agreement of repeated evaluations

| comparison (a − b) | rule | n | correct/wrong agreement | prediction agreement | identical text | accuracy difference (points) |
|---|---|---|---|---|---|---|
| S0_original_vs_rep1 | strict | 1319 | 1.0000 | 0.9992 | 0.5019 | +0.00 |
| S0_original_vs_rep1 | flexible | 1319 | 0.9249 | 0.8757 | 0.5019 | -0.38 |
| S0_original_vs_rep2 | strict | 1319 | 1.0000 | 0.9992 | 0.5019 | +0.00 |
| S0_original_vs_rep2 | flexible | 1319 | 0.9249 | 0.8757 | 0.5019 | -0.38 |
| S0_rep1_vs_rep2 | strict | 1319 | 1.0000 | 1.0000 | 1.0000 | +0.00 |
| S0_rep1_vs_rep2 | flexible | 1319 | 1.0000 | 1.0000 | 1.0000 | +0.00 |
| S0_rep1_vs_rep2 | flexible_v2 | 1319 | 1.0000 | 1.0000 | 1.0000 | +0.00 |
| S2_seed42_rev_run_vs_rep1 | strict | 1319 | 0.9280 | 0.9030 | 0.6702 | -0.08 |
| S2_seed42_rev_run_vs_rep1 | flexible | 1319 | 0.9735 | 0.9568 | 0.6702 | +0.08 |
| S2_seed42_rev_run_vs_rep1 | flexible_v2 | 1319 | 0.9727 | 0.9560 | 0.6702 | +0.00 |

## Entropy (nats, τ = 1, V′ = 151,665, fp32)

| model | WikiText-2 entropy | WikiText-2 NLL | WikiText-2 PPL | PPL (results/general) | GSM8K entropy | GSM8K NLL | GSM8K tokens |
|---|---|---|---|---|---|---|---|
| S1_seed1234_rev | 1.7258 | 1.8536 | 6.3830 | – | 0.3791 | 0.6124 | 122666 |
| S1_seed42_rev | 1.7336 | 1.8531 | 6.3798 | – | 0.3792 | 0.6141 | 122666 |
| S2_seed1234_rev | 1.4883 | 1.8982 | 6.6738 | – | 0.3071 | 0.6175 | 122666 |
| S2_seed42_rev | 1.4883 | 1.8971 | 6.6667 | – | 0.3081 | 0.6173 | 122666 |
| student_instruct | 1.6277 | 1.8731 | 6.5084 | 6.5084 | 0.2443 | 1.4993 | 122666 |
| teacher | 1.4977 | 1.6044 | 4.9750 | 4.9750 | 0.2947 | 1.2821 | 122666 |

## GSM-Symbolic (apple/GSM-Symbolic, main)

| model | n | strict % [95% Wilson] | flexible (pre-registered) % | flexible_v2 (exploratory) % | format error | truncated at 512 | instance sets: mean ± SD (flexible) | (flexible_v2) |
|---|---|---|---|---|---|---|---|---|
| S1_seed1234_rev | 5000 | 71.52 [70.25, 72.75] | 71.70 [70.44, 72.93] | 71.70 [70.44, 72.93] | 0.0030 | 0.0004 | 71.70 ± 3.18 | 71.70 ± 3.18 |
| S1_seed42_rev | 5000 | 72.14 [70.88, 73.37] | 72.28 [71.02, 73.50] | 72.28 [71.02, 73.50] | 0.0026 | 0.0004 | 72.28 ± 2.77 | 72.28 ± 2.77 |
| S2_seed1234_rev | 5000 | 38.52 [37.18, 39.88] | 78.16 [76.99, 79.28] | 78.36 [77.20, 79.48] | 0.4940 | 0.0022 | 78.16 ± 3.25 | 78.36 ± 3.25 |
| S2_seed42_rev | 5000 | 36.68 [35.35, 38.03] | 77.22 [76.04, 78.36] | 77.28 [76.10, 78.42] | 0.5022 | 0.0026 | 77.22 ± 2.79 | 77.28 ± 2.75 |
| student_instruct | 5000 | 0.02 [0.00, 0.11] | 69.98 [68.69, 71.23] | 72.00 [70.74, 73.23] | 0.9998 | 0.0620 | 69.98 ± 3.28 | 72.00 ± 3.14 |
| teacher | 5000 | 0.00 [0.00, 0.08] | 81.54 [80.44, 82.59] | 85.62 [84.62, 86.57] | 1.0000 | 0.5066 | 81.54 ± 3.08 | 85.62 ± 2.67 |

## General benchmarks

| model | MMLU acc | HellaSwag acc_norm | ARC-C acc_norm | WikiText-2 PPL |
|---|---|---|---|---|
| student_instruct_S1_seed1234_lr5e-5_rev | 0.7040 | 0.8000 | 0.5486 | 6.3878 |
| student_instruct_S1_seed1234_rev | 0.7000 | 0.7970 | 0.5341 | 6.3830 |
| student_instruct_S1_seed42_lr5e-5_rev | 0.7050 | 0.7990 | 0.5495 | 6.3870 |
| student_instruct_S1_seed42_rev | 0.7000 | 0.8030 | 0.5230 | 6.3798 |
| student_instruct_S1h_seed1234_rev | 0.6980 | 0.8000 | 0.5367 | 6.3835 |
| student_instruct_S1h_seed42_rev | 0.7010 | 0.7980 | 0.5384 | 6.3802 |
| student_instruct_S2_seed1234_rev | 0.7140 | 0.7940 | 0.5674 | 6.6738 |
| student_instruct_S2_seed42_rev | 0.7080 | 0.7950 | 0.5631 | 6.6667 |

## Training summary

| run | steps | completed | lr | final loss | final CE | time (min) |
|---|---|---|---|---|---|---|
| S1_seed1234_lr5e-5_rev | 898/898 | True | 5e-05 | 0.1001 | 0.1001 | 22.9 |
| S1_seed1234_rev | 898/898 | True | 0.0001 | 0.0768 | 0.0768 | 22.1 |
| S1_seed42_lr5e-5_rev | 898/898 | True | 5e-05 | 0.1049 | 0.1049 | 23.0 |
| S1_seed42_rev | 898/898 | True | 0.0001 | 0.0807 | 0.0807 | 21.9 |
| S1h_seed1234_rev | 898/898 | True | 0.0001 | 0.0409 | 0.0817 | 23.3 |
| S1h_seed42_rev | 898/898 | True | 0.0001 | 0.0432 | 0.0864 | 23.3 |
| S2_seed1234_rev | 898/898 | True | 0.0001 | 0.5645 | 0.2423 | 31.8 |
| S2_seed42_rev | 898/898 | True | 0.0001 | 0.5914 | 0.2590 | 30.8 |

## Earlier 0-shot outputs re-scored with flexible_v2

| file | n | flexible % | flexible_v2 % | difference (points) | changed predictions | wrong→correct | correct→wrong |
|---|---|---|---|---|---|---|---|
| results/day1/eval/student_base_0shot_vllm.jsonl | 1319 | 80.74 | 80.74 | +0.00 | 0 | 0 | 0 |
| results/day1/eval/student_instruct_0shot_vllm.jsonl | 1319 | 76.88 | 78.77 | +1.90 | 32 | 25 | 0 |
| results/day1/eval/teacher_0shot_vllm.jsonl | 1319 | 87.41 | 90.30 | +2.88 | 40 | 38 | 0 |
| results/train/S1_seed1234/gsm8k_test_0shot.jsonl | 1319 | 76.35 | 76.35 | +0.00 | 0 | 0 | 0 |
| results/train/S1_seed42/gsm8k_test_0shot.jsonl | 1319 | 77.33 | 77.33 | +0.00 | 0 | 0 | 0 |
| results/train/S2_seed1234/gsm8k_test_0shot.jsonl | 1319 | 83.09 | 83.09 | +0.00 | 1 | 0 | 0 |
| results/train/S2_seed42/gsm8k_test_0shot.jsonl | 1319 | 83.02 | 83.02 | +0.00 | 1 | 0 | 0 |
| results/train/S3_seed1234/gsm8k_test_0shot.jsonl | 1319 | 82.41 | 82.41 | +0.00 | 0 | 0 | 0 |
| results/train/S3_seed42/gsm8k_test_0shot.jsonl | 1319 | 82.03 | 82.03 | +0.00 | 0 | 0 | 0 |

