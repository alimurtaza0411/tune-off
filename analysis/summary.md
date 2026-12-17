# Analysis summary

Scores: accuracy (SST-2), F1 (CoNLL), negative log-perplexity (WikiText-2); floored. Brackets: paired-bootstrap 95% CI. Failed trials dropped: 0.

## Setup of each task

Each task's cells are analysed with the learning-rate range and run counts of the commit that produced them. Comparisons across cells (C2, E1, transfer) use only cells with the same learning-rate range.

| task | commit | cells | learning_rate | runs per arch (sobol/tpe/best/default) | other config differences |
|---|---|---|---|---|---|
| conll2003 | 7644ee5 | 4 | 1e-05 to 0.1 | 2m: 16/0/3/3; 8m: 32/16/3/3 | none |
| sst2 | 7cf552d | 4 | 1e-05 to 0.01 | 2m: 32/24/5/5; 8m: 32/24/5/5 | none |
| wikitext2 | 7644ee5 | 4 | 1e-05 to 0.1 | 2m: 16/0/3/3; 8m: 32/16/3/3 | none |

## Trials per cell

| cell_id | arch | best | default | sobol | tpe |
|---|---|---|---|---|---|
| conll2003-025-2m | mamba | 3 | 3 | 16 | 0 |
| conll2003-025-2m | transformer | 3 | 3 | 16 | 0 |
| conll2003-025-8m | mamba | 3 | 3 | 32 | 16 |
| conll2003-025-8m | transformer | 3 | 3 | 32 | 16 |
| conll2003-100-2m | mamba | 3 | 3 | 16 | 0 |
| conll2003-100-2m | transformer | 3 | 3 | 16 | 0 |
| conll2003-100-8m | mamba | 3 | 3 | 32 | 16 |
| conll2003-100-8m | transformer | 3 | 3 | 32 | 16 |
| sst2-025-2m | mamba | 5 | 5 | 32 | 24 |
| sst2-025-2m | transformer | 5 | 5 | 32 | 24 |
| sst2-025-8m | mamba | 5 | 5 | 32 | 24 |
| sst2-025-8m | transformer | 5 | 5 | 32 | 24 |
| sst2-100-2m | mamba | 5 | 5 | 32 | 24 |
| sst2-100-2m | transformer | 5 | 5 | 32 | 24 |
| sst2-100-8m | mamba | 5 | 5 | 32 | 24 |
| sst2-100-8m | transformer | 5 | 5 | 32 | 24 |
| wikitext2-025-2m | mamba | 3 | 3 | 16 | 0 |
| wikitext2-025-2m | transformer | 3 | 3 | 16 | 0 |
| wikitext2-025-8m | mamba | 3 | 3 | 32 | 16 |
| wikitext2-025-8m | transformer | 3 | 3 | 32 | 16 |
| wikitext2-100-2m | mamba | 3 | 3 | 16 | 0 |
| wikitext2-100-2m | transformer | 3 | 3 | 16 | 0 |
| wikitext2-100-8m | mamba | 3 | 3 | 32 | 16 |
| wikitext2-100-8m | transformer | 3 | 3 | 32 | 16 |

## RQ1: who leads at tuning budget n (Gap = Transformer - Mamba)

| cell_id | n_sobol | gap_n1 | sign_n1 | gap_nmax | sign_nmax | flip_budget |
|---|---|---|---|---|---|---|
| conll2003-025-2m | 16 | 0.114 | 1 | 0.020 | 1 |  |
| conll2003-025-8m | 32 | 0.140 | 1 | 0.042 | 1 |  |
| conll2003-100-2m | 16 | 0.148 | 1 | 0.003 | 0 |  |
| conll2003-100-8m | 32 | 0.178 | 1 | 0.014 | 0 |  |
| sst2-025-2m | 32 | 0.104 | 1 | -0.008 | -1 | 8.000 |
| sst2-025-8m | 32 | 0.110 | 1 | -0.004 | -1 | 12.000 |
| sst2-100-2m | 32 | 0.141 | 1 | -0.011 | -1 | 8.000 |
| sst2-100-8m | 32 | 0.126 | 1 | -0.009 | -1 | 8.000 |
| wikitext2-025-2m | 16 | 0.528 | 1 | 0.043 | 0 |  |
| wikitext2-025-8m | 32 | 0.125 | 0 | 0.047 | 0 |  |
| wikitext2-100-2m | 16 | 0.571 | 0 | -0.016 | 0 |  |
| wikitext2-100-8m | 32 | 0.162 | 0 | 0.022 | 0 |  |

## RQ2: robustness (share of Sobol trials within epsilon of the best)

| cell_id | mamba | transformer | transformer - mamba |
|---|---|---|---|
| conll2003-025-2m | 0.062 [0.062, 0.250] | 0.062 [0.062, 0.312] | 0.000 [-0.125, 0.125] |
| conll2003-025-8m | 0.062 [0.031, 0.188] | 0.094 [0.031, 0.219] | 0.031 [-0.062, 0.156] |
| conll2003-100-2m | 0.125 [0.062, 0.312] | 0.062 [0.062, 0.312] | -0.062 [-0.250, 0.188] |
| conll2003-100-8m | 0.031 [0.031, 0.188] | 0.031 [0.031, 0.281] | 0.000 [-0.125, 0.219] |
| sst2-025-2m | 0.281 [0.156, 0.469] | 0.656 [0.500, 0.812] | 0.375 [0.188, 0.531] |
| sst2-025-8m | 0.375 [0.219, 0.562] | 0.562 [0.406, 0.750] | 0.188 [0.000, 0.406] |
| sst2-100-2m | 0.250 [0.125, 0.406] | 0.406 [0.281, 0.625] | 0.156 [0.000, 0.344] |
| sst2-100-8m | 0.344 [0.188, 0.500] | 0.562 [0.406, 0.750] | 0.219 [0.062, 0.406] |
| wikitext2-025-2m | 0.125 [0.062, 0.312] | 0.062 [0.062, 0.250] | -0.062 [-0.188, 0.000] |
| wikitext2-025-8m | 0.094 [0.031, 0.219] | 0.031 [0.031, 0.156] | -0.062 [-0.156, 0.062] |
| wikitext2-100-2m | 0.125 [0.062, 0.312] | 0.188 [0.062, 0.375] | 0.062 [-0.125, 0.188] |
| wikitext2-100-8m | 0.094 [0.031, 0.250] | 0.031 [0.031, 0.188] | -0.062 [-0.188, 0.094] |

## RQ2: learning-rate importance (fANOVA main effect, not normalised)

| cell_id | mamba | transformer |
|---|---|---|
| conll2003-025-2m | 0.904 [0.511, 0.978] | 0.912 [0.258, 0.947] |
| conll2003-025-8m | 0.996 [0.982, 0.999] | 0.994 [0.933, 0.997] |
| conll2003-100-2m | 0.944 [0.452, 0.981] | 0.932 [0.374, 0.967] |
| conll2003-100-8m | 0.812 [0.478, 1.000] | 0.999 [0.939, 0.999] |
| sst2-025-2m | 0.995 [0.924, 1.000] | 0.513 [0.287, 0.763] |
| sst2-025-8m | 0.976 [0.788, 1.000] | 0.378 [0.106, 0.945] |
| sst2-100-2m | 0.851 [0.442, 0.999] | 0.186 [0.109, 0.469] |
| sst2-100-8m | 0.966 [0.766, 1.000] | 0.355 [0.060, 0.927] |
| wikitext2-025-2m | 0.699 [0.014, 0.909] | 0.565 [0.027, 0.756] |
| wikitext2-025-8m | 0.859 [0.439, 0.999] | 0.997 [0.902, 0.999] |
| wikitext2-100-2m | 0.803 [0.075, 0.949] | 0.502 [0.022, 0.758] |
| wikitext2-100-8m | 0.828 [0.437, 1.000] | 0.998 [0.933, 1.000] |

## C1 (sensitivity): supported where both CIs are above 0

| cell_id | robust_gap (T-M) | lr_imp_gap (M-T) | C1_supported |
|---|---|---|---|
| conll2003-025-2m | 0.000 [-0.125, 0.125] | -0.009 [-0.217, 0.546] | False |
| conll2003-025-8m | 0.031 [-0.062, 0.156] | 0.002 [-0.005, 0.064] | False |
| conll2003-100-2m | -0.062 [-0.250, 0.188] | 0.012 [-0.314, 0.441] | False |
| conll2003-100-8m | 0.000 [-0.125, 0.219] | -0.186 [-0.516, 0.030] | False |
| sst2-025-2m | 0.375 [0.188, 0.531] | 0.482 [0.188, 0.702] | True |
| sst2-025-8m | 0.188 [0.000, 0.406] | 0.598 [0.049, 0.875] | False |
| sst2-100-2m | 0.156 [0.000, 0.344] | 0.665 [0.183, 0.854] | False |
| sst2-100-8m | 0.219 [0.062, 0.406] | 0.611 [0.059, 0.919] | True |
| wikitext2-025-2m | -0.062 [-0.188, 0.000] | 0.134 [-0.122, 0.626] | False |
| wikitext2-025-8m | -0.062 [-0.156, 0.062] | -0.138 [-0.549, 0.018] | False |
| wikitext2-100-2m | 0.062 [-0.125, 0.188] | 0.301 [-0.073, 0.704] | False |
| wikitext2-100-8m | -0.062 [-0.188, 0.094] | -0.170 [-0.551, 0.018] | False |

## C2 (data scarcity): DGap(n) = Gap_100%(n) - Gap_25%(n), supported if every CI is above 0

| task | scale | C2_supported | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 |
|---|---|---|---|---|---|---|---|---|
| conll2003 | 2m | False | 0.035 [-0.011, 0.088] | 0.013 [-0.026, 0.070] | -0.017 [-0.044, 0.032] | -0.023 [-0.054, 0.005] | -0.018 [-0.059, 0.007] |  |
| conll2003 | 8m | False | 0.037 [-0.029, 0.107] | 0.019 [-0.044, 0.093] | -0.012 [-0.048, 0.041] | -0.027 [-0.047, -0.001] | -0.030 [-0.051, -0.011] | -0.027 [-0.052, -0.008] |
| sst2 | 2m | False | 0.037 [0.007, 0.079] | 0.017 [-0.004, 0.056] | 0.001 [-0.006, 0.022] | -0.003 [-0.006, 0.002] | -0.003 [-0.006, -0.001] | -0.003 [-0.005, -0.001] |
| sst2 | 8m | False | 0.016 [0.006, 0.027] | 0.003 [-0.003, 0.013] | -0.005 [-0.008, -0.001] | -0.006 [-0.009, -0.004] | -0.006 [-0.009, -0.004] | -0.005 [-0.008, -0.004] |
| wikitext2 | 2m | False | 0.043 [-0.032, 0.169] | -0.004 [-0.083, 0.096] | -0.026 [-0.084, 0.041] | -0.043 [-0.092, 0.024] | -0.058 [-0.103, 0.025] |  |
| wikitext2 | 8m | False | 0.038 [-0.009, 0.110] | 0.028 [-0.021, 0.096] | 0.012 [-0.034, 0.076] | -0.006 [-0.057, 0.064] | -0.019 [-0.083, 0.063] | -0.025 [-0.096, 0.065] |

## E1 (model size, exploratory)

| task | fraction | n_sobol | quantity | change 2m -> 8m | direction |
|---|---|---|---|---|---|
| conll2003 | 0.250 | 16 | robust_gap (T - M) | 0.062 [-0.125, 0.250] | 0 |
| conll2003 | 0.250 | 16 | lr_importance_gap (M - T) | 0.030 [-0.283, 0.262] | 0 |
| conll2003 | 1.000 | 16 | robust_gap (T - M) | 0.000 [-0.312, 0.312] | 0 |
| conll2003 | 1.000 | 16 | lr_importance_gap (M - T) | -0.236 [-0.563, 0.248] | 0 |
| sst2 | 0.250 | 32 | robust_gap (T - M) | -0.188 [-0.375, 0.062] | 0 |
| sst2 | 0.250 | 32 | lr_importance_gap (M - T) | 0.116 [-0.490, 0.436] | 0 |
| sst2 | 1.000 | 32 | robust_gap (T - M) | 0.062 [-0.062, 0.219] | 0 |
| sst2 | 1.000 | 32 | lr_importance_gap (M - T) | -0.054 [-0.655, 0.593] | 0 |
| wikitext2 | 0.250 | 16 | robust_gap (T - M) | 0.000 [-0.188, 0.250] | 0 |
| wikitext2 | 0.250 | 16 | lr_importance_gap (M - T) | -0.083 [-0.662, 0.408] | 0 |
| wikitext2 | 1.000 | 16 | robust_gap (T - M) | -0.250 [-0.500, 0.062] | 0 |
| wikitext2 | 1.000 | 16 | lr_importance_gap (M - T) | -0.297 [-0.773, 0.423] | 0 |

## Final test performance (best and default replicates)

| cell_id | arch | best | default |
|---|---|---|---|
| conll2003-025-2m | mamba | 0.559 ± 0.013 (n=3) | 0.522 ± 0.006 (n=3) |
| conll2003-025-2m | transformer | 0.592 ± 0.019 (n=3) | 0.562 ± 0.023 (n=3) |
| conll2003-025-8m | mamba | 0.565 ± 0.022 (n=3) | 0.532 ± 0.033 (n=3) |
| conll2003-025-8m | transformer | 0.624 ± 0.008 (n=3) | 0.526 ± 0.004 (n=3) |
| conll2003-100-2m | mamba | 0.691 ± 0.006 (n=3) | 0.685 ± 0.024 (n=3) |
| conll2003-100-2m | transformer | 0.719 ± 0.027 (n=3) | 0.684 ± 0.037 (n=3) |
| conll2003-100-8m | mamba | 0.704 ± 0.049 (n=3) | 0.695 ± 0.027 (n=3) |
| conll2003-100-8m | transformer | 0.740 ± 0.019 (n=3) | 0.655 ± 0.025 (n=3) |
| sst2-025-2m | mamba | 0.775 ± 0.015 (n=5) | 0.725 ± 0.126 (n=5) |
| sst2-025-2m | transformer | 0.773 ± 0.007 (n=5) | 0.783 ± 0.006 (n=5) |
| sst2-025-8m | mamba | 0.789 ± 0.006 (n=5) | 0.500 ± 0.000 (n=5) |
| sst2-025-8m | transformer | 0.781 ± 0.013 (n=5) | 0.770 ± 0.004 (n=5) |
| sst2-100-2m | mamba | 0.817 ± 0.014 (n=5) | 0.803 ± 0.004 (n=5) |
| sst2-100-2m | transformer | 0.808 ± 0.009 (n=5) | 0.805 ± 0.006 (n=5) |
| sst2-100-8m | mamba | 0.821 ± 0.009 (n=5) | 0.500 ± 0.000 (n=5) |
| sst2-100-8m | transformer | 0.818 ± 0.004 (n=5) | 0.796 ± 0.011 (n=5) |
| wikitext2-025-2m | mamba | -5.262 ± 0.003 (n=3) | -5.380 ± 0.006 (n=3) |
| wikitext2-025-2m | transformer | -5.200 ± 0.008 (n=3) | -5.240 ± 0.011 (n=3) |
| wikitext2-025-8m | mamba | -5.259 ± 0.007 (n=3) | -5.308 ± 0.006 (n=3) |
| wikitext2-025-8m | transformer | -5.132 ± 0.007 (n=3) | -5.230 ± 0.009 (n=3) |
| wikitext2-100-2m | mamba | -4.594 ± 0.008 (n=3) | -4.697 ± 0.004 (n=3) |
| wikitext2-100-2m | transformer | -4.626 ± 0.014 (n=3) | -4.668 ± 0.002 (n=3) |
| wikitext2-100-8m | mamba | -4.560 ± 0.006 (n=3) | -4.640 ± 0.006 (n=3) |
| wikitext2-100-8m | transformer | -4.520 ± 0.006 (n=3) | -4.558 ± 0.005 (n=3) |

## Tunability

| cell_id | arch | n_pairs | tune (best - default) |
|---|---|---|---|
| conll2003-025-2m | mamba | 3 | 0.037 [0.019, 0.057] |
| conll2003-025-2m | transformer | 3 | 0.030 [-0.013, 0.064] |
| conll2003-025-8m | mamba | 3 | 0.033 [0.014, 0.045] |
| conll2003-025-8m | transformer | 3 | 0.098 [0.086, 0.104] |
| conll2003-100-2m | mamba | 3 | 0.006 [-0.025, 0.036] |
| conll2003-100-2m | transformer | 3 | 0.035 [-0.003, 0.062] |
| conll2003-100-8m | mamba | 3 | 0.008 [-0.032, 0.038] |
| conll2003-100-8m | transformer | 3 | 0.085 [0.046, 0.132] |
| sst2-025-2m | mamba | 5 | 0.051 [-0.015, 0.162] |
| sst2-025-2m | transformer | 5 | -0.010 [-0.017, -0.003] |
| sst2-025-8m | mamba | 5 | 0.289 [0.284, 0.293] |
| sst2-025-8m | transformer | 5 | 0.011 [0.002, 0.022] |
| sst2-100-2m | mamba | 5 | 0.015 [0.003, 0.024] |
| sst2-100-2m | transformer | 5 | 0.002 [-0.006, 0.014] |
| sst2-100-8m | mamba | 5 | 0.321 [0.314, 0.328] |
| sst2-100-8m | transformer | 5 | 0.021 [0.013, 0.029] |
| wikitext2-025-2m | mamba | 3 | 0.118 [0.109, 0.126] |
| wikitext2-025-2m | transformer | 3 | 0.041 [0.031, 0.050] |
| wikitext2-025-8m | mamba | 3 | 0.049 [0.034, 0.058] |
| wikitext2-025-8m | transformer | 3 | 0.097 [0.093, 0.100] |
| wikitext2-100-2m | mamba | 3 | 0.103 [0.093, 0.108] |
| wikitext2-100-2m | transformer | 3 | 0.042 [0.028, 0.059] |
| wikitext2-100-8m | mamba | 3 | 0.081 [0.076, 0.085] |
| wikitext2-100-8m | transformer | 3 | 0.038 [0.030, 0.048] |

## Training-length adequacy (Sobol trials)

| cell_id | arch | n | still_improving | median_position |
|---|---|---|---|---|
| conll2003-025-2m | mamba | 12 | 0.250 | 0.875 |
| conll2003-025-2m | transformer | 16 | 0.125 | 0.650 |
| conll2003-025-8m | mamba | 22 | 0.182 | 0.700 |
| conll2003-025-8m | transformer | 27 | 0.259 | 0.900 |
| conll2003-100-2m | mamba | 12 | 0.333 | 0.600 |
| conll2003-100-2m | transformer | 15 | 0.200 | 0.650 |
| conll2003-100-8m | mamba | 21 | 0.238 | 0.700 |
| conll2003-100-8m | transformer | 27 | 0.074 | 0.850 |
| sst2-025-2m | mamba | 29 | 0.276 | 0.850 |
| sst2-025-2m | transformer | 32 | 0.219 | 0.800 |
| sst2-025-8m | mamba | 26 | 0.154 | 0.750 |
| sst2-025-8m | transformer | 32 | 0.125 | 0.725 |
| sst2-100-2m | mamba | 28 | 0.321 | 0.900 |
| sst2-100-2m | transformer | 32 | 0.438 | 0.950 |
| sst2-100-8m | mamba | 25 | 0.400 | 0.900 |
| sst2-100-8m | transformer | 32 | 0.375 | 0.950 |
| wikitext2-025-2m | mamba | 13 | 0.538 | 1.000 |
| wikitext2-025-2m | transformer | 15 | 0.667 | 1.000 |
| wikitext2-025-8m | mamba | 24 | 0.500 | 0.875 |
| wikitext2-025-8m | transformer | 28 | 0.536 | 1.000 |
| wikitext2-100-2m | mamba | 14 | 0.714 | 1.000 |
| wikitext2-100-2m | transformer | 15 | 0.933 | 1.000 |
| wikitext2-100-8m | mamba | 25 | 0.720 | 1.000 |
| wikitext2-100-8m | transformer | 27 | 0.852 | 1.000 |

## Search-strategy check (cells with a TPE phase: Sobol vs. Sobol + TPE)

| cell_id | arch | max_sobol | max_sobol_tpe | delta_tpe |
|---|---|---|---|---|
| conll2003-025-8m | mamba | 0.667 | 0.686 | 0.019 |
| conll2003-025-8m | transformer | 0.707 | 0.729 | 0.022 |
| conll2003-025-8m | ranking | 1.000 | 1.000 | 1.000 |
| conll2003-100-8m | mamba | 0.827 | 0.835 | 0.008 |
| conll2003-100-8m | transformer | 0.843 | 0.843 | 0.000 |
| conll2003-100-8m | ranking | 1.000 | 1.000 | 1.000 |
| sst2-025-2m | mamba | 0.867 | 0.867 | 0.000 |
| sst2-025-2m | transformer | 0.859 | 0.862 | 0.003 |
| sst2-025-2m | ranking | -1.000 | -1.000 | 1.000 |
| sst2-025-8m | mamba | 0.865 | 0.868 | 0.003 |
| sst2-025-8m | transformer | 0.861 | 0.863 | 0.002 |
| sst2-025-8m | ranking | -1.000 | -1.000 | 1.000 |
| sst2-100-2m | mamba | 0.934 | 0.934 | 0.000 |
| sst2-100-2m | transformer | 0.923 | 0.927 | 0.004 |
| sst2-100-2m | ranking | -1.000 | -1.000 | 1.000 |
| sst2-100-8m | mamba | 0.931 | 0.933 | 0.002 |
| sst2-100-8m | transformer | 0.923 | 0.929 | 0.007 |
| sst2-100-8m | ranking | -1.000 | -1.000 | 1.000 |
| wikitext2-025-8m | mamba | -5.330 | -5.330 | 0.000 |
| wikitext2-025-8m | transformer | -5.259 | -5.221 | 0.038 |
| wikitext2-025-8m | ranking | 1.000 | 1.000 | 1.000 |
| wikitext2-100-8m | mamba | -4.641 | -4.604 | 0.037 |
| wikitext2-100-8m | transformer | -4.597 | -4.560 | 0.037 |
| wikitext2-100-8m | ranking | 1.000 | 1.000 | 1.000 |
