# Analysis summary

Scores: accuracy (SST-2), F1 (CoNLL), negative log-perplexity (WikiText-2); floored. Brackets: paired-bootstrap 95% CI. Failed trials dropped: 0.

## Trials per cell

| cell_id | arch | best | default | sobol | tpe |
|---|---|---|---|---|---|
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
| wikitext2-025-2m | 16 | 0.528 | 1 | 0.043 | 0 | None |
| wikitext2-025-8m | 32 | 0.125 | 0 | 0.047 | 0 | None |
| wikitext2-100-2m | 16 | 0.571 | 0 | -0.016 | 0 | None |
| wikitext2-100-8m | 32 | 0.162 | 0 | 0.022 | 0 | None |

## RQ2: robustness (share of Sobol trials within epsilon of the best)

| cell_id | mamba | transformer | transformer - mamba |
|---|---|---|---|
| wikitext2-025-2m | 0.125 [0.062, 0.312] | 0.062 [0.062, 0.250] | -0.062 [-0.188, 0.000] |
| wikitext2-025-8m | 0.094 [0.031, 0.219] | 0.031 [0.031, 0.156] | -0.062 [-0.156, 0.062] |
| wikitext2-100-2m | 0.125 [0.062, 0.312] | 0.188 [0.062, 0.375] | 0.062 [-0.125, 0.188] |
| wikitext2-100-8m | 0.094 [0.031, 0.250] | 0.031 [0.031, 0.188] | -0.062 [-0.188, 0.094] |

## RQ2: learning-rate importance (fANOVA main effect, not normalised)

| cell_id | mamba | transformer |
|---|---|---|
| wikitext2-025-2m | 0.699 [0.014, 0.909] | 0.565 [0.027, 0.756] |
| wikitext2-025-8m | 0.859 [0.439, 0.999] | 0.997 [0.902, 0.999] |
| wikitext2-100-2m | 0.803 [0.075, 0.949] | 0.502 [0.022, 0.758] |
| wikitext2-100-8m | 0.828 [0.437, 1.000] | 0.998 [0.933, 1.000] |

## C1 (sensitivity): supported where both CIs are above 0

| cell_id | robust_gap (T-M) | lr_imp_gap (M-T) | C1_supported |
|---|---|---|---|
| wikitext2-025-2m | -0.062 [-0.188, 0.000] | 0.134 [-0.122, 0.626] | False |
| wikitext2-025-8m | -0.062 [-0.156, 0.062] | -0.138 [-0.549, 0.018] | False |
| wikitext2-100-2m | 0.062 [-0.125, 0.188] | 0.301 [-0.073, 0.704] | False |
| wikitext2-100-8m | -0.062 [-0.188, 0.094] | -0.170 [-0.551, 0.018] | False |

## C2 (data scarcity): DGap(n) = Gap_100%(n) - Gap_25%(n), supported if every CI is above 0

| task | scale | C2_supported | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 |
|---|---|---|---|---|---|---|---|---|
| wikitext2 | 2m | False | 0.043 [-0.032, 0.169] | -0.004 [-0.083, 0.096] | -0.026 [-0.084, 0.041] | -0.043 [-0.092, 0.024] | -0.058 [-0.103, 0.025] |  |
| wikitext2 | 8m | False | 0.038 [-0.009, 0.110] | 0.028 [-0.021, 0.096] | 0.012 [-0.034, 0.076] | -0.006 [-0.057, 0.064] | -0.019 [-0.083, 0.063] | -0.025 [-0.096, 0.065] |

## E1 (model size, exploratory)

| task | fraction | n_sobol | quantity | change 2m -> 8m | direction |
|---|---|---|---|---|---|
| wikitext2 | 0.250 | 16 | robust_gap (T - M) | 0.000 [-0.188, 0.250] | 0 |
| wikitext2 | 0.250 | 16 | lr_importance_gap (M - T) | -0.083 [-0.662, 0.408] | 0 |
| wikitext2 | 1.000 | 16 | robust_gap (T - M) | -0.250 [-0.500, 0.062] | 0 |
| wikitext2 | 1.000 | 16 | lr_importance_gap (M - T) | -0.297 [-0.773, 0.423] | 0 |

## Final test performance (best and default replicates)

| cell_id | arch | best | default |
|---|---|---|---|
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
| wikitext2-025-2m | mamba | 13 | 0.538 | 1.000 |
| wikitext2-025-2m | transformer | 15 | 0.667 | 1.000 |
| wikitext2-025-8m | mamba | 24 | 0.500 | 0.875 |
| wikitext2-025-8m | transformer | 28 | 0.536 | 1.000 |
| wikitext2-100-2m | mamba | 14 | 0.714 | 1.000 |
| wikitext2-100-2m | transformer | 15 | 0.933 | 1.000 |
| wikitext2-100-8m | mamba | 25 | 0.720 | 1.000 |
| wikitext2-100-8m | transformer | 27 | 0.852 | 1.000 |

## Search-strategy check (8m: Sobol vs. Sobol + TPE)

| cell_id | arch | max_sobol | max_sobol_tpe | delta_tpe |
|---|---|---|---|---|
| wikitext2-025-8m | mamba | -5.330 | -5.330 | 0.000 |
| wikitext2-025-8m | transformer | -5.259 | -5.221 | 0.038 |
| wikitext2-025-8m | ranking | 1.000 | 1.000 | 1.000 |
| wikitext2-100-8m | mamba | -4.641 | -4.604 | 0.037 |
| wikitext2-100-8m | transformer | -4.597 | -4.560 | 0.037 |
| wikitext2-100-8m | ranking | 1.000 | 1.000 | 1.000 |
