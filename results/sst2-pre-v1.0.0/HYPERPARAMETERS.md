# Which hyperparameters mattered on SST-2

**Preliminary: from the pre-v1.0.0 run described in [README.md](README.md), not the official results.**

Learning rate mattered far more than the other five combined. Dropout came second, clearly only for Mamba.

## Effect on accuracy

From the Sobol trials that converged (84 of 128 for Mamba, 124 of 128 for the Transformer), adjusted for learning
rate, model size and data size. "Points" are validation accuracy points.

| Hyperparameter | Mamba | Transformer |
|---|---|---|
| Learning rate | 80% of importance | 93% of importance |
| Dropout | highest quarter ~3 points below the lowest | ~1 point or less |
| Gradient clipping | off scored ~2-3 points lower (uncertain) | ~0.5 points |
| Batch size | no clear pattern | no clear pattern |
| Warmup | no clear effect | no clear effect |
| Weight decay | no clear effect | no clear effect |

Importance is the share of random-forest permutation importance among converged trials.

## Effect on divergence

| Learning rate | Mamba diverged | Transformer diverged |
|---|---|---|
| up to 3.2e-4 | 0/64 | 0/64 |
| 3.2e-4 to 1e-3 | 6/24 | 0/24 |
| 1e-3 to 3.2e-3 | 18/20 | 0/20 |
| 3.2e-3 to 1e-2 | 20/20 | 4/20 |

For Mamba above 3.2e-4:

- **Batch size:** 32 diverged in 15/16 trials, 64 in 11/16, 128 in 10/16 and 256 in 8/16.
- **Gradient clipping** did not prevent divergence: 8/16 with clipping off, 11/16 to 13/16 with it on.

## Best settings found

| Cell | Model | Learning rate | Dropout | Batch | Clipping | Warmup | Weight decay |
|---|---|---|---|---|---|---|---|
| 2m, 25% | Mamba | 2.7e-4 | 0.32 | 64 | 0.5 | 0.021 | 4.8e-3 |
| 2m, 25% | Transformer | 9.1e-4 | 0.04 | 128 | off | 0.023 | 2.9e-5 |
| 8m, 25% | Mamba | 1.8e-4 | 0.35 | 64 | 0.5 | 0.022 | 2.2e-3 |
| 8m, 25% | Transformer | 1.1e-3 | 0.34 | 32 | 0.25 | 0.005 | 6.7e-2 |
| 2m, 100% | Mamba | 9.3e-4 | 0.29 | 256 | 0.25 | 0.067 | 2.2e-5 |
| 2m, 100% | Transformer | 5.2e-4 | 0.13 | 256 | off | 0.082 | 2.7e-4 |
| 8m, 100% | Mamba | 2.9e-4 | 0.14 | 128 | off | 0.009 | 4.7e-5 |
| 8m, 100% | Transformer | 2.7e-4 | 0.10 | 256 | off | 0.099 | 8.8e-5 |

High dropout hurt Mamba on average, yet three of its four best settings use about 0.3.

## Limits

- There are only 32 distinct Sobol settings, repeated in all four cells, and all six hyperparameters vary at once.
  The learning-rate result is solid; treat the rest as hints.
- The learning rate stopped at 1e-2 here, while v1.0.0 goes up to 1e-1.

Reproduce with `python results/sst2-pre-v1.0.0/hyperparameters.py` (needs scikit-learn).
