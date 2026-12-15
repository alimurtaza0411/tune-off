# SST-2 full grid, run before syncing to v1.0.0

**Not the official SST-2 results. Do not merge these CSVs into `results/`.**

All 528 trials (4 cells x 2 architectures x 66) ran on Dec 14-15, 2026 (UTC) on one GCP L4, from commit
`6d8c990`. That commit predates the `v1.0.0` code freeze, so the run differs from the frozen protocol:

| | This run (`6d8c990`) | `v1.0.0` |
|---|---|---|
| Learning-rate range | 1e-5 to **1e-2** | 1e-5 to **1e-1** |
| Runs per architecture, 2m | 66 | 22 |
| Runs per architecture, 8m | 66 | 54 |
| Epochs (25% / 100%) | 16 / 8 | 16 / 8 |
| `mamba-ssm` | 2.3.2.post1 | 2.3.1 |

The wider range changes the learning rate of every Sobol point, so these trials cannot be mixed with v1.0.0 trials.

## Best settings, mean of 5 seeds

| Cell | Mamba val | Transformer val | Mamba test | Transformer test |
|---|---|---|---|---|
| 2m, 25% | 0.863 | 0.857 | 0.776 | 0.773 |
| 8m, 25% | 0.865 | 0.859 | 0.789 | 0.781 |
| 2m, 100% | 0.930 | 0.923 | 0.817 | 0.808 |
| 8m, 100% | 0.930 | 0.925 | 0.821 | 0.818 |

- Every gap is below the project's 0.01 margin.
- During the search (Sobol + TPE), 66 of 224 Mamba trials diverged, against 7 of 224 for the Transformer.
- With default settings, all five 8m Mamba seeds diverged at both data sizes.
- Training times are not comparable: up to four jobs shared the GPU.

## Files

- `sst2-*.csv`: every trial, written by `mvt export` (passes `mvt validate` at `6d8c990`)
- `summarize.py`: reproduces the table above
- `HYPERPARAMETERS.md`, `hyperparameters.py`: how much each hyperparameter mattered
- `run.log`: VM log, including the failed first boots
- `gcp_startup.sh`: installed the code and ran the grid; `gcp_copy_results.sh`: copied the results off the VM

The raw per-trial JSON files are left out, as `CONTRIBUTING.md` requires. The CSVs hold the same fields.
