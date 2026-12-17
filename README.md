# Is Mamba Harder to Tune?

Mamba and a LLaMA-style Transformer of the same size, given the same hyperparameter-tuning budget on three
NLP tasks.

COMS 4776 Neural Networks and Deep Learning, Columbia University, Fall 2026<br>
Alimurtaza Mustafa Merchant · Rajvardhan Patil · Pranav Prabhat Sinha

## What we found

- With one random hyperparameter setting, the Transformer scores higher in all 12 cells
  (task × data size × model size).
- Mamba's training diverges at lower learning rates than the Transformer's on every task, and every setting
  that broke the Transformer also broke Mamba.
- On SST-2 this makes Mamba less forgiving: it has fewer near-best settings (8–12 of 32, against 13–21), and
  the learning rate alone explains 85–99% of its score variance (19–51% for the Transformer). After about
  eight tries Mamba catches up.
- On CoNLL-2003 and WikiText-2 the settings that break Mamba are poor for both models anyway. Tuned, the
  Transformer scores higher on CoNLL-2003.
- Less training data did not favour Mamba.

All numbers, per cell, are in [`analysis/summary.md`](analysis/summary.md).

## The experiment

| | |
|---|---|
| Models | Mamba-1 and a LLaMA-style Transformer (rotary positions, SwiGLU, RMSNorm), with 2M or 8M non-embedding parameters (matched within 2%) |
| Tasks | SST-2 sentiment (accuracy), CoNLL-2003 named entities (entity F1), WikiText-2 language modeling (perplexity) |
| Training data | 25% or 100% of each training set |
| Cells | 3 tasks × 2 data sizes × 2 model sizes = 12 |

In each cell, both models train on the same 32 quasi-random (Sobol) hyperparameter settings with the same
random seeds, so the architecture is the only difference within each pair. Six hyperparameters are tuned:
learning rate, warmup, weight decay, dropout, batch size and gradient clipping. TPE then searches further,
and the best setting and a shared default are retrained with 3–5 seeds and scored on the test set. In total:
1,136 training runs and 178 GPU-hours.

From the Sobol runs we measure:

- **Best(n):** the score you can expect from the best of n random settings (Dodge et al., 2019).
- **Robustness:** the share of settings within a small margin of the model's own best.
- **Learning-rate importance:** the share of score variance that the learning rate explains on its own
  (fANOVA).

Confidence intervals come from a paired bootstrap over the settings.

## Repository

```
configs/        every experiment setting: grid, search space, models, tasks, the 32 Sobol settings
src/mvt/        the code: tasks, data, models, training, search, analysis
results/        one CSV per cell with every run, and commit-map.txt
analysis/       tables, summary.md and figures computed from results/
tests/          unit, contract and smoke tests (CPU); GPU and dataset tests are opt-in
notebooks/      a Colab launcher for GPU runs
requirements/   pinned GPU packages (mamba-ssm, causal-conv1d)
```

## Reproduce the analysis (CPU, no training)

```bash
pip install -e ".[dev,analysis]"
python -m mvt validate           # checks every results/*.csv against the setup it ran with
python -m mvt analyze --figures  # writes analysis/*.csv, analysis/summary.md and analysis/figures/
pytest                           # CPU test suite
```

Each result file records the commit it was run from, and the analysis reads that commit's settings.
`results/commit-map.txt` maps those commits to the current history (commit metadata was rewritten; the code
of every commit is unchanged).

## Re-run the experiments (GPU)

```bash
pip install -e ".[tasks]"
pip install packaging ninja wheel
pip install --no-build-isolation -r requirements/colab.txt   # Mamba CUDA kernels

export MVT_OWNER=<your name> MVT_RESULTS_ROOT=./runs
python -m mvt run --task sst2 --fraction 0.25 --scale 2m     # one cell, both models, all phases
python -m mvt export --task sst2                            # writes results/sst2-*.csv
```

`python -m mvt smoke` runs the whole pipeline on small synthetic tasks in about a minute on CPU. Runs can be
stopped and restarted; finished trials are skipped. Real runs refuse to start from a modified checkout, so
every result can be traced to an exact commit. On Colab, `notebooks/colab_runner.ipynb` runs the same steps.

## References

- Gu & Dao (2024). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. COLM.
- Okpekpe & Orvieto (2025). Revisiting Associative Recall in Modern Recurrent Models. arXiv:2508.19029.
- Dodge et al. (2019). Show Your Work: Improved Reporting of Experimental Results. EMNLP.
- Hutter, Hoos & Leyton-Brown (2014). An Efficient Approach for Assessing Hyperparameter Importance. ICML.
- Akiba et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD.
- Datasets: Socher et al. (2013), SST · Tjong Kim Sang & De Meulder (2003), CoNLL-2003 · Merity et al.
  (2017), WikiText.

## License

MIT
