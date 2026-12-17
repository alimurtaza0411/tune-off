"""Analysis metrics: the reference vectors from the README, and an end-to-end synthetic grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mvt.analysis.metrics import (
    boot_expected_best,
    bootstrap_indices,
    budgets,
    expected_best,
    flip_budget,
    robustness,
)
from mvt.analysis.summary import analyze
from mvt.core.config import load_search_space, load_task_config
from mvt.search.sobol import load_table
from mvt.search.space import SearchSpace


def test_reference_vectors():
    scores = [90, 70, 85, 80]  # order must not matter
    np.testing.assert_allclose(expected_best(scores, [1, 2, 4]), [81.25, 85.3125, 88.06640625])
    assert robustness(scores, 6) == 0.5


def test_expected_best_shape():
    s = np.random.default_rng(0).normal(size=32)
    best = expected_best(s)
    assert len(best) == 32
    assert best[0] == pytest.approx(s.mean())
    assert np.all(np.diff(best) > 0) and best[-1] < s.max()


def test_bootstrap_rows_match_direct_formula():
    s = np.random.default_rng(1).normal(size=16)
    idx = bootstrap_indices(16, n_boot=5, seed=0)
    boot = boot_expected_best(s, idx, [1, 4, 16])
    for row, b in zip(idx, boot):
        np.testing.assert_allclose(b, expected_best(s[row], [1, 4, 16]))
    np.testing.assert_array_equal(idx, bootstrap_indices(16, n_boot=5, seed=0))  # seeded


@pytest.mark.parametrize(
    "lo, hi, expected",
    [
        ([0.1, 0.0, -0.2, -0.3], [0.3, 0.2, -0.1, -0.1], 3),  # + then - : flips at n = 3
        ([-0.3, -0.1, 0.1], [-0.1, 0.1, 0.2], 3),  # - , unclear, + : flips at n = 3
        ([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], None),  # always +
        ([-0.1, -0.2, -0.1], [0.1, 0.1, 0.2], None),  # never significant
    ],
)
def test_flip_budget(lo, hi, expected):
    assert flip_budget(list(range(1, len(lo) + 1)), lo, hi) == expected


def test_budgets():
    assert budgets(16, powers_of_two=True) == [1, 2, 4, 8, 16]
    assert budgets(32, powers_of_two=True)[-1] == 32
    assert budgets(12, powers_of_two=True) == [1, 2, 4, 8]
    assert budgets(3) == [1, 2, 3]


def _score(lr: float, base: float, width: float, rng: np.random.Generator) -> float:
    dist = abs(np.log10(lr) + 3.5)
    return float(base - 0.3 * (dist / width) ** 2 + rng.normal(0, 0.002))


def _row(
    key: dict, phase: str, index: int, params: dict, score: float, rng: np.random.Generator, **extra
) -> dict:
    total = 1000
    return {
        **key,
        "task": "wikitext2",
        "phase": phase,
        "index": index,
        "status": "ok",
        "score": score,
        "floor": -4.95,
        "epsilon": 0.01,
        "test_score": score - 0.01,
        "best_step": int(total * rng.choice([0.5, 1.0])),
        "total_steps": total,
        "wall_time_s": 60.0,
        "mamba_impl": "cuda",
        **{f"hp_{k}": v for k, v in params.items()},
        **extra,
    }


def synthetic_grid() -> pd.DataFrame:
    """wikitext2 at both fractions and scales, scores on a -log-perplexity scale. Mamba's score
    hinges on the learning rate, the Transformer's barely does; Mamba gains more from extra
    data (so DGap < 0, C2 unsupported)."""
    space = SearchSpace(load_search_space(), load_task_config("wikitext2").batch_sizes)
    table = load_table(load_search_space())
    rng = np.random.default_rng(0)
    rows = []
    for scale, n_sobol in (("2m", 16), ("8m", 32)):
        for frac in (0.25, 1.0):
            cell = f"wikitext2-{round(frac * 100):03d}-{scale}"
            for arch in ("transformer", "mamba"):
                key = {"cell_id": cell, "fraction": frac, "scale": scale, "arch": arch}
                width = 0.3 if arch == "mamba" else 3.0
                base = -4.6 + (0.03 * frac if arch == "mamba" else 0.0)
                for i in range(n_sobol):
                    hp = space.from_unit(table[i])
                    s = _score(hp.learning_rate, base, width, rng)
                    p = space.to_optuna_params(hp)
                    rows.append(_row(key, "sobol", i, p, s, rng, sobol_index=i))
                if scale == "8m":
                    p = space.to_optuna_params(space.from_unit(table[3]))
                    rows.append(_row(key, "tpe", 0, p, base, rng, sobol_index=np.nan))
                hp = space.defaults()
                p = space.to_optuna_params(hp)
                for r in range(3):
                    rows.append(_row(key, "best", r, p, base, rng, sobol_index=np.nan))
                    s = _score(hp.learning_rate, base, width, rng)
                    rows.append(_row(key, "default", r, p, s, rng, sobol_index=np.nan))
    return pd.DataFrame(rows)


def test_analyze_synthetic_grid():
    t = analyze(synthetic_grid(), n_boot=200, n_boot_fanova=5)
    assert set(t["flip"]["cell_id"]) == {
        "wikitext2-025-2m",
        "wikitext2-100-2m",
        "wikitext2-025-8m",
        "wikitext2-100-8m",
    }
    eb = t["expected_best"]
    assert len(eb) == 2 * (2 * 16 + 2 * 32)  # n = 1..N per (cell, arch)

    c1 = t["claim_c1"].set_index("cell_id")
    assert (c1["robust_gap"] > 0).all()
    assert (c1.loc[["wikitext2-025-8m", "wikitext2-100-8m"], "robust_gap_lo"] > 0).all()
    lr = t["importance"][t["importance"]["param"] == "learning_rate"]
    for _, g in lr.groupby("cell_id"):
        by = g.set_index("arch")["value"]
        assert by["mamba"] > 0.5  # the learning rate drives Mamba's score

    c2 = t["claim_c2"]
    assert set(c2["scale"]) == {"2m", "8m"} and not c2["C2_supported"].any()
    assert c2[c2["scale"] == "8m"]["n"].max() == 32
    assert set(t["claim_e1"]["quantity"]) == {"robust_gap (T - M)", "lr_importance_gap (M - T)"}
    assert set(t["claim_e1"]["n_sobol"]) == {16}  # cross-scale pairing uses shared indices

    tune = t["tunability"].set_index(["cell_id", "arch"])
    assert (tune["value"] >= 0).all()
    sc = t["search_check"]
    assert set(sc[sc["arch"] != "ranking"]["cell_id"]) == {"wikitext2-025-8m", "wikitext2-100-8m"}
    assert set(t["transfer"]["kind"]) == {"scale", "fraction"}
    adequacy = t["adequacy"]
    assert adequacy["still_improving"].between(0, 1).all()


def test_cells_with_different_lr_ranges_are_not_compared(monkeypatch):
    """25% and 100% cells from setups with different ranges: no C2 and no fraction transfer
    (Sobol index i would mean different learning rates), but every within-cell result stays."""
    from mvt.analysis import setups

    frozen = setups.setup_for(None, "wikitext2")
    ranges = {"a": frozen.lr_range, "b": (frozen.lr_range[0] / 10, frozen.lr_range[1])}

    def fake_setup_for(commit, task):
        return setups.Setup(commit, ranges[commit], frozen.experiment, ())

    monkeypatch.setattr(setups, "setup_for", fake_setup_for)
    df = synthetic_grid()
    df["git_commit"] = np.where(df["fraction"] == 0.25, "a", "b")
    t = analyze(df, n_boot=50, n_boot_fanova=2)
    assert t["claim_c2"].empty
    assert set(t["transfer"]["kind"]) == {"scale"}
    assert len(t["claim_c1"]) == 4 and len(t["claim_e1"]) == 4
    assert set(t["setups"]["commit"]) == {"a", "b"}
