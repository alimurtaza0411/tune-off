"""Core analysis quantities (README: "Analysis"; PROJECT_CONTEXT §C9). Pure numpy, no I/O.

All "paired" uncertainty comes from one bootstrap over Sobol indices: a resample of indices is
applied to every series in a comparison (both architectures, both fractions or both scales), so
the comparison keeps its pairing. Percentile 95% intervals, seed 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr

N_BOOT = 2000
SEED = 0
LEVEL = 0.95


def expected_best_weights(n_items: int, ns: Sequence[int]) -> np.ndarray:
    """W[k, i] such that Best(ns[k]) = W[k] @ sorted_ascending(scores) (Dodge et al., 2019)."""
    i = np.arange(1, n_items + 1, dtype=float)
    n = np.asarray(ns, dtype=float)[:, None]
    return (i / n_items) ** n - ((i - 1) / n_items) ** n


def expected_best(scores: Sequence[float], ns: Sequence[int] | None = None) -> np.ndarray:
    """Best(n) = sum_i s_(i) [(i/N)^n - ((i-1)/N)^n], scores ascending; n = 1..N by default."""
    s = np.sort(np.asarray(scores, dtype=float))
    ns = np.arange(1, len(s) + 1) if ns is None else ns
    return expected_best_weights(len(s), ns) @ s


def robustness(scores: Sequence[float], eps: float) -> float:
    """Share of trials within ``eps`` of the best: (1/N) #{i : s_i >= max(s) - eps}."""
    s = np.asarray(scores, dtype=float)
    return float(np.mean(s >= s.max() - eps - 1e-12))


def bootstrap_indices(n_items: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """``[n_boot, n_items]`` resampled positions; reuse the SAME array for every paired series."""
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items))


def percentile_ci(samples: np.ndarray, level: float = LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval over axis 0."""
    tail = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(samples, [tail, 100 - tail], axis=0)
    return lo, hi


def boot_expected_best(scores: np.ndarray, idx: np.ndarray, ns: Sequence[int]) -> np.ndarray:
    """Best(ns) for every bootstrap resample: ``[n_boot, len(ns)]``."""
    resampled = np.sort(np.asarray(scores, dtype=float)[idx], axis=1)
    return resampled @ expected_best_weights(idx.shape[1], ns).T


def boot_robustness(scores: np.ndarray, idx: np.ndarray, eps: float) -> np.ndarray:
    """Robustness for every bootstrap resample: ``[n_boot]``."""
    s = np.asarray(scores, dtype=float)[idx]
    return np.mean(s >= s.max(axis=1, keepdims=True) - eps - 1e-12, axis=1)


def sign_of_ci(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """+1 where the interval is above 0, -1 where below, 0 where it contains 0."""
    return np.where(np.asarray(lo) > 0, 1, np.where(np.asarray(hi) < 0, -1, 0))


def flip_budget(ns: Sequence[int], lo: Sequence[float], hi: Sequence[float]) -> int | None:
    """Smallest n whose CI lies on the opposite side of 0 from the CI at some smaller n.

    ``None`` means "no significant flip". ``ns`` must be increasing.
    """
    sign = sign_of_ci(np.asarray(lo), np.asarray(hi))
    for k, n in enumerate(ns):
        if sign[k] != 0 and np.any(sign[:k] == -sign[k]):
            return int(n)
    return None


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation; NaN if either series is constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def budgets(n_items: int, powers_of_two: bool = False) -> list[int]:
    """n = 1..N, or the claim budgets {1, 2, 4, ...} up to N."""
    if not powers_of_two:
        return list(range(1, n_items + 1))
    return [2**k for k in range(n_items.bit_length()) if 2**k <= n_items]
