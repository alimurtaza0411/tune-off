"""Every §C9 table and the pre-registered C1 / C2 / E1 support rules (README: "Analysis").

Input: the frame from ``mvt.analysis.io.load_results`` (real phases, failed rows dropped,
floored ``score``). Output: a dict of tidy DataFrames, written by ``mvt analyze``.

Pairing: a comparison uses the Sobol indices that ALL its series have (normally all of them:
32 at 8m, 16 at 2m). Comparisons across scales (E1, 2m-vs-8m transfer) use the 16 shared
indices; the first 16 Sobol points are a balanced set on their own.

Setups: each cell is analysed with its own setup (``setups.py``: the learning-rate range and run
counts of the commit that produced it). Comparisons ACROSS cells (C2, E1, transfer) are made
only between cells with the same learning-rate range, because only then does Sobol index i
mean the same hyperparameters in both.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mvt.analysis import importance as imp
from mvt.analysis.metrics import (
    N_BOOT,
    boot_expected_best,
    boot_robustness,
    bootstrap_indices,
    budgets,
    expected_best,
    flip_budget,
    percentile_ci,
    robustness,
    sign_of_ci,
    spearman,
)
from mvt.analysis.setups import Setup, cell_setups, setups_table
from mvt.core.config import load_search_space
from mvt.search.sobol import load_table

log = logging.getLogger(__name__)
ARCHS = ("transformer", "mamba")
EPS_MULTS = (0.5, 1.0, 2.0)
LR_MID = (0.25, 0.75)  # the learning-rate sub-range, in Sobol unit coordinates


@dataclass
class Data:
    """Sobol series and per-cell metadata, keyed by (cell_id, arch)."""

    df: pd.DataFrame
    sobol: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    meta: dict[str, dict] = field(default_factory=dict)
    setups: dict[str, Setup] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.setups = cell_setups(self.df)
        for cell, g in self.df.groupby("cell_id"):
            first = g.iloc[0]
            self.meta[cell] = {
                "task": first["task"],
                "fraction": float(first["fraction"]),
                "scale": first["scale"],
                "epsilon": float(first["epsilon"]),
            }
            for arch, ga in g[g["phase"] == "sobol"].groupby("arch"):
                self.sobol[(cell, arch)] = ga.set_index("sobol_index").sort_index()

    @property
    def cells(self) -> list[str]:
        return sorted(self.meta)

    def cell(self, task: str, fraction: float, scale: str) -> str | None:
        for c, m in self.meta.items():
            if m["task"] == task and m["fraction"] == fraction and m["scale"] == scale:
                return c
        return None

    def has(self, *keys: tuple[str, str]) -> bool:
        return all(k in self.sobol for k in keys)

    def lr_range(self, cell: str) -> tuple[float, float]:
        return self.setups[cell].lr_range

    def same_setup(self, *cells: str) -> bool:
        """True if the cells share a learning-rate range (Sobol index i = same hyperparameters)."""
        same = len({self.lr_range(c) for c in cells}) == 1
        if not same:
            log.info("not compared (different learning-rate ranges): %s", ", ".join(cells))
        return same

    def common(self, *keys: tuple[str, str], limit: int | None = None) -> list[int]:
        idx = set.intersection(*(set(self.sobol[k].index) for k in keys))
        out = sorted(int(i) for i in idx)
        return [i for i in out if limit is None or i < limit]

    def scores(self, key: tuple[str, str], indices: list[int]) -> np.ndarray:
        return self.sobol[key].loc[indices, "score"].to_numpy(dtype=float)


def _ci_row(point: float, samples: np.ndarray) -> dict:
    lo, hi = percentile_ci(np.asarray(samples, dtype=float))
    return {"value": float(point), "lo": float(lo), "hi": float(hi)}


def _floored_test(rows: pd.DataFrame) -> pd.Series:
    test = rows["test_score"].where(rows["status"] != "diverged", rows["floor"])
    return pd.concat([test.fillna(rows["floor"]), rows["floor"]], axis=1).max(axis=1)


# ------------------------------------------------------------------ RQ1: expected best, gap
def expected_best_table(d: Data, n_boot: int) -> pd.DataFrame:
    rows = []
    for (cell, arch), g in sorted(d.sobol.items()):
        s = g["score"].to_numpy(dtype=float)
        ns = budgets(len(s))
        point = expected_best(s, ns)
        lo, hi = percentile_ci(boot_expected_best(s, bootstrap_indices(len(s), n_boot), ns))
        wall = float(g["wall_time_s"].mean())
        gpu_ok = arch != "mamba" or bool((g["mamba_impl"] == "cuda").all())
        for k, n in enumerate(ns):
            rows.append(
                {
                    "cell_id": cell,
                    **d.meta[cell],
                    "arch": arch,
                    "n": n,
                    "best": point[k],
                    "lo": lo[k],
                    "hi": hi[k],
                    "gpu_hours": n * wall / 3600 if gpu_ok else np.nan,
                }
            )
    return pd.DataFrame(rows)


def gap_tables(d: Data, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gap(n) = Best_T(n) - Best_M(n) with paired CIs, and the flip budget per cell."""
    gap_rows, flip_rows = [], []
    for cell in d.cells:
        kt, km = (cell, "transformer"), (cell, "mamba")
        if not d.has(kt, km):
            continue
        ix = d.common(kt, km)
        st, sm = d.scores(kt, ix), d.scores(km, ix)
        ns = budgets(len(ix))
        idx = bootstrap_indices(len(ix), n_boot)
        point = expected_best(st, ns) - expected_best(sm, ns)
        lo, hi = percentile_ci(boot_expected_best(st, idx, ns) - boot_expected_best(sm, idx, ns))
        for k, n in enumerate(ns):
            gap_rows.append(
                {"cell_id": cell, **d.meta[cell], "n": n, "gap": point[k], "lo": lo[k], "hi": hi[k]}
            )
        sign = sign_of_ci(lo, hi)
        flip_rows.append(
            {
                "cell_id": cell,
                **d.meta[cell],
                "n_sobol": len(ix),
                "gap_n1": point[0],
                "sign_n1": int(sign[0]),
                "gap_nmax": point[-1],
                "sign_nmax": int(sign[-1]),
                "flip_budget": flip_budget(ns, lo, hi),
            }
        )
    return pd.DataFrame(gap_rows), pd.DataFrame(flip_rows)


# ------------------------------------------------------------------ RQ2: robustness, importance
def _lr_mid_indices(indices: Iterable[int]) -> list[int]:
    u_lr = load_table(load_search_space())[:, 0]  # column order = configs/search_space.yaml
    return [i for i in indices if LR_MID[0] <= u_lr[i] <= LR_MID[1]]


def robustness_table(d: Data, n_boot: int) -> pd.DataFrame:
    rows = []
    for cell in d.cells:
        kt, km = (cell, "transformer"), (cell, "mamba")
        if not d.has(kt, km):
            continue
        eps0 = d.meta[cell]["epsilon"]
        all_ix = d.common(kt, km)
        for subset, ix in (("all", all_ix), ("lr_mid", _lr_mid_indices(all_ix))):
            if len(ix) < 2:
                continue
            st, sm = d.scores(kt, ix), d.scores(km, ix)
            idx = bootstrap_indices(len(ix), n_boot)
            for mult in EPS_MULTS:
                eps = eps0 * mult
                bt, bm = boot_robustness(st, idx, eps), boot_robustness(sm, idx, eps)
                rt, rm = robustness(st, eps), robustness(sm, eps)
                base = {
                    "cell_id": cell,
                    **d.meta[cell],
                    "subset": subset,
                    "n_sobol": len(ix),
                    "eps_mult": mult,
                    "eps": eps,
                }
                for arch, r, b in (("transformer", rt, bt), ("mamba", rm, bm)):
                    rows.append({**base, "series": arch, **_ci_row(r, b)})
                rows.append({**base, "series": "transformer - mamba", **_ci_row(rt - rm, bt - bm)})
    return pd.DataFrame(rows)


def importance_tables(
    d: Data, n_boot: int, cells: list[str] | None = None, limit: int | None = None
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame], dict[str, list[int]]]:
    """Point importance + CI per (cell, arch); bootstrap samples are paired across archs."""
    rows, boots, used = [], {}, {}
    for cell in cells or d.cells:
        kt, km = (cell, "transformer"), (cell, "mamba")
        if not d.has(kt, km):
            continue
        ix = d.common(kt, km, limit=limit)
        used[cell] = ix
        idx = bootstrap_indices(len(ix), n_boot)
        task = d.meta[cell]["task"]
        for key in (kt, km):
            trials = d.sobol[key].loc[ix]
            params, scores = imp.hparam_rows(trials), trials["score"].to_numpy(dtype=float)
            point = imp.fanova(params, scores, task, d.lr_range(cell))
            boots[key] = imp.boot_fanova(params, scores, task, idx, d.lr_range(cell))
            for p in imp.PARAMS:
                rows.append(
                    {
                        "cell_id": cell,
                        **d.meta[cell],
                        "arch": key[1],
                        "n_sobol": len(ix),
                        "param": p,
                        **_ci_row(point[p], boots[key][p].to_numpy()),
                    }
                )
    return pd.DataFrame(rows), boots, used


# ------------------------------------------------------------------ claims
def claim_c1(
    rob: pd.DataFrame, imp_tab: pd.DataFrame, boots: dict[tuple[str, str], pd.DataFrame]
) -> pd.DataFrame:
    """C1: Robust_T - Robust_M > 0 AND Imp_M(lr) - Imp_T(lr) > 0, both CIs excluding 0."""
    rows = []
    sel = rob[
        (rob["subset"] == "all")
        & (rob["eps_mult"] == 1.0)
        & (rob["series"] == "transformer - mamba")
    ]
    for r in sel.itertuples():
        kt, km = (r.cell_id, "transformer"), (r.cell_id, "mamba")
        if kt not in boots or km not in boots:
            continue
        lr = imp_tab[(imp_tab["cell_id"] == r.cell_id) & (imp_tab["param"] == "learning_rate")]
        point = float(
            lr[lr["arch"] == "mamba"]["value"].iloc[0]
            - lr[lr["arch"] == "transformer"]["value"].iloc[0]
        )
        diff = _ci_row(point, (boots[km]["learning_rate"] - boots[kt]["learning_rate"]).to_numpy())
        rob_ok, imp_ok = r.lo > 0, diff["lo"] > 0
        rows.append(
            {
                "cell_id": r.cell_id,
                "task": r.task,
                "fraction": r.fraction,
                "scale": r.scale,
                "robust_gap": r.value,
                "robust_gap_lo": r.lo,
                "robust_gap_hi": r.hi,
                "lr_imp_gap": diff["value"],
                "lr_imp_gap_lo": diff["lo"],
                "lr_imp_gap_hi": diff["hi"],
                "robust_supported": bool(rob_ok),
                "lr_imp_supported": bool(imp_ok),
                "C1_supported": bool(rob_ok and imp_ok),
            }
        )
    return pd.DataFrame(rows)


def claim_c2(d: Data, n_boot: int) -> pd.DataFrame:
    """C2: DGap(n) = Gap_100%(n) - Gap_25%(n) > 0 at every n in {1, 2, 4, ...} (CI above 0)."""
    rows = []
    for task, scale in sorted({(m["task"], m["scale"]) for m in d.meta.values()}):
        c25, c100 = d.cell(task, 0.25, scale), d.cell(task, 1.0, scale)
        keys = [(c, a) for c in (c100, c25) for a in ARCHS]
        if c25 is None or c100 is None or not d.has(*keys) or not d.same_setup(c25, c100):
            continue
        ix = d.common(*keys)
        ns = budgets(len(ix), powers_of_two=True)
        idx = bootstrap_indices(len(ix), n_boot)
        s = {k: d.scores(k, ix) for k in keys}
        point = (expected_best(s[keys[0]], ns) - expected_best(s[keys[1]], ns)) - (
            expected_best(s[keys[2]], ns) - expected_best(s[keys[3]], ns)
        )
        b = {k: boot_expected_best(s[k], idx, ns) for k in keys}
        lo, hi = percentile_ci((b[keys[0]] - b[keys[1]]) - (b[keys[2]] - b[keys[3]]))
        ok = bool(np.all(lo > 0))
        for k, n in enumerate(ns):
            rows.append(
                {
                    "task": task,
                    "scale": scale,
                    "n_sobol": len(ix),
                    "n": n,
                    "dgap": point[k],
                    "lo": lo[k],
                    "hi": hi[k],
                    "C2_supported": ok,
                }
            )
    return pd.DataFrame(rows)


def claim_e1(d: Data, n_boot: int, n_boot_fanova: int) -> pd.DataFrame:
    """E1 (exploratory): change from 2m to 8m in the robustness gap and the lr-importance gap."""
    rows = []
    for task, fraction in sorted({(m["task"], m["fraction"]) for m in d.meta.values()}):
        c2, c8 = d.cell(task, fraction, "2m"), d.cell(task, fraction, "8m")
        keys = [(c, a) for c in (c8, c2) for a in ARCHS]
        if c2 is None or c8 is None or not d.has(*keys) or not d.same_setup(c2, c8):
            continue
        ix = d.common(*keys)
        idx = bootstrap_indices(len(ix), n_boot)
        eps = d.meta[c8]["epsilon"]
        s = {k: d.scores(k, ix) for k in keys}
        rg = {
            c: robustness(s[(c, "transformer")], eps) - robustness(s[(c, "mamba")], eps)
            for c in (c8, c2)
        }
        rb = {
            c: boot_robustness(s[(c, "transformer")], idx, eps)
            - boot_robustness(s[(c, "mamba")], idx, eps)
            for c in (c8, c2)
        }
        change = _ci_row(rg[c8] - rg[c2], rb[c8] - rb[c2])
        rows.append(
            {
                "task": task,
                "fraction": fraction,
                "n_sobol": len(ix),
                "quantity": "robust_gap (T - M)",
                **change,
                "direction": int(sign_of_ci(change["lo"], change["hi"])),
            }
        )
        fidx = bootstrap_indices(len(ix), n_boot_fanova)
        lr_point, lr_boot = {}, {}
        for c in (c8, c2):
            per = {}
            for a in ARCHS:
                trials = d.sobol[(c, a)].loc[ix]
                params, sc = imp.hparam_rows(trials), trials["score"].to_numpy(dtype=float)
                lr_range = d.lr_range(c)
                per[a] = (
                    imp.fanova(params, sc, task, lr_range)["learning_rate"],
                    imp.boot_fanova(params, sc, task, fidx, lr_range)["learning_rate"].to_numpy(),
                )
            lr_point[c] = per["mamba"][0] - per["transformer"][0]
            lr_boot[c] = per["mamba"][1] - per["transformer"][1]
        change = _ci_row(lr_point[c8] - lr_point[c2], lr_boot[c8] - lr_boot[c2])
        rows.append(
            {
                "task": task,
                "fraction": fraction,
                "n_sobol": len(ix),
                "quantity": "lr_importance_gap (M - T)",
                **change,
                "direction": int(sign_of_ci(change["lo"], change["hi"])),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ replicates, search, length
def replicate_tables(df: pd.DataFrame, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Final test performance of lambda* and tunability (best - default, paired by replicate)."""
    final, tune = [], []
    reps = df[df["phase"].isin(["best", "default"])].copy()
    if reps.empty:
        return pd.DataFrame(), pd.DataFrame()
    reps["test"] = _floored_test(reps)
    for (cell, arch), g in reps.groupby(["cell_id", "arch"]):
        meta = {
            "cell_id": cell,
            "task": g["task"].iloc[0],
            "fraction": g["fraction"].iloc[0],
            "scale": g["scale"].iloc[0],
            "arch": arch,
        }
        by = {ph: g[g["phase"] == ph].set_index("index")["test"] for ph in ("best", "default")}
        for ph, t in by.items():
            if len(t):
                final.append(
                    {
                        **meta,
                        "phase": ph,
                        "n": len(t),
                        "test_mean": t.mean(),
                        "test_sd": t.std(ddof=1) if len(t) > 1 else np.nan,
                    }
                )
        both = sorted(set(by["best"].index) & set(by["default"].index))
        if both:
            diff = by["best"].loc[both].to_numpy() - by["default"].loc[both].to_numpy()
            boot = diff[bootstrap_indices(len(diff), n_boot)].mean(axis=1)
            tune.append({**meta, "n_pairs": len(both), **_ci_row(diff.mean(), boot)})
    return pd.DataFrame(final), pd.DataFrame(tune)


def search_check_table(df: pd.DataFrame) -> pd.DataFrame:
    """Delta_TPE per (cell, arch) and whether the architecture ranking agrees."""
    rows = []
    for cell, g in df[df["phase"].isin(["sobol", "tpe"])].groupby("cell_id"):
        if not (g["phase"] == "tpe").any():
            continue
        best = {}
        for arch, ga in g.groupby("arch"):
            sob = ga[ga["phase"] == "sobol"]["score"].max()
            both = ga["score"].max()
            best[arch] = (sob, both)
            rows.append(
                {
                    "cell_id": cell,
                    "arch": arch,
                    "max_sobol": sob,
                    "max_sobol_tpe": both,
                    "delta_tpe": both - sob,
                }
            )
        if set(best) == set(ARCHS):
            lead = [np.sign(best["transformer"][k] - best["mamba"][k]) for k in (0, 1)]
            rows.append(
                {
                    "cell_id": cell,
                    "arch": "ranking",
                    "max_sobol": lead[0],
                    "max_sobol_tpe": lead[1],
                    "delta_tpe": float(lead[0] == lead[1]),
                }
            )
    return pd.DataFrame(rows)


def adequacy_table(d: Data) -> pd.DataFrame:
    """Share of Sobol trials still improving at the end, and the median best-checkpoint position."""
    rows = []
    for (cell, arch), g in sorted(d.sobol.items()):
        ok = g[g["best_step"].notna()]
        pos = ok["best_step"] / ok["total_steps"]
        rows.append(
            {
                "cell_id": cell,
                **d.meta[cell],
                "arch": arch,
                "n": len(ok),
                "still_improving": float((ok["best_step"] == ok["total_steps"]).mean()),
                "median_position": float(pos.median()),
            }
        )
    return pd.DataFrame(rows)


def transfer_table(d: Data) -> pd.DataFrame:
    """Spearman rho of Sobol scores: task pairs, 2m vs 8m, 25% vs 100% (shared indices)."""
    rows = []
    metas = d.meta.items()

    def add(kind: str, a: tuple[str, str], b: tuple[str, str]) -> None:
        if d.has(a, b) and d.same_setup(a[0], b[0]):
            ix = d.common(a, b)
            rows.append(
                {
                    "kind": kind,
                    "arch": a[1],
                    "a": a[0],
                    "b": b[0],
                    "n": len(ix),
                    "rho": spearman(d.scores(a, ix), d.scores(b, ix)),
                }
            )

    for arch in ARCHS:
        for ca, ma in metas:
            for cb, mb in metas:
                same = ma["fraction"] == mb["fraction"] and ma["scale"] == mb["scale"]
                if same and ma["task"] < mb["task"]:
                    add("task", (ca, arch), (cb, arch))
                if (
                    ma["task"] == mb["task"]
                    and ma["fraction"] == mb["fraction"]
                    and (ma["scale"], mb["scale"]) == ("2m", "8m")
                ):
                    add("scale", (ca, arch), (cb, arch))
                if (
                    ma["task"] == mb["task"]
                    and ma["scale"] == mb["scale"]
                    and (ma["fraction"], mb["fraction"]) == (0.25, 1.0)
                ):
                    add("fraction", (ca, arch), (cb, arch))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ everything
def analyze(
    df: pd.DataFrame, n_boot: int = N_BOOT, n_boot_fanova: int = imp.N_BOOT_FANOVA
) -> dict[str, pd.DataFrame]:
    d = Data(df)
    out: dict[str, pd.DataFrame] = {"setups": setups_table(df)}
    out["expected_best"] = expected_best_table(d, n_boot)
    out["gap"], out["flip"] = gap_tables(d, n_boot)
    out["robustness"] = robustness_table(d, n_boot)
    out["importance"], boots, _ = importance_tables(d, n_boot_fanova)
    out["claim_c1"] = claim_c1(out["robustness"], out["importance"], boots)
    out["claim_c2"] = claim_c2(d, n_boot)
    out["claim_e1"] = claim_e1(d, n_boot, n_boot_fanova)
    out["final"], out["tunability"] = replicate_tables(df, n_boot)
    out["search_check"] = search_check_table(df)
    out["adequacy"] = adequacy_table(d)
    out["transfer"] = transfer_table(d)
    out["counts"] = (
        df.groupby(["cell_id", "arch", "phase"]).size().unstack(fill_value=0).reset_index()
    )
    out["counts"].attrs["n_failed"] = df.attrs.get("n_failed", 0)
    return out
