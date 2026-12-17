"""Write the analysis tables (one CSV each) and a readable ``summary.md``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _fmt(x: object) -> str:
    if isinstance(x, float):
        return "" if pd.isna(x) else f"{x:.3f}"
    return str(x)


def md_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    if df.empty:
        return "_(no data yet)_\n"
    df = df[columns] if columns else df
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body]) + "\n"


def _ci(df: pd.DataFrame, value: str = "value", lo: str = "lo", hi: str = "hi") -> pd.Series:
    return df.apply(lambda r: f"{r[value]:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]", axis=1)


def markdown(t: dict[str, pd.DataFrame]) -> str:
    out = [
        "# Analysis summary\n",
        "Scores: accuracy (SST-2), F1 (CoNLL), negative log-perplexity (WikiText-2); floored. "
        "Brackets: paired-bootstrap 95% CI. Failed trials dropped: "
        f"{t['counts'].attrs.get('n_failed', 0)}.\n",
    ]

    if "setups" in t and not t["setups"].empty:
        out.append("## Setup of each task\n")
        out.append(
            "Each task's cells are analysed with the learning-rate range and run counts of the "
            "commit that produced them. Comparisons across cells (C2, E1, transfer) use only "
            "cells with the same learning-rate range.\n"
        )
        out.append(md_table(t["setups"]))

    out.append("## Trials per cell\n")
    out.append(md_table(t["counts"]))

    out.append("## RQ1: who leads at tuning budget n (Gap = Transformer - Mamba)\n")
    out.append(
        md_table(
            t["flip"],
            ["cell_id", "n_sobol", "gap_n1", "sign_n1", "gap_nmax", "sign_nmax", "flip_budget"],
        )
    )

    rob = t["robustness"]
    if not rob.empty:
        sel = rob[(rob["subset"] == "all") & (rob["eps_mult"] == 1.0)].copy()
        sel["robustness"] = _ci(sel)
        wide = sel.pivot(index="cell_id", columns="series", values="robustness").reset_index()
        out.append("## RQ2: robustness (share of Sobol trials within epsilon of the best)\n")
        out.append(md_table(wide))

    im = t["importance"]
    if not im.empty:
        lr = im[im["param"] == "learning_rate"].copy()
        lr["lr_importance"] = _ci(lr)
        wide = lr.pivot(index="cell_id", columns="arch", values="lr_importance").reset_index()
        out.append("## RQ2: learning-rate importance (fANOVA main effect, not normalised)\n")
        out.append(md_table(wide))

    c1 = t["claim_c1"]
    if not c1.empty:
        c1 = c1.copy()
        c1["robust_gap (T-M)"] = _ci(c1, "robust_gap", "robust_gap_lo", "robust_gap_hi")
        c1["lr_imp_gap (M-T)"] = _ci(c1, "lr_imp_gap", "lr_imp_gap_lo", "lr_imp_gap_hi")
        out.append("## C1 (sensitivity): supported where both CIs are above 0\n")
        out.append(
            md_table(c1, ["cell_id", "robust_gap (T-M)", "lr_imp_gap (M-T)", "C1_supported"])
        )

    c2 = t["claim_c2"]
    if not c2.empty:
        c2 = c2.copy()
        c2["dgap"] = _ci(c2, "dgap")
        wide = c2.pivot(
            index=["task", "scale", "C2_supported"], columns="n", values="dgap"
        ).reset_index()
        wide.columns = [f"n={c}" if isinstance(c, int) else c for c in wide.columns]
        out.append(
            "## C2 (data scarcity): DGap(n) = Gap_100%(n) - Gap_25%(n), "
            "supported if every CI is above 0\n"
        )
        out.append(md_table(wide))

    e1 = t["claim_e1"]
    if not e1.empty:
        e1 = e1.copy()
        e1["change 2m -> 8m"] = _ci(e1)
        out.append("## E1 (model size, exploratory)\n")
        out.append(
            md_table(
                e1, ["task", "fraction", "n_sobol", "quantity", "change 2m -> 8m", "direction"]
            )
        )

    if not t["final"].empty:
        f = t["final"].copy()
        f["test"] = f.apply(
            lambda r: f"{r['test_mean']:.3f} ± {r['test_sd']:.3f} (n={r['n']})", axis=1
        )
        wide = f.pivot(index=["cell_id", "arch"], columns="phase", values="test").reset_index()
        out.append("## Final test performance (best and default replicates)\n")
        out.append(md_table(wide))
    if not t["tunability"].empty:
        tu = t["tunability"].copy()
        tu["tune (best - default)"] = _ci(tu)
        out.append("## Tunability\n")
        out.append(md_table(tu, ["cell_id", "arch", "n_pairs", "tune (best - default)"]))

    out.append("## Training-length adequacy (Sobol trials)\n")
    out.append(
        md_table(t["adequacy"], ["cell_id", "arch", "n", "still_improving", "median_position"])
    )
    if not t["search_check"].empty:
        out.append("## Search-strategy check (cells with a TPE phase: Sobol vs. Sobol + TPE)\n")
        out.append(md_table(t["search_check"]))
    return "\n".join(out)


def write(tables: dict[str, pd.DataFrame], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.md").write_text(markdown(tables))
    return out
