"""Effect of each hyperparameter on the Sobol trials in this folder.

Needs scikit-learn. Run: ``python results/sst2-pre-v1.0.0/hyperparameters.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

PARAMS = ["learning_rate", "warmup_fraction", "weight_decay", "dropout", "batch_size", "grad_clip"]
LR_EDGES = [0, 10**-3.5, 1e-3, 10**-2.5, 1e-2]
HIGH_LR = 10**-3.5


def load() -> pd.DataFrame:
    files = sorted(Path(__file__).parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.rename(columns={f"hp_{p}": p for p in PARAMS})
    df["diverged"] = df["status"] == "diverged"
    df["score"] = df["val_score"].where(~df["diverged"], df["floor"]).clip(lower=df["floor"])
    df["log_lr"] = np.log10(df["learning_rate"])
    return df


def adjusted_score(g: pd.DataFrame) -> pd.Series:
    """Score left after removing the cell mean and a quadratic in log learning rate."""
    cells = pd.get_dummies(g["cell_id"]).astype(float)
    x = np.column_stack([cells, g["log_lr"], g["log_lr"] ** 2])
    return g["score"] - x @ np.linalg.lstsq(x, g["score"], rcond=None)[0]


def importance(g: pd.DataFrame) -> pd.Series:
    """Share of random-forest permutation importance, after removing cell means."""
    x = g[PARAMS].copy()
    x["learning_rate"] = g["log_lr"]
    x["weight_decay"] = np.log10(x["weight_decay"])
    y = g["score"] - g.groupby("cell_id")["score"].transform("mean")
    forest = RandomForestRegressor(1000, min_samples_leaf=3, random_state=0).fit(x, y)
    values = permutation_importance(forest, x, y, n_repeats=30, random_state=0).importances_mean
    return pd.Series(values / values.sum(), index=PARAMS)


def ratio(g: pd.DataFrame, by: object) -> pd.Series:
    """Diverged trials as ``"diverged/total"`` per group."""
    counts = g.groupby(by, observed=True)["diverged"].agg(["sum", "size"])
    return counts["sum"].astype(str) + "/" + counts["size"].astype(str)


def main() -> None:
    df = load()
    for arch, g in df[df["phase"] == "sobol"].groupby("arch"):
        ok = g[~g["diverged"]].copy()
        ok["adjusted"] = adjusted_score(ok)
        print(f"\n===== {arch}: {len(ok)} of {len(g)} Sobol trials converged")
        print("\nDiverged by learning rate:")
        print(ratio(g, pd.cut(g["learning_rate"], LR_EDGES)).to_string())
        print("\nImportance share (converged trials):")
        print(importance(ok).round(2).to_string())
        high = g[g["learning_rate"] > HIGH_LR]
        for p in PARAMS[1:]:
            discrete = p in ("batch_size", "grad_clip")
            bins = ok[p] if discrete else pd.qcut(ok[p], 4)
            print(f"\nMean adjusted score by {p}:")
            print(ok.groupby(bins, observed=True)["adjusted"].mean().round(4).to_string())
            if discrete:
                print(f"Diverged above lr {HIGH_LR:.1e} by {p}:")
                print(ratio(high, p).to_string())

    print("\n===== Best settings (rerun with 5 seeds)")
    best = df[df["phase"] == "best"].groupby(["cell_id", "arch"])[PARAMS].first()
    print(best.to_string())


if __name__ == "__main__":
    main()
