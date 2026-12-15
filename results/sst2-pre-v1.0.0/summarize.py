"""Summarize the SST-2 CSVs in this folder: ``python results/sst2-pre-v1.0.0/summarize.py``."""

from pathlib import Path

import pandas as pd

KEYS = ["cell_id", "arch"]


def main() -> None:
    files = sorted(Path(__file__).parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["diverged"] = df["status"] == "diverged"
    df["score"] = df["val_score"].where(~df["diverged"], df["floor"]).clip(lower=df["floor"])
    print(f"{len(df)} trials, {int(df['diverged'].sum())} diverged\n")

    best = df[df["phase"] == "best"].groupby(KEYS)[["score", "test_score"]]
    print("Best settings, 5 seeds:")
    print(best.agg(["mean", "std"]).round(4).to_string(), "\n")

    print("Diverged trials by phase:")
    counts = df.pivot_table(index=KEYS, columns="phase", values="diverged", aggfunc="sum")
    print(counts.astype(int).to_string())


if __name__ == "__main__":
    main()
