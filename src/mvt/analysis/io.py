"""Load exported results for analysis, applying the inclusion and scoring rules.

* Inputs: ``results/*.csv`` only.
* Phases: sobol, tpe, best, default (pilot and smoke are excluded).
* Statuses: ok and diverged; failed rows are dropped and counted.
* Score: ``s = floor`` for diverged runs, else ``max(val_score, floor)``  (column ``score``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import pandas as pd

from mvt.analysis.setups import cell_setups
from mvt.core.config import load_experiment
from mvt.core.results import validate_frame
from mvt.core.types import REAL_PHASES

log = logging.getLogger(__name__)


def _expand(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.csv")) if p.is_dir() else [p]
    return files


def validate_by_setup(df: pd.DataFrame, archs: list[str]) -> list[str]:
    """``validate_frame`` per cell, with the run counts of that cell's own setup (its commit)."""
    problems: list[str] = []
    setups = cell_setups(df)
    for cell, part in df.groupby("cell_id"):
        scale = str(cell).rsplit("-", 1)[-1]
        problems += validate_frame(part, setups[str(cell)].expected(scale), archs)
    return problems


def load_results(
    paths: str | Path | Iterable[str | Path] = "results",
    expected: dict[str, int] | Literal["auto"] | None = None,
    archs: list[str] | None = None,
    strict: bool = True,
) -> pd.DataFrame:
    """``expected="auto"``: check each cell's counts against its own setup (``setups.py``)."""
    files = _expand(paths)
    if not files:
        raise FileNotFoundError(f"No result CSVs found in {paths}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    if expected == "auto":
        problems = validate_by_setup(df, archs or load_experiment().archs)
    else:
        problems = validate_frame(df, expected, archs)
    problems = [p for p in problems if "failed trial" not in p]
    if problems:
        message = "Result validation problems:\n  " + "\n  ".join(problems)
        if strict:
            raise ValueError(message)
        log.warning(message)

    n_failed = int((df["status"] == "failed").sum())
    if n_failed:
        log.warning("Dropping %d failed trial(s); they must be re-run", n_failed)
    df = df[df["phase"].isin(REAL_PHASES) & df["status"].isin(["ok", "diverged"])].copy()
    diverged = df["status"] == "diverged"
    df["score"] = df["val_score"].where(~diverged, df["floor"]).fillna(df["floor"])
    df["score"] = df[["score", "floor"]].max(axis=1)
    df.attrs["n_failed"] = n_failed
    return df.reset_index(drop=True)
