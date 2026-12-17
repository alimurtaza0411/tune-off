"""The setup behind each cell: its learning-rate range and run counts, read from its own commit.

A task's cells may be run from a different commit than the other tasks. Such a setup may
change two things: the learning-rate search range and the number of trials per phase. Within a
cell both architectures always share one setup (one config hash), so every comparison stays
paired. Any other config value that differs from this checkout is listed in ``differences``
and printed by ``mvt validate`` and ``mvt analyze``, so a deviation is reported, never hidden.

Values come from ``configs/`` AT THE COMMIT RECORDED IN THE RESULTS (``git show``); nothing is
copied by hand. Results record a commit by its original hash; ``results/commit-map.txt`` maps
original hashes to the same commits in the current (rewritten) history. Rows without a usable
commit (synthetic test data, or a commit missing from this clone) fall back to this
checkout's configs, so their run counts are checked as before.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import yaml

from mvt.core.config import CONFIG_DIR, REPO_ROOT, ExperimentConfig, SearchSpaceConfig

log = logging.getLogger(__name__)

COMMIT_MAP = REPO_ROOT / "results" / "commit-map.txt"
SHARED_FILES = (
    "experiment.yaml",
    "base.yaml",
    "search_space.yaml",
    "scales.yaml",
    "models/transformer.yaml",
    "models/mamba.yaml",
)
# Config values that never change how one trial trains, or that a setup may set on its own.
ALLOWED = {
    "experiment.yaml": ("phases", "phases_by_scale", "smoke"),
    "base.yaml": ("runtime",),
    "search_space.yaml": ("params.learning_rate.low", "params.learning_rate.high"),
}


@dataclass(frozen=True)
class Setup:
    commit: str  # short commit, or "checkout" for this checkout's configs
    lr_range: tuple[float, float]
    experiment: ExperimentConfig
    differences: tuple[str, ...]  # config keys that differ from this checkout (beyond ALLOWED)

    def expected(self, scale: str) -> dict[str, int]:
        """Results per (cell, arch, phase) that this setup plans at ``scale``."""
        return self.experiment.phases_for(scale).expected()


@cache
def _commit_map() -> dict[str, str]:
    if not COMMIT_MAP.exists():
        return {}
    pairs = (line.split() for line in COMMIT_MAP.read_text().splitlines())
    return {p[0]: p[1] for p in pairs if len(p) == 2 and not p[0].startswith("#")}


def resolve_commit(commit: str) -> str:
    """The commit as it exists in the current history (its rewritten hash, if it has one)."""
    mapping = _commit_map()
    if commit in mapping:
        return mapping[commit]
    matches = [new for old, new in mapping.items() if old.startswith(commit)]  # short hashes
    return matches[0] if len(matches) == 1 else commit


def _git_show(commit: str, relative: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "show", f"{commit}:configs/{relative}"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _checkout_text(relative: str) -> str | None:
    path = CONFIG_DIR / relative
    return path.read_text() if path.exists() else None


def _normalise(relative: str, data: Any) -> Any:
    """search_space params as {name: spec}, so a difference names the parameter."""
    if relative == "search_space.yaml" and isinstance(data, dict):
        data = {**data, "params": {p["name"]: p for p in data.get("params", [])}}
    return data


def _diff(a: Any, b: Any, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = sorted(set(a) | set(b))
        return [d for k in keys for d in _diff(a.get(k), b.get(k), f"{prefix}{k}.")]
    return [] if a == b else [prefix.rstrip(".")]


def _allowed(relative: str, key: str) -> bool:
    return any(key == a or key.startswith(f"{a}.") for a in ALLOWED.get(relative, ()))


def _differences(read: Any, task: str) -> list[str]:
    out = []
    for relative in (*SHARED_FILES, f"tasks/{task}.yaml"):
        then, now = read(relative), _checkout_text(relative)
        if then is None or now is None:
            if then != now:
                out.append(f"{relative}: missing at one of the two commits")
            continue
        a = _normalise(relative, yaml.safe_load(then))
        b = _normalise(relative, yaml.safe_load(now))
        out += [f"{relative}: {k}" for k in _diff(a, b) if not _allowed(relative, k)]
    then, now = read("sobol_32.csv"), _checkout_text("sobol_32.csv")
    if then is None or now is None or not np.array_equal(_csv(then), _csv(now)):
        out.append("sobol_32.csv")
    return out


def _csv(text: str) -> np.ndarray:
    return np.loadtxt(text.splitlines(), delimiter=",", skiprows=1, ndmin=2)


@cache
def setup_for(commit: str | None, task: str) -> Setup:
    """The setup of ``task`` at ``commit`` (None: this checkout)."""
    read = _checkout_text
    label = "checkout"
    if commit:
        commit = resolve_commit(commit)
        if _git_show(commit, "experiment.yaml") is not None:
            read = lambda relative: _git_show(commit, relative)  # noqa: E731
            label = commit[:7]
        else:
            log.warning(
                "commit %s is not in this clone; using this checkout's configs for %s "
                "(fetch the full history to analyse it with its own setup)",
                commit[:7],
                task,
            )
    space = SearchSpaceConfig(**yaml.safe_load(read("search_space.yaml")))
    lr = next(p for p in space.params if p.name == "learning_rate")
    experiment = ExperimentConfig(**yaml.safe_load(read("experiment.yaml")))
    differences = _differences(read, task) if label != "checkout" else []
    return Setup(label, (float(lr.low), float(lr.high)), experiment, tuple(differences))  # type: ignore[arg-type]


def cell_setups(df: pd.DataFrame) -> dict[str, Setup]:
    """The setup of every cell, from the commit its rows record (the most common one)."""
    out = {}
    for cell, g in df.groupby("cell_id"):
        commit = None
        if "git_commit" in g.columns and g["git_commit"].notna().any():
            commit = str(g["git_commit"].dropna().mode().iloc[0])
            if commit == "unknown":
                commit = None
        out[str(cell)] = setup_for(commit, str(g["task"].iloc[0]))
    return out


def setups_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (task, setup): commit, learning-rate range, runs per arch, differences."""
    setups = cell_setups(df)
    cells = df.groupby("cell_id")[["task", "scale"]].first()
    groups: dict[tuple[str, str], list[str]] = {}
    for cell, setup in setups.items():
        groups.setdefault((cells.loc[cell, "task"], setup.commit), []).append(cell)
    rows = []
    for (task, commit), members in sorted(groups.items()):
        setup = setups[members[0]]
        scales = sorted({cells.loc[c, "scale"] for c in members})
        runs = "; ".join(
            f"{s}: " + "/".join(str(v) for v in setup.expected(s).values()) for s in scales
        )
        rows.append(
            {
                "task": task,
                "commit": commit,
                "cells": len(members),
                "learning_rate": f"{setup.lr_range[0]:g} to {setup.lr_range[1]:g}",
                "runs per arch (sobol/tpe/best/default)": runs,
                "other config differences": ", ".join(setup.differences) or "none",
            }
        )
    return pd.DataFrame(rows)
