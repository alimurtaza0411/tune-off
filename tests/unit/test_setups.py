"""Per-task setups: learning-rate range and run counts read from the commit in the results."""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from mvt.analysis import setups
from mvt.core.config import load_experiment, load_search_space

FROZEN_LR = next((p.low, p.high) for p in load_search_space().params if p.name == "learning_rate")


def _frame(commit: str | None, task: str = "sst2") -> pd.DataFrame:
    row = {"cell_id": f"{task}-100-8m", "task": task, "scale": "8m"}
    if commit is not None:
        row["git_commit"] = commit
    return pd.DataFrame([row])


def test_rows_without_commit_use_this_checkout():
    setup = setups.cell_setups(_frame(None))["sst2-100-8m"]
    assert setup.commit == "checkout"
    assert setup.lr_range == FROZEN_LR
    assert setup.expected("8m") == load_experiment().phases_for("8m").expected()
    assert setup.differences == ()


def test_unknown_commit_falls_back_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        setup = setups.cell_setups(_frame("0" * 40))["sst2-100-8m"]
    assert setup.commit == "checkout" and "not in this clone" in caplog.text


def test_setup_is_read_from_its_own_commit():
    """Original 6d8c990 (before the pilot widened the range): lr up to 1e-2, 66-run design."""
    recorded = "6d8c9903941f11ee8af031d17388df4ffa77947a"  # as written in the SST-2 results
    current = setups.resolve_commit(recorded)
    if setups._git_show(current, "experiment.yaml") is None:
        pytest.skip("commit not in this clone (shallow checkout)")
    setup = setups.setup_for(recorded, "sst2")
    assert setup.commit == current[:7]
    assert setup.lr_range == (1e-5, 1e-2)
    assert setup.expected("2m") == {"sobol": 32, "tpe": 24, "best": 5, "default": 5}
    assert setup.differences == ()  # nothing else in the SST-2 setup differs from this checkout


def test_commit_map_points_the_frozen_hash_at_the_v1_tag():
    """The v1.0.0 results record 9e068d8; the map must lead to the commit tagged v1.0.0."""
    import subprocess

    tag = subprocess.run(
        ["git", "rev-parse", "v1.0.0^{commit}"],
        cwd=setups.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if tag.returncode != 0:
        pytest.skip("tag v1.0.0 not in this clone")
    recorded = "9e068d86792fba4bb179395cc5f5271df074fde9"
    assert setups.resolve_commit(recorded) == tag.stdout.strip()
    assert setups.resolve_commit(recorded[:7]) == tag.stdout.strip()  # short hashes too
