"""fANOVA main-effect importance (Optuna ``FanovaImportanceEvaluator``, seed 0) on Sobol trials.

Values are NOT normalised: each is the fraction of score variance explained by that
hyperparameter's main effect, so values from different series are comparable and need not sum
to 1 (the rest is interactions).
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import optuna
import pandas as pd
from optuna.importance import FanovaImportanceEvaluator, get_param_importances

from mvt.core.config import load_search_space, load_task_config
from mvt.search.space import SearchSpace

N_BOOT_FANOVA = 200
PARAMS = [
    "learning_rate",
    "warmup_fraction",
    "weight_decay",
    "dropout",
    "batch_size_index",
    "grad_clip",
]


@cache
def _distributions(task: str) -> dict:
    return SearchSpace(load_search_space(), load_task_config(task).batch_sizes).distributions()


def hparam_rows(trials: pd.DataFrame) -> list[dict]:
    """Optuna params for each row (columns ``hp_<name>``), in row order."""
    rows = []
    for rec in trials.to_dict("records"):
        row = {p: rec[f"hp_{p}"] for p in PARAMS}
        row["batch_size_index"] = int(row["batch_size_index"])
        row["grad_clip"] = float(row["grad_clip"])
        rows.append(row)
    return rows


def fanova(params: list[dict], scores: np.ndarray, task: str) -> dict[str, float]:
    """Main-effect importance per hyperparameter; all NaN if the scores are constant."""
    scores = np.asarray(scores, dtype=float)
    if np.ptp(scores) == 0:
        return {p: float("nan") for p in PARAMS}
    dists = _distributions(task)
    study = optuna.create_study(direction="maximize")
    study.add_trials(
        [
            optuna.trial.create_trial(params=p, distributions=dists, value=float(s))
            for p, s in zip(params, scores)
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        imp = get_param_importances(
            study, evaluator=FanovaImportanceEvaluator(seed=0), normalize=False
        )
    return {p: float(imp.get(p, 0.0)) for p in PARAMS}


def boot_fanova(params: list[dict], scores: np.ndarray, task: str, idx: np.ndarray) -> pd.DataFrame:
    """Importance for every bootstrap resample (rows of ``idx`` index into params/scores)."""
    scores = np.asarray(scores, dtype=float)
    out = [fanova([params[i] for i in row], scores[row], task) for row in idx]
    return pd.DataFrame(out, columns=PARAMS)


optuna.logging.set_verbosity(optuna.logging.WARNING)
