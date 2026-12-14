"""Report figures from the ``summary.analyze`` tables (matplotlib; PDF + PNG).

Encoding, the same in every figure: colour = architecture (Transformer blue, Mamba orange),
line style = model size (8m solid, 2m dashed). Every figure has a legend or direct labels,
so identity never depends on colour alone; the numbers are in the CSV tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

COLOR = {"transformer": "#257de0", "mamba": "#f47230"}
LABEL = {"transformer": "Transformer", "mamba": "Mamba"}
STYLE = {"8m": "-", "2m": "--"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
TASKS = ["sst2", "conll2003", "wikitext2"]
TASK_LABEL = {"sst2": "SST-2", "conll2003": "CoNLL-2003", "wikitext2": "WikiText-2"}
METRIC = {"sst2": "accuracy", "conll2003": "F1", "wikitext2": "−log perplexity"}
BLUES = LinearSegmentedColormap.from_list(
    "blues",
    ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def _save(fig: plt.Figure, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


def _tasks(df: pd.DataFrame) -> list[str]:
    """The known tasks present in a table, in the fixed order (one figure row each)."""
    present = set(df["task"])
    return [task for task in TASKS if task in present]


def _grid(title: str, tasks: list[str]) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(len(tasks), 2, figsize=(6.5, 2.2 * len(tasks)), squeeze=False)
    fig.suptitle(title, fontsize=9.5, x=0.01, ha="left")
    for r, task in enumerate(tasks):
        for c, frac in enumerate((0.25, 1.0)):
            axes[r, c].set_title(f"{TASK_LABEL[task]}, {int(frac * 100)}% data", loc="left")
        axes[r, 0].set_ylabel(METRIC[task])
    return fig, axes


def _panel(axes: np.ndarray, tasks: list[str], task: str, frac: float) -> plt.Axes:
    return axes[tasks.index(task), (0.25, 1.0).index(frac)]


def expected_best_figure(t: dict[str, pd.DataFrame], out: Path, x: str = "n") -> list[Path]:
    eb = t["expected_best"]
    tasks = _tasks(eb) if not eb.empty else []
    if not tasks:
        return []
    gpu = x == "gpu_hours"
    fig, axes = _grid(
        "Expected best validation score after n random tries" + (" (x: GPU-hours)" if gpu else ""),
        tasks,
    )
    for (task, frac, scale, arch), g in eb.groupby(["task", "fraction", "scale", "arch"]):
        if task not in tasks:
            continue
        ax = _panel(axes, tasks, task, frac)
        g = g.sort_values("n")
        ax.fill_between(g[x], g["lo"], g["hi"], color=COLOR[arch], alpha=0.12, lw=0)
        ax.plot(g[x], g["best"], color=COLOR[arch], ls=STYLE[scale], label=f"{LABEL[arch]} {scale}")
        ax.set_xscale("log", base=10 if gpu else 2)
    for ax in axes[-1]:
        ax.set_xlabel("GPU-hours" if gpu else "tuning budget n (trials)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02)
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return _save(fig, out, "expected_best_gpu" if gpu else "expected_best")


def gap_figure(t: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    gap = t["gap"]
    tasks = _tasks(gap) if not gap.empty else []
    if not tasks:
        return []
    fig, axes = _grid("Gap(n) = Transformer − Mamba (above 0: Transformer ahead)", tasks)
    for (task, frac, scale), g in gap.groupby(["task", "fraction", "scale"]):
        if task not in tasks:
            continue
        ax = _panel(axes, tasks, task, frac)
        g = g.sort_values("n")
        ink = INK if scale == "8m" else INK2
        ax.fill_between(g["n"], g["lo"], g["hi"], color=ink, alpha=0.10, lw=0)
        ax.plot(g["n"], g["gap"], color=ink, ls=STYLE[scale], label=scale)
        ax.annotate(
            scale,
            (g["n"].iloc[-1], g["gap"].iloc[-1]),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=ink,
        )
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xscale("log", base=2)
    for ax in axes[-1]:
        ax.set_xlabel("tuning budget n (trials)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, out, "gap")


def _dot_ci(ax: plt.Axes, df: pd.DataFrame, cells: list[str], series: list[str]) -> None:
    for k, s in enumerate(series):
        g = df[df["series"] == s].set_index("cell_id").reindex(cells)
        y = np.arange(len(cells)) + (k - (len(series) - 1) / 2) * 0.22
        ax.errorbar(
            g["value"],
            y,
            xerr=[g["value"] - g["lo"], g["hi"] - g["value"]],
            fmt="o",
            ms=4,
            color=COLOR.get(s, INK),
            ecolor=COLOR.get(s, INK),
            elinewidth=1.2,
            capsize=0,
            label=LABEL.get(s, s),
        )
    ax.set_yticks(np.arange(len(cells)), cells)
    ax.invert_yaxis()


def robustness_figure(t: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    rob = t["robustness"]
    if rob.empty:
        return []
    sel = rob[(rob["subset"] == "all") & (rob["eps_mult"] == 1.0)]
    cells = sorted(sel["cell_id"].unique())
    fig, ax = plt.subplots(figsize=(4.2, 0.3 * len(cells) + 0.9))
    _dot_ci(ax, sel, cells, ["transformer", "mamba"])
    ax.set_xlabel("robustness: share of Sobol trials within ε of the best")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Robustness with paired-bootstrap 95% CIs", loc="left")
    return _save(fig, out, "robustness")


def tunability_figure(t: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    tu = t["tunability"]
    if tu.empty:
        return []
    tu = tu.rename(columns={"arch": "series"})
    cells = sorted(tu["cell_id"].unique())
    fig, ax = plt.subplots(figsize=(4.2, 0.3 * len(cells) + 0.9))
    _dot_ci(ax, tu, cells, ["transformer", "mamba"])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("test score: tuned (λ*) − default")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Tunability with 95% CIs over replicates", loc="left")
    return _save(fig, out, "tunability")


def importance_figure(t: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    im = t["importance"]
    if im.empty:
        return []
    params = list(dict.fromkeys(im["param"]))
    wide = im.pivot_table(index=["cell_id", "arch"], columns="param", values="value")[params]
    fig, ax = plt.subplots(figsize=(4.8, 0.22 * len(wide) + 1.2))
    img = ax.imshow(wide.to_numpy(), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(
        range(len(params)), [p.replace("_", " ") for p in params], rotation=30, ha="right"
    )
    ax.set_yticks(range(len(wide)), [f"{c} · {LABEL[a]}" for c, a in wide.index])
    for (r, c), v in np.ndenumerate(wide.to_numpy()):
        if np.isfinite(v):
            ax.text(
                c,
                r,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="#ffffff" if v > 0.55 else INK,
            )
    fig.colorbar(img, ax=ax, fraction=0.04, label="share of variance (main effect)")
    ax.set_title("fANOVA importance on Sobol trials", loc="left")
    return _save(fig, out, "importance")


def transfer_figure(t: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    tr = t["transfer"]
    if tr.empty:
        return []
    tr = tr.assign(pair=tr["a"] + " vs " + tr["b"]).sort_values(["kind", "pair"])
    pairs = list(dict.fromkeys(tr["pair"]))
    fig, ax = plt.subplots(figsize=(4.6, 0.25 * len(pairs) + 0.9))
    for k, arch in enumerate(["transformer", "mamba"]):
        g = tr[tr["arch"] == arch].set_index("pair").reindex(pairs)
        y = np.arange(len(pairs)) + (k - 0.5) * 0.25
        ax.plot(g["rho"], y, "o", ms=4, color=COLOR[arch], label=LABEL[arch])
    ax.set_yticks(range(len(pairs)), pairs)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman ρ of Sobol scores (same hyperparameter points)")
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("Transfer of good settings", loc="left")
    return _save(fig, out, "transfer")


def write_all(t: dict[str, pd.DataFrame], out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    paths: list[Path] = []
    paths += expected_best_figure(t, out)
    paths += expected_best_figure(t, out, x="gpu_hours")
    paths += gap_figure(t, out)
    paths += robustness_figure(t, out)
    paths += tunability_figure(t, out)
    paths += importance_figure(t, out)
    paths += transfer_figure(t, out)
    return paths
