"""Charts and ``docs/prioritisation.md`` from the aggregates of the case queue.

``fincrime prioritisation-report --dataset HI-Small HI-Medium`` reads, for each dataset,
``gold/cases/summary.json`` (``fincrime cases``) and the ``metrics.json`` of its latest
prioritisation run (``gold/prioritisation/latest.json``); it writes PNG charts to
``docs/figures/prioritisation_*.png`` and the write-up to ``docs/prioritisation.md``. Only
aggregates are read: counts by split and trigger, metrics by strategy and capacity, combiner
coefficients and reason counts. No case, account, transaction or score appears in the output.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from fincrime.datasets import DatasetPaths
from fincrime.report import INK, MUTED, SECONDARY, _figure, _style
from fincrime.scenarios import TYPOLOGIES, UNTYPED

PRIORITISATION_FIGURES = (
    "prioritisation_workload_curve",
    "prioritisation_per_hour",
    "prioritisation_typology_recall",
    "prioritisation_combiner",
)
STRATEGY_COLORS = {
    "random": MUTED,
    "rules": "#eb6834",
    "model": "#2a78d6",
    "combined": "#1baf7a",
    "combined_screening": "#6250d6",
    "combined_gnn": "#d6338a",
}
STRATEGY_NAMES = {
    "random": "random order",
    "rules": "rules only",
    "model": "model only",
    "combined": "combined",
    "combined_screening": "combined + screening",
    "combined_gnn": "combined + GNN (ablation)",
}
# The strategies of the typology chart.
COMPARED = ("rules", "model", "combined_screening")


class MissingPrioritisationError(FileNotFoundError):
    """A dataset has no prioritisation run yet."""


@dataclass
class PrioritisationResult:
    dataset: str
    metrics: dict[str, Any]
    cases: dict[str, Any]

    @property
    def settings(self) -> dict[str, Any]:
        return self.metrics["settings"]

    @property
    def capacity(self) -> int:
        return int(self.settings["capacity"]["cases_per_day"])

    @property
    def queue_strategy(self) -> str:
        return self.settings["queue_strategy"]

    @property
    def strategies(self) -> list[str]:
        return [s["id"] for s in self.metrics["strategies"]]

    def curve(self, strategy: str, split: str = "test") -> list[dict[str, Any]]:
        return self.metrics["results"][strategy][split]["capacity"]

    def ceiling(self, strategy: str, split: str = "test") -> dict[str, Any]:
        return self.metrics["results"][strategy][split]["ceiling"]

    def point(self, strategy: str, split: str = "test") -> dict[str, Any]:
        return self.metrics["operating_point"][strategy][split]

    def at(self, strategy: str, cases_per_day: int, split: str = "test") -> dict[str, Any]:
        return next(p for p in self.curve(strategy, split) if p["cases_per_day"] == cases_per_day)

    def split(self, split: str) -> dict[str, Any]:
        return self.metrics["splits"][split]

    def splits(self) -> list[str]:
        return list(self.metrics["splits"])


def load_prioritisation_result(data_dir: Path, dataset: str) -> PrioritisationResult:
    paths = DatasetPaths(data_dir, dataset)
    if not paths.latest_prioritisation_file.exists():
        raise MissingPrioritisationError(
            f"{paths.latest_prioritisation_file} not found; run: fincrime prioritise"
            f" --dataset {dataset}"
        )
    run = json.loads(paths.latest_prioritisation_file.read_text(encoding="utf-8"))["run"]
    metrics = json.loads(
        (paths.prioritisation_run_dir(run) / "metrics.json").read_text(encoding="utf-8")
    )
    cases = json.loads(paths.cases_summary.read_text(encoding="utf-8"))
    return PrioritisationResult(dataset, metrics, cases)


# Figures -------------------------------------------------------------------------------------


def _save(fig, path: Path, legend_from=None) -> Path:
    """Save with the strategies' legend, if given, in a row under the panels."""
    bottom = 0.02
    if legend_from is not None:
        handles, labels = legend_from.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0.01, 0.0),
            ncol=min(len(labels), 6),
            fontsize=8,
        )
        bottom = 0.06
    fig.tight_layout(rect=(0, bottom, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=144)
    plt.close(fig)
    return path


def _series(r: PrioritisationResult, strategy: str, key: str, split: str = "test"):
    curve = r.curve(strategy, split)
    x = np.array([p["cases_per_day"] for p in curve], dtype=float)
    y = np.array([np.nan if p[key] is None else p[key] for p in curve], dtype=float)
    return x, y


def _plot_strategies(ax, r: PrioritisationResult, key: str, scale: float = 1.0) -> None:
    for strategy in r.strategies:
        x, y = _series(r, strategy, key)
        ax.plot(
            x,
            y * scale,
            color=STRATEGY_COLORS.get(strategy, INK),
            linewidth=2.2 if strategy == r.queue_strategy else 1.5,
            linestyle="--" if strategy == "combined_gnn" else "-",
            marker="o",
            ms=3,
            label=STRATEGY_NAMES.get(strategy, strategy),
        )
    ax.axvline(r.capacity, color=INK, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("analyst capacity, cases per day (log)")


def figure_workload_curve(results: Sequence[PrioritisationResult], path: Path) -> Path:
    fig, axes = _figure(
        2,
        len(results),
        6.2 * len(results),
        8.2,
        "Test split: laundering reached against analyst capacity, by prioritisation strategy",
    )
    for j, r in enumerate(results):
        top, bottom = axes[0][j], axes[1][j]
        _plot_strategies(top, r, "recall_transactions")
        ceiling = r.ceiling(r.queue_strategy)["recall_transactions"]
        top.axhline(ceiling, color=SECONDARY, linewidth=0.8, linestyle=":")
        top.annotate(
            "held by some case (unlimited capacity)",
            (r.curve(r.queue_strategy)[-1]["cases_per_day"], ceiling),
            xytext=(0, 3),
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color=SECONDARY,
        )
        top.set_ylim(0, 1)
        top.set_ylabel("share of laundering transactions reached")
        top.set_title(f"{r.dataset}: transactions", loc="left")
        _plot_strategies(bottom, r, "recall_attempts")
        bottom.set_ylim(0, 1.02)
        bottom.set_ylabel("share of laundering attempts reached")
        bottom.set_title(f"{r.dataset}: attempts", loc="left")
    return _save(fig, path, legend_from=axes[0][0])


def figure_per_hour(results: Sequence[PrioritisationResult], path: Path) -> Path:
    fig, axes = _figure(
        2,
        len(results),
        6.2 * len(results),
        8.2,
        "Test split: laundering found per analyst hour (minutes per case are an assumption)",
    )
    for j, r in enumerate(results):
        top, bottom = axes[0][j], axes[1][j]
        _plot_strategies(top, r, "transactions_per_hour")
        top.set_ylabel("laundering transactions per analyst hour")
        top.set_title(f"{r.dataset}: transactions per hour", loc="left")
        top.set_ylim(bottom=0)
        _plot_strategies(bottom, r, "usd_per_hour", scale=1e-6)
        bottom.set_yscale("log")
        bottom.set_ylabel("laundering US dollars per analyst hour, millions (log)")
        bottom.set_title(f"{r.dataset}: dollars per hour", loc="left")
    return _save(fig, path, legend_from=axes[0][0])


def figure_typology_recall(results: Sequence[PrioritisationResult], path: Path) -> Path:
    fig, axes = _figure(
        1,
        len(results),
        6.2 * len(results),
        5.0,
        "Test split: attempts reached by typology at the operating capacity",
    )
    for j, r in enumerate(results):
        ax = axes[0][j]
        groups = [
            t
            for t in (*TYPOLOGIES, UNTYPED)
            if r.point(COMPARED[0])["typology_recall"].get(t) is not None
        ]
        y = np.arange(len(groups))
        width = 0.8 / len(COMPARED)
        for i, strategy in enumerate(COMPARED):
            if strategy not in r.strategies:
                continue
            recall = r.point(strategy)["typology_recall"]
            ax.barh(
                y + (i - (len(COMPARED) - 1) / 2) * width,
                [recall.get(g) or 0 for g in groups],
                height=width * 0.95,
                color=STRATEGY_COLORS[strategy],
                label=STRATEGY_NAMES[strategy],
            )
        ax.set_yticks(y, [g if g != UNTYPED else "untyped (transactions)" for g in groups])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"share reached at {r.capacity} cases per day")
        ax.set_title(r.dataset, loc="left")
    return _save(fig, path, legend_from=axes[0][0])


def figure_combiner(results: Sequence[PrioritisationResult], path: Path) -> Path:
    from fincrime.prioritisation_writeup import feature_label

    fig, axes = _figure(
        1,
        len(results),
        6.2 * len(results),
        6.4,
        "The queue's combined score: coefficients of the standardised case features",
    )
    for j, r in enumerate(results):
        ax = axes[0][j]
        combiner = r.metrics["combiners"][r.queue_strategy]
        items = sorted(combiner["coefficients"].items(), key=lambda kv: abs(kv[1]))
        names = [feature_label(n, r) for n, _ in items]
        values = [v for _, v in items]
        colors = ["#1baf7a" if v > 0 else "#eb6834" for v in values]
        ax.barh(np.arange(len(items)), values, color=colors)
        ax.set_yticks(np.arange(len(items)), names, fontsize=7)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_xlabel("log-odds per standard deviation")
        ax.set_title(f"{r.dataset} (L2 {combiner['l2']:g})", loc="left")
    return _save(fig, path)


FIGURE_BUILDERS = {
    "prioritisation_workload_curve": figure_workload_curve,
    "prioritisation_per_hour": figure_per_hour,
    "prioritisation_typology_recall": figure_typology_recall,
    "prioritisation_combiner": figure_combiner,
}


def render_prioritisation_report(
    data_dir: Path, datasets: Sequence[str], docs_dir: Path
) -> list[Path]:
    results = [load_prioritisation_result(data_dir, d) for d in datasets]
    _style()
    written = [
        builder(results, docs_dir / "figures" / f"{name}.png")
        for name, builder in FIGURE_BUILDERS.items()
    ]
    from fincrime.prioritisation_writeup import write_prioritisation_doc

    written.append(write_prioritisation_doc(results, docs_dir / "prioritisation.md"))
    plt.close("all")
    return written
