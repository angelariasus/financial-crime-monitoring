"""Charts and ``docs/model.md`` from the aggregates of the transaction model's runs.

``fincrime model-report --dataset HI-Small HI-Medium`` reads, for each dataset, the
``metrics.json`` of its latest run (``gold/model/latest.json``) and ``gold/features/
features.json``; it writes PNG charts to ``docs/figures/`` and the write-up to
``docs/model.md``. Only aggregates are read: precision-recall curves thinned to a few hundred
points, metrics per split and operating point, and feature importances. No transaction,
account or score appears in the output.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.patches import Patch

from fincrime.datasets import DatasetPaths
from fincrime.report import DATASET_COLORS, INK, MUTED, SECONDARY, _figure, _save, _style
from fincrime.scenarios import TYPOLOGIES, UNTYPED

log = logging.getLogger(__name__)

MODEL_FIGURES = (
    "model_pr_curve",
    "model_budget_curve",
    "model_top_features",
    "model_typology_recall",
)
GROUP_COLORS = {
    "own": "#2a78d6",
    "history": "#eb6834",
    "pair": "#1baf7a",
    "pattern": "#6250d6",
    "graph": "#d6338a",
    "rules": "#898781",
    "segment": "#0b0b0b",
}
TOP_FEATURES = 20
# The model at two operating points, and the rules (from the shared palette of fincrime.report).
SERIES_COLORS = ("#6250d6", "#1baf7a", MUTED)


class MissingModelError(FileNotFoundError):
    """A dataset has no trained model run yet."""


@dataclass
class ModelResult:
    dataset: str
    metrics: dict[str, Any]
    features: dict[str, Any]
    # Median of each feature left out of the model, per split (``excluded_drift``).
    drift: dict[str, dict[str, float]] = field(default_factory=dict)
    # The champion's spread over seeds, when the validation has rerun its protocol
    # (``gold/validation/open_items.json``: test and validation PR-AUC over the runs).
    seeds: dict[str, Any] | None = None

    def split(self, split: str, model: str = "main") -> dict[str, Any] | None:
        return self.metrics["results"].get(model, {}).get(split)

    def point(self, split: str, point: str, model: str = "main") -> dict[str, Any] | None:
        values = self.split(split, model)
        return None if values is None else values["points"].get(point)

    def rules(self, key: str) -> dict[str, Any] | None:
        rules = self.metrics.get("rules") or {}
        return rules.get("points", {}).get(key)


def load_model_result(data_dir: Path, dataset: str) -> ModelResult:
    paths = DatasetPaths(data_dir, dataset)
    if not paths.latest_model_file.exists():
        raise MissingModelError(
            f"{paths.latest_model_file} not found; run: fincrime train --dataset {dataset}"
        )
    run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
    document = json.loads((paths.model_run_dir(run) / "metrics.json").read_text("utf-8"))
    spec = json.loads(paths.features_file.read_text(encoding="utf-8"))
    excluded = document["features"].get("excluded") or []
    open_items = paths.gold_dir / "validation" / "open_items.json"
    seeds = None
    if open_items.exists():
        seeds = json.loads(open_items.read_text(encoding="utf-8")).get("seeds", {}).get("spread")
    return ModelResult(dataset, document, spec, excluded_drift(paths, excluded), seeds)


def excluded_drift(paths: DatasetPaths, names: Sequence[str]) -> dict[str, dict[str, float]]:
    """The train and validation medians of the features left out of the model."""
    import pyarrow.dataset as pds

    out: dict[str, dict[str, float]] = {}
    for split in ("train", "validation"):
        location = paths.features_table / f"split={split}"
        if not names or not location.exists():
            continue
        table = pds.dataset(location, format="parquet").to_table(columns=list(names))
        for name in names:
            values = table[name].to_numpy(zero_copy_only=False)
            out.setdefault(name, {})[split] = float(np.nanmedian(values))
    return out


# Figures -------------------------------------------------------------------------------------


def figure_pr_curve(results: Sequence[ModelResult], path: Path) -> Path:
    _style()
    fig, axes = _figure(
        1, len(results), 5.2 * len(results), 4.2, "Precision and recall of the transaction model"
    )
    for ax, r, color in zip(axes[0], results, DATASET_COLORS, strict=False):
        for split, style in (("validation", "--"), ("test", "-")):
            c = r.metrics["curves"].get(split)
            if c:
                ax.plot(c["recall"], c["precision"], color=color, linestyle=style, label=split)
        for key, marker, label in (
            ("test:chosen", "s", "rules, chosen (test)"),
            ("test:best_f1", "D", "rules, best-F1 budget (test)"),
        ):
            p = r.rules(key)
            if p and p.get("transaction_recall") is not None:
                ax.scatter(
                    p["transaction_recall"],
                    p["transaction_precision"],
                    marker=marker,
                    color=INK,
                    s=28,
                    zorder=3,
                    label=label,
                )
        best = r.point("test", "best_f1")
        if best:
            ax.scatter(
                best["recall"],
                best["precision"],
                marker="o",
                color=color,
                s=36,
                zorder=4,
                label="model, best-F1 threshold (test)",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("recall (laundering transactions)")
        ax.set_ylabel("precision")
        ax.set_title(r.dataset)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    return _save(fig, path)


def _budget_rows(r: ModelResult, split: str) -> list[tuple[float, dict[str, Any]]]:
    rows = []
    for point in r.metrics["operating_points"]["main"]:
        if point["name"].startswith("budget_"):
            values = r.point(split, point["name"])
            if values:
                rows.append((float(point["name"].split("_", 1)[1]), values))
    return rows


def figure_budget_curve(results: Sequence[ModelResult], path: Path) -> Path:
    """Recall against flagged transactions per 10,000, the model against the rules."""
    _style()
    fig, axes = _figure(
        1, 2, 10.5, 4.2, "Recall at an alert budget: the model against the rules (validation)"
    )
    left, right = axes[0]
    for i, r in enumerate(results):
        color = DATASET_COLORS[i]
        rows = _budget_rows(r, "validation")
        x = [v["flagged_per_10k"] for _, v in rows]
        left.plot(x, [v.get("attempt_recall") for _, v in rows], color=color, marker="o", ms=3)
        right.plot(x, [v["recall"] for _, v in rows], color=color, marker="o", ms=3)
        rules = (r.metrics.get("rules") or {}).get("validation_budget_curve") or []
        n = r.split("validation")["transactions"]
        if rules:
            rx = [10_000 * row["flagged_transactions"] / n for row in rules]
            left.plot(rx, [row["attempt_recall"] for row in rules], color=color, linestyle=":")
            right.plot(rx, [row["transaction_recall"] for row in rules], color=color, ls=":")
    for ax, title in ((left, "attempts detected"), (right, "laundering transactions flagged")):
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("flagged transactions per 10,000 (log scale)")
        ax.set_ylabel("recall")
        ax.set_title(title)
    for i, r in enumerate(results):
        left.plot([], [], color=DATASET_COLORS[i], linewidth=2, label=r.dataset)
    left.plot([], [], color=SECONDARY, marker="o", ms=3, label="LightGBM")
    left.plot([], [], color=SECONDARY, linestyle=":", label="rules (budget curve)")
    left.legend(loc="lower right")
    return _save(fig, path)


def figure_top_features(results: Sequence[ModelResult], path: Path) -> Path:
    _style()
    fig, axes = _figure(
        1, len(results), 5.6 * len(results), 6.2, "Most important features (share of total gain)"
    )
    for ax, r in zip(axes[0], results, strict=False):
        top = r.metrics["importance"][:TOP_FEATURES][::-1]
        y = np.arange(len(top))
        ax.barh(
            y,
            [f["gain_share"] for f in top],
            color=[GROUP_COLORS.get(f["group"], MUTED) for f in top],
        )
        ax.set_yticks(y, [f["feature"] for f in top], fontsize=7)
        ax.set_xlabel("share of gain")
        ax.set_title(r.dataset)
    handles = [Patch(color=color, label=group) for group, color in GROUP_COLORS.items()]
    axes[0][-1].legend(handles=handles, loc="lower right", title="feature group")
    return _save(fig, path)


def figure_typology_recall(results: Sequence[ModelResult], path: Path) -> Path:
    """Attempt recall by typology on test (untyped: transaction recall), model and rules."""
    _style()
    columns = [*TYPOLOGIES, UNTYPED]
    fig, axes = _figure(1, len(results), 6.2 * len(results), 4.2, "Recall by typology on test")
    for ax, r in zip(axes[0], results, strict=False):
        series = []
        for point, label in (("budget_10", "model, 10 per 10k"), ("best_f1", "model, best F1")):
            values = r.point("test", point) or {}
            by = values.get("typology_recall", {})
            series.append(
                (
                    label,
                    [by.get(t, {}).get("recall") for t in TYPOLOGIES]
                    + [values.get("untyped_recall")],
                )
            )
        rules = ((r.metrics.get("rules") or {}).get("typology_recall_chosen") or {}).get("test")
        if rules:
            series.append(("rules, chosen", [rules.get(t) for t in columns]))
        width = 0.8 / len(series)
        x = np.arange(len(columns))
        colors = SERIES_COLORS
        for i, (label, values) in enumerate(series):
            ax.bar(
                x + (i - (len(series) - 1) / 2) * width,
                [0 if v is None else v for v in values],
                width=width * 0.95,
                color=colors[i],
                label=label,
            )
        ax.set_xticks(
            x,
            [c.title() if c == UNTYPED else c for c in columns],
            rotation=35,
            ha="right",
            fontsize=7,
        )
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("recall (attempts; untyped: transactions)")
        ax.set_title(r.dataset)
        ax.legend(loc="upper center", ncol=3, fontsize=7)
    return _save(fig, path)


FIGURE_BUILDERS = {
    "model_pr_curve": figure_pr_curve,
    "model_budget_curve": figure_budget_curve,
    "model_top_features": figure_top_features,
    "model_typology_recall": figure_typology_recall,
}


def run_figures(document: dict[str, Any], out_dir: Path) -> list[Path]:
    """The figures of one run (for MLflow), from its ``metrics.json`` document."""
    result = ModelResult(document["dataset"], document, {})
    return [builder([result], out_dir / f"{name}.png") for name, builder in FIGURE_BUILDERS.items()]


def render_model_report(data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> list[Path]:
    results = [load_model_result(data_dir, d) for d in datasets]
    written = [
        builder(results, docs_dir / "figures" / f"{name}.png")
        for name, builder in FIGURE_BUILDERS.items()
    ]
    from fincrime.model_writeup import write_model_doc

    written.append(write_model_doc(results, docs_dir / "model.md"))
    return written
