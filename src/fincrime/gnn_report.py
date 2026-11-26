"""Charts and ``docs/gnn.md`` from the aggregates of the GNN challenger's runs.

``fincrime gnn-report --dataset HI-Small HI-Medium`` reads, for each dataset, every GNN run
under ``gold/gnn/`` and reports the one with the highest validation average precision: its
``metrics.json``, its ``stack.json`` if the GNN was stacked into LightGBM, and the
``metrics.json`` of the LightGBM champion (``gold/model/latest.json``); the other runs are
listed.
It writes PNG charts to ``docs/figures/gnn_*.png`` and the write-up to ``docs/gnn.md``. Only
aggregates are read; no transaction, account or score appears in the output. Neither Spark
nor PyTorch is needed.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fincrime.datasets import DatasetPaths
from fincrime.report import INK, MUTED, _figure, _save, _style
from fincrime.scenarios import TYPOLOGIES, UNTYPED

GNN_FIGURES = (
    "gnn_training",
    "gnn_inputs",
    "gnn_pr_curve",
    "gnn_budget_curve",
    "gnn_typology_recall",
)
# One colour per system, from the shared palette: GNN, LightGBM, stacked, rules.
SYSTEM_COLORS = {"gnn": "#d6338a", "lgbm": "#2a78d6", "stack": "#1baf7a", "rules": MUTED}
SYSTEM_NAMES = {
    "gnn": "GNN (challenger)",
    "lgbm": "LightGBM (champion)",
    "stack": "LightGBM + GNN score",
    "rules": "rules",
}


class MissingGNNError(FileNotFoundError):
    """A dataset has no GNN run (or no LightGBM champion) yet."""


@dataclass
class GNNResult:
    dataset: str
    gnn: dict[str, Any]
    champion: dict[str, Any]
    stack: dict[str, Any] | None = None
    # Every GNN run of the dataset, the reported one included, in the order they were written.
    runs: list[dict[str, Any]] = field(default_factory=list)

    def systems(self) -> dict[str, tuple[dict[str, Any], str]]:
        """Each scored system's document and its key in ``results``."""
        out = {"gnn": (self.gnn, "gnn"), "lgbm": (self.champion, "main")}
        if self.stack:
            out["stack"] = (self.stack, "stack")
        return out

    def split(self, system: str, split: str) -> dict[str, Any] | None:
        entry = self.systems().get(system)
        if entry is None:
            return None
        document, key = entry
        return document["results"].get(key, {}).get(split)

    def point(self, system: str, split: str, point: str) -> dict[str, Any]:
        values = self.split(system, split) or {}
        return values.get("points", {}).get(point) or {}

    def rules(self, key: str) -> dict[str, Any] | None:
        rules = self.gnn.get("rules") or {}
        return rules.get("points", {}).get(key)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validation_ap(document: dict[str, Any]) -> float:
    return document["results"]["gnn"]["validation"].get("pr_auc") or 0.0


def load_gnn_result(data_dir: Path, dataset: str) -> GNNResult:
    """The dataset's GNN run with the highest validation average precision."""
    paths = DatasetPaths(data_dir, dataset)
    documents = sorted(
        (_read(p) for p in (paths.gold_dir / "gnn").glob("*/metrics.json")),
        key=lambda d: d["generated_at"],
    )
    if not documents:
        raise MissingGNNError(
            f"no run under {paths.gold_dir / 'gnn'}; run: fincrime gnn-train --dataset {dataset}"
        )
    if not paths.latest_model_file.exists():
        raise MissingGNNError(
            f"{paths.latest_model_file} not found; run: fincrime train --dataset {dataset}"
        )
    chosen = max(documents, key=_validation_ap)
    run_dir = paths.gold_dir / "gnn" / chosen["run"]
    champion_run = _read(paths.latest_model_file)["run"]
    champion = _read(paths.model_run_dir(champion_run) / "metrics.json")
    stack = _read(run_dir / "stack.json") if (run_dir / "stack.json").exists() else None
    return GNNResult(dataset, chosen, champion, stack, documents)


# Figures -------------------------------------------------------------------------------------


def figure_training(results: Sequence[GNNResult], path: Path) -> Path:
    """Early-stopping average precision and training loss per epoch, with the fold models."""
    _style()
    fig, axes = _figure(
        2, len(results), 5.2 * len(results), 6.0, "GNN training: early-stopping set and loss"
    )
    for i, r in enumerate(results):
        top, bottom = axes[0][i], axes[1][i]
        runs = [("full train split", r.gnn["history"], INK, "-")]
        for fold in (r.stack or {}).get("folds", []):
            style = (":", "--", "-.")[fold["fold"] % 3]
            runs.append((f"fold {fold['fold']} (stacking)", fold["history"], MUTED, style))
        for label, history, color, style in runs:
            epochs = [h["epoch"] for h in history]
            top.plot(epochs, [h["stop_ap"] for h in history], color=color, ls=style, label=label)
            bottom.plot(epochs, [h["train_loss"] for h in history], color=color, ls=style)
        best = r.gnn["best_epoch"]
        best_ap = next(h["stop_ap"] for h in r.gnn["history"] if h["epoch"] == best)
        top.scatter([best], [best_ap], color=SYSTEM_COLORS["gnn"], zorder=3, label="best epoch")
        top.set_title(r.dataset)
        top.set_ylabel("average precision (early-stopping set)")
        bottom.set_ylabel("weighted training loss")
        bottom.set_xlabel("epoch")
        top.legend(loc="lower right")
    return _save(fig, path)


def figure_inputs(results: Sequence[GNNResult], path: Path) -> Path:
    """Label-free: the mean age of a transaction's neighbourhood by day, for every run."""
    _style()
    fig, axes = _figure(
        1, len(results), 5.2 * len(results), 3.8, "Neighbourhoods by day: mean age of the edges"
    )
    styles = ("-", "--", ":", "-.")
    for ax, r in zip(axes[0], results, strict=False):
        runs = [d for d in (r.runs or [r.gnn]) if d.get("inputs_by_day")]
        for k, d in enumerate(runs):
            rows = d["inputs_by_day"]
            days = d["config"]["window_min"] / 1_440
            reported = d["run"] == r.gnn["run"]
            ax.plot(
                [row["day"] for row in rows],
                [row["mean_age_h"] for row in rows],
                color=SYSTEM_COLORS["gnn"] if reported else MUTED,
                ls=styles[k % len(styles)],
                marker="o",
                ms=3,
                label=f"{days:g}-day window" + (" (reported)" if reported else ""),
            )
        if runs:
            edges = {}
            for row in runs[0]["inputs_by_day"]:
                edges.setdefault(row["split"], []).append(row["day"])
            for split, days_of in edges.items():
                ax.axvspan(min(days_of) - 0.5, max(days_of) + 0.5, alpha=0.06, color=INK)
                ax.text(
                    (min(days_of) + max(days_of)) / 2,
                    1.0,
                    split,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=7,
                    color=MUTED,
                )
        ax.set_xlabel("day of the data (the split of most of its transactions shaded)")
        ax.set_ylabel("mean age of the neighbourhood's edges (hours)")
        ax.set_title(r.dataset)
        ax.legend(loc="lower right")
    return _save(fig, path)


def figure_pr_curve(results: Sequence[GNNResult], path: Path) -> Path:
    _style()
    fig, axes = _figure(
        1, len(results), 5.2 * len(results), 4.2, "Precision and recall on test: GNN, LightGBM"
    )
    for ax, r in zip(axes[0], results, strict=False):
        for system, (document, _) in r.systems().items():
            curve = document.get("curves", {}).get("test")
            if curve:
                ax.plot(
                    curve["recall"],
                    curve["precision"],
                    color=SYSTEM_COLORS[system],
                    label=SYSTEM_NAMES[system],
                )
            best = r.point(system, "test", "best_f1")
            if best:
                ax.scatter(
                    best["recall"], best["precision"], color=SYSTEM_COLORS[system], s=30, zorder=3
                )
        rules = r.rules("test:chosen")
        if rules and rules.get("transaction_recall") is not None:
            ax.scatter(
                rules["transaction_recall"],
                rules["transaction_precision"],
                marker="s",
                color=INK,
                s=28,
                zorder=3,
                label="rules, chosen",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("recall (laundering transactions)")
        ax.set_ylabel("precision")
        ax.set_title(f"{r.dataset} (dots: best-F1 threshold from validation)")
        ax.legend(loc="lower left")
    return _save(fig, path)


def _budgets(r: GNNResult, system: str, split: str) -> list[dict[str, Any]]:
    values = (r.split(system, split) or {}).get("points", {})
    rows = [(float(k.split("_", 1)[1]), v) for k, v in values.items() if k.startswith("budget_")]
    return [v for _, v in sorted(rows, key=lambda row: row[0])]


def figure_budget_curve(results: Sequence[GNNResult], path: Path) -> Path:
    """Test recall at the validation thresholds of each alert budget."""
    _style()
    fig, axes = _figure(
        len(results), 2, 10.5, 3.9 * len(results), "Recall at an alert budget on test"
    )
    for i, r in enumerate(results):
        left, right = axes[i]
        for system in r.systems():
            rows = _budgets(r, system, "test")
            x = [v["flagged_per_10k"] for v in rows]
            color = SYSTEM_COLORS[system]
            left.plot(x, [v.get("attempt_recall") for v in rows], color=color, marker="o", ms=3)
            right.plot(x, [v["recall"] for v in rows], color=color, marker="o", ms=3)
        rules = r.rules("test:chosen")
        n_test = (r.split("gnn", "test") or {}).get("transactions")
        if rules and n_test:
            x = 10_000 * rules["flagged_transactions"] / n_test
            left.scatter([x], [rules["attempt_recall"]], marker="s", color=INK, s=28, zorder=3)
            right.scatter([x], [rules["transaction_recall"]], marker="s", color=INK, s=28)
        for ax, title in ((left, "attempts detected"), (right, "laundering transactions")):
            ax.set_xscale("log")
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("flagged transactions per 10,000 (log scale)")
            ax.set_ylabel("recall")
            ax.set_title(f"{r.dataset}: {title}")
    for system, name in SYSTEM_NAMES.items():
        if system == "rules":
            axes[0][0].scatter([], [], marker="s", color=INK, label="rules, chosen")
        elif any(system in r.systems() for r in results):
            axes[0][0].plot([], [], color=SYSTEM_COLORS[system], marker="o", ms=3, label=name)
    axes[0][0].legend(loc="lower right")
    return _save(fig, path)


def figure_typology_recall(results: Sequence[GNNResult], path: Path) -> Path:
    """Test attempt recall by typology at 10 flagged per 10,000 (untyped: transactions)."""
    _style()
    columns = [*TYPOLOGIES, UNTYPED]
    fig, axes = _figure(
        1, len(results), 6.2 * len(results), 4.2, "Recall by typology on test, 10 per 10k"
    )
    for ax, r in zip(axes[0], results, strict=False):
        series = []
        for system in r.systems():
            values = r.point(system, "test", "budget_10")
            by = values.get("typology_recall", {})
            series.append(
                (
                    system,
                    [by.get(t, {}).get("recall") for t in TYPOLOGIES]
                    + [values.get("untyped_recall")],
                )
            )
        rules = ((r.gnn.get("rules") or {}).get("typology_recall_chosen") or {}).get("test")
        if rules:
            series.append(("rules", [rules.get(t) for t in columns]))
        width = 0.8 / len(series)
        x = np.arange(len(columns))
        for i, (system, values) in enumerate(series):
            ax.bar(
                x + (i - (len(series) - 1) / 2) * width,
                [0 if v is None else v for v in values],
                width=width * 0.95,
                color=SYSTEM_COLORS[system],
                label=SYSTEM_NAMES[system] + (", chosen" if system == "rules" else ""),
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
        ax.legend(loc="upper center", ncol=2, fontsize=7)
    return _save(fig, path)


FIGURE_BUILDERS = {
    "gnn_training": figure_training,
    "gnn_inputs": figure_inputs,
    "gnn_pr_curve": figure_pr_curve,
    "gnn_budget_curve": figure_budget_curve,
    "gnn_typology_recall": figure_typology_recall,
}


def render_gnn_report(data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> list[Path]:
    results = [load_gnn_result(data_dir, d) for d in datasets]
    written = [
        builder(results, docs_dir / "figures" / f"{name}.png")
        for name, builder in FIGURE_BUILDERS.items()
    ]
    from fincrime.gnn_writeup import write_gnn_doc

    written.append(write_gnn_doc(results, docs_dir / "gnn.md"))
    return written
