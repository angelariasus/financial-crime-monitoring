"""Charts and ``docs/screening.md`` from the aggregates of the screening bench.

``fincrime screening-report [--dataset HI-Small ...]`` reads ``lake/screening/eval/``
(``fincrime screening-bench``), the OFAC manifest and quality report (``ofac-download``,
``ofac-ingest``), the name-source manifest and silver tables (counted, never listed) and, for
each given dataset, ``gold/screening/summary.json`` (``fincrime screen``). It writes PNG charts
to ``docs/figures/screening_*.png`` and the write-up to ``docs/screening.md``. No name, listed
or not, appears in the output: only counts, rates and scores aggregated over groups.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.name_sources import NamePaths
from fincrime.ofac import OfacPaths
from fincrime.report import INK, MUTED, SECONDARY, SURFACE, _save, _style
from fincrime.screening_bench import (
    HARD_KINDS,
    PERTURBATIONS,
    POPULATION_KINDS,
    BenchError,
    ScreeningPaths,
)

SCREENING_FIGURES = (
    "screening_workload_curve",
    "screening_threshold_metrics",
    "screening_recall_breakdown",
    "screening_score_distributions",
)
SOURCE_NOTE = (
    "Sources: OFAC SDN and consolidated lists (US Treasury, public domain); GLEIF (CC0);"
    " Wikidata (CC0); US Census 1990 names (public domain). Constructed bench; aggregates only."
)
VARIANT_COLORS = {"with_attributes": "#2a78d6", "name_only": "#eb6834"}
VARIANT_NAMES = {"with_attributes": "name and attributes", "name_only": "name only"}
CATEGORY_COLORS = {
    "positive": "#1baf7a",
    "company": "#2a78d6",
    "person_intl": "#6250d6",
    "person_us": "#898781",
    "hard_company": "#eb6834",
    "hard_person_surname": "#d6338a",
    "hard_person_swap": "#b8860b",
}
CATEGORY_NAMES = {
    "positive": "positives (perturbed listed names)",
    "company": "companies (GLEIF)",
    "person_intl": "persons, international (Wikidata names)",
    "person_us": "persons, US (1990 census names)",
    "hard_company": "hard: companies sharing a rare listed token",
    "hard_person_surname": "hard: listed surname, other given name",
    "hard_person_swap": "hard: given names and surname of two listed persons",
}


@dataclass
class ScreeningResult:
    metrics: dict[str, Any]
    config: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    ofac_manifest: dict[str, Any]
    ofac_quality: dict[str, Any]
    names_manifest: dict[str, Any]
    name_counts: dict[str, Any]
    datasets: dict[str, dict[str, Any]] = field(default_factory=dict)

    def point(self, variant: str, point: str, part: str = "held_out") -> dict[str, Any]:
        return self.metrics["results"][variant]["points"][point][part]

    def threshold(self, variant: str, point: str = "target_recall") -> float:
        return self.metrics["results"][variant]["thresholds"][point]

    def curve(self, variant: str, part: str = "held_out") -> pd.DataFrame:
        t = self.tables["thresholds"]
        return t[(t["variant"] == variant) & (t["part"] == part)].sort_values("threshold")


def _json(path: Path, command: str) -> dict[str, Any]:
    if not path.exists():
        raise BenchError(f"{path} not found; run: fincrime {command}")
    return json.loads(path.read_text(encoding="utf-8"))


def name_source_counts(data_dir: Path) -> dict[str, Any]:
    """How many names each source gave, by language or country: counts only."""
    paths = NamePaths(data_dir)
    companies = pq.read_table(paths.silver("companies"), columns=["country_code"]).to_pandas()
    people = pq.read_table(paths.silver("person_names")).to_pandas()
    return {
        "companies": len(companies),
        "company_countries": int(companies["country_code"].nunique()),
        "person_names": {
            f"{source}/{part}": int(n)
            for (source, part), n in people.groupby(["source", "part"]).size().items()
        },
        "languages": int(people.loc[people["source"] == "wikidata", "language"].nunique()),
    }


def load_screening_result(data_dir: Path, datasets: Sequence[str] = ()) -> ScreeningResult:
    sp, op = ScreeningPaths(data_dir), OfacPaths(data_dir)
    metrics = _json(sp.metrics_file, "screening-bench")
    tables = {
        name: pq.read_table(sp.eval_table(name)).to_pandas()
        for name in ("thresholds", "breakdown", "false_alert_patterns", "score_histogram")
    }
    summaries = {}
    for dataset in datasets:
        path = DatasetPaths(data_dir, dataset).gold_dir / "screening" / "summary.json"
        summaries[dataset] = _json(path, f"screen --dataset {dataset}")
    return ScreeningResult(
        metrics=metrics,
        config=_json(sp.config_file, "screening-bench"),
        tables=tables,
        ofac_manifest=_json(op.manifest, "ofac-download"),
        ofac_quality=_json(op.quality_report, "ofac-ingest"),
        names_manifest=_json(NamePaths(data_dir).manifest, "names-download"),
        name_counts=name_source_counts(data_dir),
        datasets=summaries,
    )


# Figures ---------------------------------------------------------------------------------------


def _figure(nrows: int, ncols: int, width: float, height: float, title: str):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.99, 0.005, SOURCE_NOTE, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    return fig, axes


def figure_workload_curve(r: ScreeningResult, path: Path) -> Path:
    fig, axes = _figure(
        1, 2, 12, 4.6, "Held-out bench: recall against the alert workload, by threshold"
    )
    left, right = axes[0][0], axes[0][1]
    for variant, color in VARIANT_COLORS.items():
        curve = r.curve(variant)
        # Thresholds without any false alert have no place on a log axis.
        curve = curve[curve["population_alerts_per_10k"] > 0]
        x = curve["population_alerts_per_10k"]
        left.plot(x, curve["recall"], color=color, linewidth=2, label=VARIANT_NAMES[variant])
        chosen = curve[np.isclose(curve["threshold"], r.threshold(variant))]
        left.scatter(
            chosen["population_alerts_per_10k"],
            chosen["recall"],
            s=60,
            facecolors="none",
            edgecolors=color,
            linewidths=1.5,
            zorder=3,
        )
        left.annotate(
            f"{r.threshold(variant):.2f}",
            (
                float(chosen["population_alerts_per_10k"].iloc[0]),
                float(chosen["recall"].iloc[0]),
            ),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=7,
            color=color,
        )
    left.set_xscale("log")
    left.set_xlabel("false alerts per 10,000 screened population names (log)")
    left.set_ylabel("recall of perturbed listed names")
    left.set_title("recall and workload (circles: thresholds chosen on tuning)", loc="left")
    left.legend(loc="lower right")
    curve = r.curve("with_attributes")
    for category in (*POPULATION_KINDS, *HARD_KINDS):
        right.plot(
            curve["threshold"],
            curve[f"{category}_alerts_per_10k"].where(lambda v: v > 0),
            color=CATEGORY_COLORS[category],
            linewidth=1.6,
            linestyle="--" if category in HARD_KINDS else "-",
            label=CATEGORY_NAMES[category],
        )
    right.axvline(r.threshold("with_attributes"), color=INK, linewidth=0.8)
    right.set_yscale("log")
    right.set_xlabel("threshold (name and attributes)")
    right.set_ylabel("false alerts per 10,000 names (log)")
    right.set_title("false alerts by kind of negative", loc="left")
    right.legend(loc="upper right", fontsize=6.5)
    return _save(fig, path)


def figure_threshold_metrics(r: ScreeningResult, path: Path) -> Path:
    fig, axes = _figure(
        1, 1, 8.5, 4.4, "Held-out bench: precision, recall and F1 by threshold (bench mix)"
    )
    ax = axes[0][0]
    for variant, color in VARIANT_COLORS.items():
        curve = r.curve(variant)
        ax.plot(curve["threshold"], curve["recall"], color=color, linewidth=2)
        ax.plot(curve["threshold"], curve["precision"], color=color, linewidth=1.2, linestyle="--")
        ax.plot(curve["threshold"], curve["f1"], color=color, linewidth=1, linestyle=":")
        ax.plot([], [], color=color, linewidth=2, label=VARIANT_NAMES[variant])
    ax.plot([], [], color=SECONDARY, linewidth=2, label="recall")
    ax.plot([], [], color=SECONDARY, linewidth=1.2, linestyle="--", label="precision")
    ax.plot([], [], color=SECONDARY, linewidth=1, linestyle=":", label="F1")
    ax.axvline(r.threshold("with_attributes"), color=INK, linewidth=0.8)
    ax.set_ylim(0.5, 1.005)
    ax.set_xlabel("threshold")
    ax.legend(loc="lower left")
    return _save(fig, path)


def figure_recall_breakdown(r: ScreeningResult, path: Path) -> Path:
    b = r.tables["breakdown"]
    b = b[b["point"] == "target_recall"]
    groups = {
        "perturbation": [p for p in PERTURBATIONS if p in set(b["group"])],
        "entity_type": ["individual", "entity", "vessel", "aircraft"],
    }
    fig, axes = _figure(
        1, 2, 12, 5.2, "Held-out recall at the chosen thresholds, by perturbation and entity type"
    )
    for ax, (by, order) in zip(axes[0], groups.items(), strict=True):
        rows = b[b["by"] == by]
        order = [g for g in order if g in set(rows["group"])]
        y = np.arange(len(order))
        for i, (variant, color) in enumerate(VARIANT_COLORS.items()):
            values = rows[rows["variant"] == variant].set_index("group").reindex(order)
            ax.barh(
                y + (i - 0.5) * 0.38,
                values["recall"],
                height=0.36,
                color=color,
                label=VARIANT_NAMES[variant],
            )
            if i == 0:
                ax.scatter(
                    values["blocking_recall"],
                    y,
                    marker="|",
                    s=160,
                    color=INK,
                    zorder=3,
                    label="entry among the candidates",
                )
        ax.set_yticks(y, order)
        ax.invert_yaxis()
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("recall")
        ax.set_title(by.replace("_", " "), loc="left")
    axes[0][0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7)
    return _save(fig, path)


def figure_score_distributions(r: ScreeningResult, path: Path) -> Path:
    h = r.tables["score_histogram"]
    h = h[h["variant"] == "with_attributes"]
    fig, axes = _figure(
        1, 1, 12, 4.6, "Held-out bench: the deciding score of each query, by kind (shares)"
    )
    ax = axes[0][0]
    for category, color in CATEGORY_COLORS.items():
        rows = h[h["category"] == category].sort_values("bin_low")
        if rows.empty:
            continue
        share = rows["queries"] / max(rows["queries"].sum(), 1)
        centres = (rows["bin_low"] + rows["bin_high"]) / 2
        ax.plot(
            centres,
            share.where(share > 0),
            color=color,
            linewidth=1.6,
            linestyle="--" if category in HARD_KINDS else "-",
            marker="o",
            ms=2.5,
            label=CATEGORY_NAMES[category],
        )
    ax.axvline(r.threshold("with_attributes"), color=INK, linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("score (positives: own entry; negatives: best entry); name and attributes")
    ax.set_ylabel("share of the kind's queries (log)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    return _save(fig, path)


FIGURE_BUILDERS = {
    "screening_workload_curve": figure_workload_curve,
    "screening_threshold_metrics": figure_threshold_metrics,
    "screening_recall_breakdown": figure_recall_breakdown,
    "screening_score_distributions": figure_score_distributions,
}


def render_screening_report(data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> list[Path]:
    result = load_screening_result(data_dir, datasets)
    _style()
    plt.rcParams["figure.facecolor"] = SURFACE
    written = [
        builder(result, docs_dir / "figures" / f"{name}.png")
        for name, builder in FIGURE_BUILDERS.items()
    ]
    from fincrime.screening_writeup import write_screening_doc

    written.append(write_screening_doc(result, docs_dir / "screening.md"))
    return written
