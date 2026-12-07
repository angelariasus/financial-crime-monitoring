"""Charts, ``docs/validation.md``, the findings register and the model cards, from the
aggregates of ``fincrime validate``, ``validate-runs``, ``validate-transfer`` and the detectors'
own artefacts.

``fincrime validation-report --dataset HI-Small HI-Medium LI-Small`` reads, per dataset,
``gold/validation/*.json`` and ``gold/validation/runs/*.json`` (a dataset with only a transfer
run, such as LI-Small, appears in the robustness section), and writes:

* PNG charts to ``docs/figures/validation_*.png``;
* ``docs/validation.md``;
* ``docs/validation_findings.yaml``: the findings register (``fincrime.validation_findings``);
* ``docs/model_cards/*.md`` (``fincrime.model_cards``).

Only aggregates are read and drawn: no transaction, account or individual score.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from fincrime.datasets import DatasetPaths
from fincrime.report import INK, MUTED, SECONDARY, SURFACE, _figure, _save, _style
from fincrime.scenarios import TYPOLOGIES, UNTYPED
from fincrime.validation_stats import PSI_MAJOR, PSI_MODERATE

log = logging.getLogger(__name__)

PART_NAMES = (
    "performance",
    "stability",
    "below_the_line",
    "coverage",
    "dollars",
    "leakage",
    "open_items",
)
VALIDATION_FIGURES = (
    "validation_out_of_time",
    "validation_stability",
    "validation_below_line",
    "validation_coverage",
    "validation_dollars",
    "validation_seeds",
    "validation_transfer",
)
DETECTOR_COLORS = {
    "champion": "#6250d6",
    "gnn": "#1baf7a",
    "stack": "#eb6834",
    "rules": "#898781",
    "queue": "#2a78d6",
    "stream": "#d6338a",
}
DETECTOR_NAMES = {
    "rules_configured": "rules, configured thresholds",
    "rules_chosen": "rules, chosen thresholds",
    "champion_best_f1": "LightGBM, best-F1 threshold",
    "champion_budget_100": "LightGBM, 100 per 10k (case trigger)",
    "gnn_best_f1": "GNN, best-F1 threshold",
    "stack_best_f1": "LightGBM + GNN, best-F1 threshold",
    "queue": "case queue, 100 cases a day",
    "stream": "streaming alerts",
}
SPLIT_COLORS = {"validation": "#86b6ef", "test": "#1c5cab", "tail": MUTED}
HEAT = LinearSegmentedColormap.from_list(
    "recall", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


class MissingValidationError(FileNotFoundError):
    """A dataset has no validation artefacts yet."""


@dataclass
class Validation:
    """Everything the validation wrote for one dataset."""

    dataset: str
    paths: DatasetPaths
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    champion: dict[str, Any] | None = None
    transfers: dict[str, dict[str, Any]] = field(default_factory=dict)
    gnn: dict[str, Any] | None = None
    stack: dict[str, Any] | None = None
    rules: dict[str, Any] | None = None
    features: dict[str, Any] | None = None
    splits: dict[str, Any] | None = None

    def part(self, name: str) -> dict[str, Any]:
        return self.parts.get(name) or {}

    @property
    def full(self) -> bool:
        """Whether the dataset went through the whole validation (not only a transfer)."""
        return "performance" in self.parts


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_validation(data_dir: Path, dataset: str) -> Validation:
    paths = DatasetPaths(data_dir, dataset)
    directory = paths.gold_dir / "validation"
    if not directory.exists():
        raise MissingValidationError(f"{directory} not found; run: fincrime validate")
    v = Validation(dataset, paths)
    for name in PART_NAMES:
        if (document := _read(directory / f"{name}.json")) is not None:
            v.parts[name] = document
    for path in sorted((directory / "runs").glob("*.json")):
        v.runs[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(directory.glob("transfer-*.json")):
        v.transfers[path.stem.removeprefix("transfer-")] = json.loads(path.read_text("utf-8"))
    if paths.latest_model_file.exists():
        run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
        v.champion = _read(paths.model_run_dir(run) / "metrics.json")
    latest = paths.gold_dir / "gnn" / "latest.json"
    if latest.exists():
        run = json.loads(latest.read_text(encoding="utf-8"))["run"]
        v.gnn = _read(paths.gold_dir / "gnn" / run / "metrics.json")
        v.stack = _read(paths.gold_dir / "gnn" / run / "stack.json")
    v.rules = _read(paths.rules_evaluation_file)
    v.features = _read(paths.features_file)
    v.splits = _read(paths.splits_file)
    return v


# Figures --------------------------------------------------------------------------------------


def _full(validations: Sequence[Validation]) -> list[Validation]:
    return [v for v in validations if v.full]


def figure_out_of_time(validations: Sequence[Validation], path: Path) -> Path:
    full = _full(validations)
    _style()
    fig, axes = _figure(
        1, max(1, len(full)), 6.0 * max(1, len(full)), 4.2, "Out-of-time PR-AUC by day"
    )
    for ax, v in zip(axes[0], full, strict=False):
        detectors = v.part("performance").get("detectors", {})
        labels: list[str] = []
        for offset, (name, entry) in enumerate(detectors.items()):
            xs, ys = [], []
            for split in ("validation", "test"):
                for day in entry["splits"].get(split, {}).get("days", []):
                    if day["pr_auc"] is None:
                        continue
                    label = f"{day['day'][5:]}\n{'val' if split == 'validation' else split}"
                    if label not in labels:
                        labels.append(label)
                    xs.append(labels.index(label))
                    ys.append(day["pr_auc"])
            color = DETECTOR_COLORS.get(name, INK)
            ax.plot(np.array(xs) + 0.08 * offset, ys, "o-", color=color, label=name, ms=4, lw=1)
            for split, x in (("validation", -0.9), ("test", len(labels) + 0.1)):
                s = entry["splits"].get(split)
                if not s or not s.get("intervals"):
                    continue
                low, high = s["intervals"]["pr_auc"]
                ax.errorbar(
                    x + 0.12 * offset,
                    s["pr_auc"],
                    yerr=[[s["pr_auc"] - low], [high - s["pr_auc"]]],
                    fmt="s",
                    color=color,
                    ms=5,
                    capsize=2,
                )
        ax.set_xticks(
            [-0.9, *range(len(labels)), len(labels) + 0.1],
            ["validation\n(95% CI)", *labels, "test\n(95% CI)"],
            fontsize=7,
        )
        ax.set_ylabel("PR-AUC")
        ax.set_ylim(0, 1)
        ax.set_title(v.dataset)
        ax.legend(loc="lower left", fontsize=7)
    return _save(fig, path)


def figure_stability(validations: Sequence[Validation], path: Path, top: int = 15) -> Path:
    full = _full(validations)
    _style()
    fig, axes = _figure(
        1,
        max(1, len(full)),
        6.0 * max(1, len(full)),
        5.6,
        "Stability, train to test (PSI; the score and the champion's top features by gain)",
    )
    for ax, v in zip(axes[0], full, strict=False):
        st = v.part("stability")
        if not st:
            continue
        gain = st["gain_share"]
        names = sorted(gain, key=lambda k: -gain[k])[:top]
        rows = [("score (deciles)", st["score"]["psi"].get("train->test", {}).get("psi"))]
        rows.append(("score (alert bins)", st["decision"]["psi"].get("train->test", {}).get("psi")))
        rows += [(n, st["features"][n].get("train->test", {}).get("psi")) for n in names]
        values = [min(r[1] or 0, 3.0) for r in rows]
        colors = [
            "#1c5cab" if i < 2 else ("#d6338a" if (r[1] or 0) >= PSI_MAJOR else MUTED)
            for i, r in enumerate(rows)
        ]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, values, color=colors)
        for yi, (_, raw) in zip(y, rows, strict=True):
            if raw is not None and raw > 3.0:
                ax.text(3.0, yi, f" {raw:.1f}", va="center", fontsize=6, color=SECONDARY)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
        for x in (PSI_MODERATE, PSI_MAJOR):
            ax.axvline(x, color=SECONDARY, lw=0.8, ls="--")
        ax.set_xlim(0, 3.3)
        ax.set_xlabel("PSI, train to test (capped at 3)")
        ax.set_title(v.dataset)
    return _save(fig, path)


def figure_below_line(validations: Sequence[Validation], path: Path) -> Path:
    full = _full(validations)
    points = ("best_f1", "budget_10", "budget_100")
    _style()
    fig, axes = _figure(
        len(full) or 1,
        len(points),
        4.2 * len(points),
        3.4 * max(1, len(full)),
        "Below the line: laundering rate in bands under each threshold (test, 95% Wilson)",
    )
    for row, v in enumerate(full):
        model = v.part("below_the_line").get("model", {})
        for col, point in enumerate(points):
            ax = axes[row][col]
            entry = model.get(point)
            if not entry or "test" not in entry:
                ax.axis("off")
                continue
            test = entry["test"]
            xs = [0] + [b["band"] for b in test["bands"]]
            rates = [test["precision"] or 0] + [b["laundering"]["rate"] or 0 for b in test["bands"]]
            lows = [None] + [b["laundering"]["low"] for b in test["bands"]]
            highs = [None] + [b["laundering"]["high"] for b in test["bands"]]
            ax.bar(xs[:1], rates[:1], color="#6250d6", label="above the threshold")
            ax.bar(xs[1:], rates[1:], color="#86b6ef", label="band below")
            for x, r, lo, hi in zip(xs[1:], rates[1:], lows[1:], highs[1:], strict=True):
                if lo is not None:
                    ax.errorbar(x, r, yerr=[[r - lo], [hi - r]], color=INK, capsize=2, lw=0.8)
            ax.set_xticks(xs, ["above"] + [f"band {x}" for x in xs[1:]], fontsize=7)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("laundering share")
            ax.set_title(f"{v.dataset}, {point.replace('_', ' ')}", fontsize=9)
            if row == 0 and col == 0:
                ax.legend(fontsize=7)
    return _save(fig, path)


def coverage_matrix(v: Validation) -> tuple[list[str], list[str], np.ndarray, list[list[str]]]:
    detectors = v.part("coverage").get("detectors", {})
    columns = [d for d in DETECTOR_NAMES if d in detectors]
    rows = [*TYPOLOGIES, UNTYPED, "attempts"]
    values = np.full((len(rows), len(columns)), np.nan)
    text = [["" for _ in columns] for _ in rows]
    for j, d in enumerate(columns):
        for i, r in enumerate(rows):
            cell = detectors[d].get(r) or {}
            if cell.get("n"):
                values[i, j] = cell["rate"]
                text[i][j] = f"{cell['k']}/{cell['n']}"
    return rows, columns, values, text


def figure_coverage(validations: Sequence[Validation], path: Path) -> Path:
    full = _full(validations)
    _style()
    fig, axes = _figure(
        1,
        max(1, len(full)),
        7.6 * max(1, len(full)),
        5.2,
        "Coverage on test: attempts detected per typology (untyped: transactions)",
    )
    for ax, v in zip(axes[0], full, strict=False):
        rows, columns, values, text = coverage_matrix(v)
        if not columns:
            ax.axis("off")
            continue
        ax.imshow(values, cmap=HEAT, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(len(rows)):
            for j in range(len(columns)):
                if text[i][j]:
                    dark = not np.isnan(values[i, j]) and values[i, j] > 0.6
                    ax.text(
                        j,
                        i,
                        text[i][j],
                        ha="center",
                        va="center",
                        fontsize=6,
                        color=SURFACE if dark else INK,
                    )
        ax.set_xticks(
            range(len(columns)),
            [DETECTOR_NAMES[c] for c in columns],
            rotation=35,
            ha="right",
            fontsize=7,
        )
        ax.set_yticks(
            range(len(rows)), [r if r != UNTYPED else "untyped" for r in rows], fontsize=7
        )
        ax.set_title(v.dataset)
    return _save(fig, path)


def figure_dollars(validations: Sequence[Validation], path: Path) -> Path:
    full = _full(validations)
    _style()
    fig, axes = _figure(
        2,
        max(1, len(full)),
        6.4 * max(1, len(full)),
        7.6,
        "Laundered dollars reached on test (95% cluster bootstrap)",
    )
    for col, v in enumerate(full):
        d = v.part("dollars")
        ax = axes[0][col]
        detectors = [k for k in DETECTOR_NAMES if k in d.get("detectors", {})]
        y = np.arange(len(detectors))[::-1]
        for yi, k in zip(y, detectors, strict=True):
            e = d["detectors"][k]
            share = e["share"] or 0
            ax.errorbar(
                share,
                yi,
                xerr=[[share - (e["low"] or share)], [(e["high"] or share) - share]],
                fmt="o",
                color="#6250d6",
                capsize=2,
            )
        ax.set_yticks(y, [DETECTOR_NAMES[k] for k in detectors], fontsize=7)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("share of laundered dollars")
        ax.set_title(v.dataset)
        ax = axes[1][col]
        for name, color in (("score", "#6250d6"), ("score_times_usd", "#eb6834")):
            rows = d.get("ranking", {}).get(name, [])
            b = [r["budget"] for r in rows]
            ax.plot(
                b,
                [r["recall_usd"] for r in rows],
                "o-",
                color=color,
                label=f"{name.replace('_', ' ')}: dollars",
            )
            ax.plot(
                b,
                [r["recall_transactions"] for r in rows],
                "s--",
                color=color,
                label=f"{name.replace('_', ' ')}: transactions",
            )
        ax.set_xscale("log")
        ax.set_xlabel("alerts per 10,000 (threshold fixed on validation)")
        ax.set_ylabel("recall on test")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7)
    return _save(fig, path)


def figure_seeds(validations: Sequence[Validation], path: Path) -> Path:
    full = _full(validations)
    _style()
    fig, axes = _figure(
        1, 2, 11.0, 4.0, "Run-to-run spread of the champion and the shuffled-label controls"
    )
    ax = axes[0][0]
    for i, v in enumerate(full):
        seeds = (v.part("open_items").get("seeds") or {}).get("runs", [])
        for j, key in enumerate(("validation_pr_auc", "test_pr_auc", "test_best_f1")):
            values = [r[key] for r in seeds if r[key] is not None]
            x = j + 0.25 * i
            ax.scatter(
                [x] * len(values),
                values,
                color=DETECTOR_COLORS["champion"],
                alpha=0.5,
                s=18,
                marker="os"[i % 2],
                label=v.dataset if j == 0 else None,
            )
            champ = [r[key] for r in seeds if r["run"] == "champion"]
            if champ:
                ax.scatter([x], champ, color=INK, marker="_", s=200)
    ax.set_xticks([0.1, 1.1, 2.1], ["validation PR-AUC", "test PR-AUC", "test F1 (best-F1)"])
    ax.set_title("champion protocol, other seeds (bar: the champion)")
    ax.legend(fontsize=7)
    ax = axes[0][1]
    for i, v in enumerate(full):
        controls = (v.part("open_items").get("controls") or {}).get("runs", [])
        for j, key in enumerate(("roc_auc", "within_leaf_density_roc_auc")):
            values = [r[key] for r in controls if r[key] is not None]
            ax.scatter(
                [j + 0.25 * i] * len(values),
                values,
                color="#eb6834",
                alpha=0.6,
                s=18,
                marker="os"[i % 2],
                label=v.dataset if j == 0 else None,
            )
    ax.axhline(0.5, color=SECONDARY, lw=0.8, ls="--")
    ax.set_xticks([0.1, 1.1], ["ROC-AUC", "ROC-AUC within leaf-density deciles"])
    ax.set_ylim(0, 1)
    ax.set_title("shuffled-label controls on validation")
    ax.legend(fontsize=7)
    return _save(fig, path)


def figure_transfer(validations: Sequence[Validation], path: Path) -> Path:
    _style()
    fig, axes = _figure(
        1, 1, 6.4, 4.2, "Precision at fixed alert volumes on test, at a lower prevalence"
    )
    ax = axes[0][0]
    for v in validations:
        for source, t in v.transfers.items():
            test = t["splits"].get("test", {})
            curve = test.get("precision_at_budget", {})
            b = [float(k) for k in curve]
            ax.plot(
                b,
                list(curve.values()),
                "o-",
                color="#eb6834",
                label=f"{v.dataset}, {source} champion unchanged",
            )
            src = next((s for s in validations if s.dataset == source), None)
            if src and src.champion:
                p = src.champion["results"]["main"]["test"]["precision_at_k"]
                ax.plot(
                    [float(k) for k in p],
                    list(p.values()),
                    "o-",
                    color="#6250d6",
                    label=f"{source}, its champion",
                )
                ratio = t["prevalence"].get("test", 0) / (
                    src.champion["results"]["main"]["test"]["laundering"]
                    / src.champion["results"]["main"]["test"]["transactions"]
                )
                ax.plot(
                    [float(k) for k in p],
                    [x * ratio for x in p.values()],
                    ":",
                    color="#6250d6",
                    label=f"{source} precision x prevalence ratio",
                )
        if v.champion and not v.full and v.transfers:
            p = v.champion["results"]["main"]["test"]["precision_at_k"]
            ax.plot(
                [float(k) for k in p],
                list(p.values()),
                "s--",
                color="#1baf7a",
                label=f"{v.dataset}, separate model retrained on it",
            )
    ax.set_xscale("log")
    ax.set_xlabel("alerts per 10,000 test transactions")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    return _save(fig, path)


FIGURE_BUILDERS = {
    "validation_out_of_time": figure_out_of_time,
    "validation_stability": figure_stability,
    "validation_below_line": figure_below_line,
    "validation_coverage": figure_coverage,
    "validation_dollars": figure_dollars,
    "validation_seeds": figure_seeds,
    "validation_transfer": figure_transfer,
}


def first_run_dir(data_dir: Path) -> Path:
    """Where the validation as first run is kept: a copy of its ``gold`` JSON files, made
    before the findings were fixed, so that the register can show what was found."""
    return data_dir / "baseline"


def render_validation_report(
    data_dir: Path,
    datasets: Sequence[str],
    docs_dir: Path,
    first_run: Path | None = None,
) -> list[Path]:
    """The charts, ``validation.md``, the findings register and the model cards.

    The findings and their severity come from the validation as first run (``first_run``,
    default ``first_run_dir``; the current artefacts when it does not exist); everything else,
    and the re-check of each finding, from the current artefacts."""
    from fincrime.model_cards import write_model_cards
    from fincrime.validation_findings import findings, resolve, write_register
    from fincrime.validation_writeup import write_validation_doc

    validations = [load_validation(data_dir, d) for d in datasets]
    written = [
        builder(validations, docs_dir / "figures" / f"{name}.png")
        for name, builder in FIGURE_BUILDERS.items()
    ]
    first = first_run if first_run is not None else first_run_dir(data_dir)
    found = (first / "lake").exists() and all(
        (DatasetPaths(first, d).gold_dir / "validation").exists() for d in datasets
    )
    originals = [load_validation(first, d) for d in datasets] if found else validations
    register = resolve(findings(originals), validations, first_run=found)
    written.append(write_register(register, docs_dir / "validation_findings.yaml"))
    written.append(write_validation_doc(validations, register, docs_dir / "validation.md"))
    written += write_model_cards(validations, register, docs_dir / "model_cards")
    return written
