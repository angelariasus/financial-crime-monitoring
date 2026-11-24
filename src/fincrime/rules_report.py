"""Charts and ``docs/rules.md`` from the gold aggregates of the rules evaluation.

``fincrime rules-report --dataset HI-Small HI-Medium`` reads, for each dataset,
``gold/rules/eval/`` and ``gold/rules/evaluation.json`` (``fincrime rules-eval``),
``gold/rules/run.json`` (``fincrime rules``) and, when present, the profile summary; it writes
PNG charts to ``docs/figures/`` and the write-up to ``docs/rules.md``. Only aggregates are read:
no transaction, account or alert appears in the output. Every number is computed on each run.
"""

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fincrime import writeup
from fincrime.datasets import DatasetPaths
from fincrime.report import (
    DATASET_COLORS,
    INK,
    MUTED,
    SECONDARY,
    SEQUENTIAL,
    MissingProfileError,
    Profile,
    _figure,
    _save,
    _style,
    load_profile,
)
from fincrime.rules_eval import ALL, BEST_F1, CHOSEN, CONFIGURED, EVAL_TABLES
from fincrime.scenarios import TYPOLOGIES, UNTYPED, RuleSet
from fincrime.writeup import n, pct, table

log = logging.getLogger(__name__)

RULE_FIGURES = ("rules_tuning_curves", "rules_budget_curve", "rules_typology_recall")
COLUMNS = (*TYPOLOGIES, UNTYPED)
WEAK_RECALL = 0.3  # test recall below which a typology is called a blind spot


@dataclass
class RulesResult:
    """The rules aggregates of one dataset."""

    dataset: str
    tables: dict[str, pd.DataFrame]
    evaluation: dict[str, Any]
    run: dict[str, Any]
    profile: Profile | None

    def metrics(self, split: str, point: str, scenario_id: str = ALL) -> pd.Series | None:
        m = self.tables["metrics"]
        rows = m[
            (m["split"] == split)
            & (m["operating_point"] == point)
            & (m["scenario_id"] == scenario_id)
        ]
        return None if rows.empty else rows.iloc[0]

    def typology(self, split: str, point: str, scenario_id: str = ALL) -> pd.DataFrame:
        t = self.tables["typology_recall"]
        return t[
            (t["split"] == split)
            & (t["operating_point"] == point)
            & (t["scenario_id"] == scenario_id)
        ].set_index("typology")

    @property
    def chosen(self) -> dict[str, float | None]:
        return {c["scenario_id"]: c["chosen_value"] for c in self.evaluation["chosen"]}


def load_rules_result(data_dir: Path, dataset: str) -> RulesResult:
    paths = DatasetPaths(data_dir, dataset)
    for path, command in (
        (paths.rules_run_file, "rules"),
        (paths.rules_evaluation_file, "rules-eval"),
    ):
        if not path.exists():
            raise MissingProfileError(
                f"{path} not found; run: fincrime {command} --dataset {dataset}"
            )
    tables = {name: pd.read_parquet(paths.rules_eval_table(name)) for name in EVAL_TABLES}
    try:
        profile = load_profile(data_dir, dataset)
    except MissingProfileError:
        profile = None
    return RulesResult(
        dataset,
        tables,
        json.loads(paths.rules_evaluation_file.read_text(encoding="utf-8")),
        json.loads(paths.rules_run_file.read_text(encoding="utf-8")),
        profile,
    )


# Formatting ----------------------------------------------------------------------------------


def num(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{float(value):,.{digits}f}"


def value_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "off"
    value = float(value)
    return f"{value:,.0f}" if value >= 100 or value.is_integer() else f"{value:g}"


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


# Figures -------------------------------------------------------------------------------------


def figure_tuning_curves(results: Sequence[RulesResult], rules: RuleSet, path: Path) -> Path:
    scenarios = [s.id for s in rules.enabled]
    ncols = 4
    nrows = math.ceil(len(scenarios) / ncols)
    names = ", ".join(r.dataset for r in results)
    fig, axes = _figure(
        nrows,
        ncols,
        4.2 * ncols,
        3.3 * nrows,
        f"Rules on the validation split: recall against alert volume, per scenario - {names}",
    )
    for ax in axes.flat[len(scenarios) :]:
        ax.set_visible(False)
    for ax, sid in zip(axes.flat, scenarios, strict=False):
        parameter = rules.scenario(sid).tuning.parameter
        for i, result in enumerate(results):
            sweep = result.tables["sweep"]
            rows = sweep[(sweep["scenario_id"] == sid) & (sweep["alerts"] > 0)]
            rows = rows.sort_values("alerts_per_10k")
            if rows.empty:
                continue
            color = DATASET_COLORS[i]
            x = rows["alerts_per_10k"]
            ax.plot(x, rows["attempt_recall"], color=color, linewidth=1.8, marker="o", ms=3)
            ax.plot(x, rows["transaction_recall"], color=color, linewidth=1, linestyle="--")
            for flag, marker, size in (("configured", "x", 40), ("chosen", "o", 70)):
                point = rows[rows[flag]]
                ax.scatter(
                    point["alerts_per_10k"],
                    point["attempt_recall"],
                    marker=marker,
                    s=size,
                    facecolors="none" if marker == "o" else color,
                    edgecolors=color if marker == "o" else None,
                    color=color if marker == "x" else None,
                    linewidths=1.5,
                    zorder=3,
                )
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_title(sid, loc="left")
        ax.set_xlabel(f"alerts per 10,000 transactions (sweeping {parameter})", fontsize=7)
    first = axes.flat[0]
    for i, result in enumerate(results):
        first.plot([], [], color=DATASET_COLORS[i], linewidth=1.8, label=result.dataset)
    first.plot([], [], color=SECONDARY, linewidth=1.8, label="attempt recall")
    first.plot([], [], color=SECONDARY, linewidth=1, linestyle="--", label="transaction recall")
    first.scatter([], [], marker="x", color=SECONDARY, label="configured")
    first.scatter([], [], marker="o", facecolors="none", edgecolors=SECONDARY, label="chosen")
    first.legend(loc="upper left", fontsize=6)
    return _save(fig, path)


def figure_budget_curve(results: Sequence[RulesResult], path: Path) -> Path:
    names = ", ".join(r.dataset for r in results)
    fig, axes = _figure(
        1, 2, 11, 4.4, f"All scenarios together on the validation split, by alert budget - {names}"
    )
    left, right = axes[0][0], axes[0][1]
    for i, result in enumerate(results):
        curve = result.tables["budget_curve"].sort_values("budget_alerts_per_10k")
        x = curve["budget_alerts_per_10k"]
        color = DATASET_COLORS[i]
        left.plot(x, curve["attempt_recall"], color=color, linewidth=2, marker="o", ms=3)
        left.plot(x, curve["transaction_recall"], color=color, linewidth=1.2, linestyle="--")
        left.plot(x, curve["untyped_transaction_recall"], color=color, linewidth=1, linestyle=":")
        right.plot(x, curve["transaction_precision"], color=color, linewidth=2, marker="o", ms=3)
        right.plot(x, curve["transaction_f1"], color=color, linewidth=1.2, linestyle="--")
    budget = results[0].evaluation["budget_alerts_per_10k"]
    for ax in (left, right):
        ax.axvline(budget, color=INK, linewidth=0.8)
        ax.annotate(
            "chosen budget",
            (budget, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -10),
            textcoords="offset points",
            fontsize=7,
            color=SECONDARY,
        )
        ax.set_xscale("log")
        ax.set_xlabel("alert budget: alerts per 10,000 validation transactions")
    left.set_ylim(0, 1)
    left.set_title("recall", loc="left")
    right.set_title("transaction precision and F1", loc="left")
    for i, result in enumerate(results):
        left.plot([], [], color=DATASET_COLORS[i], linewidth=2, label=result.dataset)
    left.plot([], [], color=SECONDARY, linewidth=2, label="attempts")
    left.plot([], [], color=SECONDARY, linewidth=1.2, linestyle="--", label="transactions")
    left.plot([], [], color=SECONDARY, linewidth=1, linestyle=":", label="untyped transactions")
    left.legend(loc="upper left")
    right.plot([], [], color=SECONDARY, linewidth=2, label="precision")
    right.plot([], [], color=SECONDARY, linewidth=1.2, linestyle="--", label="F1")
    right.legend(loc="upper right")
    return _save(fig, path)


def _recall_by_typology(rows: pd.DataFrame) -> list[float]:
    values = []
    for t in COLUMNS:
        if t not in rows.index:
            values.append(np.nan)
            continue
        column = "transaction_recall" if t == UNTYPED else "attempt_recall"
        values.append(rows.loc[t, column])
    return [np.nan if _missing(v) else float(v) for v in values]


def figure_typology_recall(results: Sequence[RulesResult], rules: RuleSet, path: Path) -> Path:
    names = ", ".join(r.dataset for r in results)
    fig, axes = _figure(
        len(results),
        2,
        13,
        4.6 * len(results),
        f"Recall by typology (attempts; untyped: transactions) - {names}",
    )
    scenarios = [s.id for s in rules.enabled]
    for row, result in enumerate(results):
        heat, bars = axes[row][0], axes[row][1]
        grid = np.array(
            [
                _recall_by_typology(result.typology("validation", CONFIGURED, sid))
                for sid in scenarios
            ]
        )
        heat.imshow(np.nan_to_num(grid), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        heat.set_xticks(range(len(COLUMNS)), COLUMNS, rotation=30, ha="right", fontsize=7)
        heat.set_yticks(range(len(scenarios)), scenarios, fontsize=7)
        heat.grid(False)
        for (i, j), value in np.ndenumerate(grid):
            if not np.isnan(value):
                heat.text(
                    j,
                    i,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="#ffffff" if value > 0.55 else INK,
                )
        heat.set_title(
            f"{result.dataset}: each scenario at its configured threshold, validation", loc="left"
        )
        positions = np.arange(len(COLUMNS))
        width = 0.4
        for offset, (split, color) in enumerate(
            (("validation", MUTED), ("test", DATASET_COLORS[row]))
        ):
            values = _recall_by_typology(result.typology(split, CHOSEN))
            bars.bar(
                positions + (offset - 0.5) * width,
                values,
                width=width * 0.9,
                color=color,
                label=split,
            )
        bars.set_xticks(positions, COLUMNS, rotation=30, ha="right", fontsize=7)
        bars.set_ylim(0, 1)
        bars.set_title(f"{result.dataset}: all scenarios at the chosen thresholds", loc="left")
        bars.legend(loc="upper right")
    return _save(fig, path)


FIGURE_BUILDERS = {
    "rules_tuning_curves": lambda results, rules, path: figure_tuning_curves(results, rules, path),
    "rules_budget_curve": lambda results, rules, path: figure_budget_curve(results, path),
    "rules_typology_recall": figure_typology_recall,
}


# Write-up ------------------------------------------------------------------------------------


def _row_metrics(m: pd.Series | None) -> list[str]:
    if m is None:
        return ["-"] * 11
    return [
        n(m["alerts"]),
        num(m["alerts_per_10k"]),
        pct(m["alert_precision"]),
        n(m["flagged_transactions"]),
        pct(m["transaction_precision"]),
        pct(m["transaction_recall"]),
        num(m["transaction_f1"], 3),
        pct(m["account_precision"]),
        pct(m["account_recall"]),
        pct(m["attempt_recall"]),
        pct(m["untyped_transaction_recall"]),
    ]


METRIC_HEADER = [
    "alerts",
    "per 10,000",
    "alert precision",
    "flagged transactions",
    "tx precision",
    "tx recall",
    "tx F1",
    "account precision",
    "account recall",
    "attempt recall",
    "untyped tx recall",
]


def section_scenarios(rules: RuleSet) -> str:
    rows = []
    for s in rules.scenarios:
        grid = ", ".join(value_text(v) for v in s.tuning.grid)
        rows.append(
            [
                f"`{s.id}`",
                s.type,
                s.unit,
                str(s.lookback_days),
                f"`{s.tuning.parameter}` ({'at least' if s.direction == 'min' else 'at most'})",
                value_text(s.threshold),
                grid,
                ", ".join(s.typologies),
                s.severity,
            ]
        )
    lines = [
        "## Scenarios",
        "",
        "The scenarios are data: `config/scenarios.yaml`, validated against the schema in"
        " `src/fincrime/scenarios.py`. Each is an instance of a scenario type implemented once"
        " in Spark (`src/fincrime/rules.py`); changing a threshold, a window or a grid is an"
        " edit of the file. Amounts are in US dollars at the rates implied by the data"
        " (`fincrime/fx.py`), and self-transfers never count.",
        "",
        table(
            [
                "id",
                "type",
                "unit",
                "lookback (days)",
                "tuned parameter",
                "configured",
                "grid",
                "targets",
                "severity",
            ],
            rows,
            "lllrlrlll",
        ),
        "",
    ]
    for s in rules.scenarios:
        lines.append(f"- **`{s.id}`** ({s.name}). {s.description}")
    return "\n".join(lines)


def section_facts(results: Sequence[RulesResult], rules: RuleSet) -> str:
    lines = ["## What the data say, and how the scenarios use it", ""]
    for r in results:
        p = r.profile
        if p is None:
            continue
        typed_ach, untyped_ach = writeup.ach_shares(p)
        hd = writeup.high_degree(p)
        cross = p.summary["cross_currency"]
        lines.append(
            f"- **{r.dataset}.** {n(cross['laundering'])} of {n(cross['transactions'])} transfers"
            f" that change currency are laundering; {pct(typed_ach)} of the laundering in listed"
            f" attempts is paid by ACH (and {pct(untyped_ach)} of the untyped); the"
            f" {n(hd['accounts'])} accounts with at least {n(hd['threshold'])} counterparties send"
            f" {pct(hd['untyped_share'])} of the untyped laundering and {n(hd['typed'])} typed"
            f" laundering transfers. The engine finds {n(r.run['high_degree_accounts'])}"
            f" high-degree accounts (at least"
            f" {n(r.run['high_degree_min_counterparties'])} counterparties in train)."
        )
    lines += [
        "",
        "The scenarios are designed around these facts, and the facts limit what any rule can"
        " show here:",
        "",
        "- **No transfer of laundering changes currency**, so `currency_conversion` looks for an"
        " account that is paid in one currency and then pays out in another, never at a single"
        " transfer.",
        "- **Typed laundering is all ACH.** ACH appears only as a segment of the two corridor"
        " scenarios (`ach_cross_bank_large`, `ach_new_payee`); a rule on ACH alone would flag"
        " every typed transfer and millions of licit ones. On real data ACH would carry no such"
        " guarantee, so the corridor scenarios' recall here is an upper bound of what the format"
        " is worth.",
        "- **High-degree accounts produce much of the untyped laundering.** They are a segment"
        " computed from the train split. Account scenarios leave them out (they would alert on"
        " the same few accounts every day), the cycle search never goes through them, and"
        " `high_degree_large_transfer` ranks their transfers by amount instead.",
        "- These facts come from the whole file (the exploratory analysis in"
        " [eda.md](eda.md)), test split included. Using them to shape scenarios is a mild"
        " optimism; no threshold was set from them: thresholds are chosen on the validation"
        " split only.",
    ]
    return "\n".join(lines)


def section_engine(results: Sequence[RulesResult], rules: RuleSet) -> str:
    cycle = next((s for s in rules.scenarios if s.type == "cycle"), None)
    timing_rows = [
        [
            r.dataset,
            num(r.run["timings_s"].get("prepare")),
            num(
                sum(
                    v
                    for k, v in r.run["timings_s"].items()
                    if k not in ("prepare", "alerts", "total")
                )
            ),
            num(r.run["timings_s"].get("cycle")),
            num(r.run["timings_s"].get("total")),
            num(r.evaluation["timings_s"].get("total")),
        ]
        for r in results
    ]
    lines = [
        "## The engine",
        "",
        "`fincrime rules --dataset <name>` runs every enabled scenario on the validation, test"
        " and tail splits (or those given with `--split`) and writes two tables, partitioned by"
        " split and scenario:",
        "",
        "- `gold/alerts/`: the alerts at the operating thresholds (`--thresholds config`, the"
        " default, or `--thresholds tuned`, those chosen by `rules-eval`);",
        "- `gold/rules/candidates/`: every candidate down to the most permissive value of each"
        " scenario's grid, with its score. This is what tuning sweeps and the below-the-line"
        " population.",
        "",
        "Each alert has `alert_id`, `scenario_id`, `unit`, `severity`, `account_key` (account"
        " alerts) or `transaction_id` (transaction alerts), `window_start` and `window_end`,"
        " `alert_time` (its latest transaction), `score` and `score_parameter`, `metrics` (what"
        " the rule measured) and `transaction_ids`, the transactions that caused it.",
        "",
        "- **No labels.** The engine reads silver transactions through a fixed column list"
        " without `is_laundering`, and never reads the patterns file; the high-degree segment"
        " is computed from the transactions of the train split. A test checks the column list"
        " and the module's code.",
        "- **Time.** Monitoring is a daily batch: an evaluation point is the end of each day, or"
        " the end of a split when it ends inside a day. An account scenario looks at the rows"
        " of the previous `lookback_days` days seen by then, and raises a candidate only if a"
        " row behind it is new at that point, so ongoing activity is alerted again only when"
        " something new joins it. A split's alerts never depend on a later row: validation is"
        " not informed by test. Cycles are alerted when their last transfer happens,"
        " transaction scenarios when the transfer happens.",
        "- **Repeated alerts.** An account active for several days can be alerted on several"
        " days by the same scenario; grouping alerts into cases is left to case management.",
    ]
    if cycle is not None:
        p = cycle.parameters
        lines.append(
            f"- **Cycles** are time-ordered simple cycles of {p.min_hops} to {p.max_hops} hops that"
            f" close within {cycle.lookback_days} days. A hop is one day's transfers from one"
            " account to another, summed. Accounts that do not both send and receive are removed,"
            " repeatedly until none is left (they cannot lie on a cycle); paths are then extended"
            " one hop at a time with bounded joins. Time order is checked with"
            " each hop's first and last transfer, which is a slight approximation within a day."
            " High-degree accounts are excluded from paths. With these bounds the search is a"
            " small part of the run on both datasets, so no tighter constraint was needed."
        )
    lines += [
        "",
        "Run times (seconds, in the container: 24 cores, 8 GB heap):",
        "",
        table(
            ["dataset", "prepare", "all scenarios", "of which cycles", "rules total", "rules-eval"],
            timing_rows,
        ),
    ]
    return "\n".join(lines)


def section_method(results: Sequence[RulesResult]) -> str:
    budget = results[0].evaluation["budget_alerts_per_10k"]
    lines = [
        "## Evaluation and tuning",
        "",
        "`fincrime rules-eval --dataset <name>` scores the candidates with the evaluation units"
        " of `fincrime.splits` (see [eda.md](eda.md)):",
        "",
        "- *transaction*: flagged when an alert of the split links it and it falls in the split"
        " (an alert's earlier context does not count); precision, recall and F1;",
        "- *account*: flagged when a flagged transaction touches it; laundering if it sent or"
        " received laundering in the split;",
        "- *attempt*: detected when one of its transactions in the split is flagged. Attempts"
        " are all laundering, so they have recall only, by typology; untyped laundering has no"
        " attempt and is scored on its transactions;",
        "- *alert precision*: the share of alerts that link at least one laundering"
        " transaction; *alerts per 10,000* uses the split's transactions.",
        "",
        "**Above and below the line.** Each scenario's tuned parameter is swept over its grid"
        " on the validation split; the candidates between the configured threshold and the"
        " most permissive grid value are the below-the-line population, kept with their scores.",
        "",
        f"**Choosing the operating point.** All scenarios share one budget, {num(budget, 0)}"
        " alerts per 10,000 validation transactions, close to the share of transactions that"
        " are laundering. Starting with every scenario off, the allocation repeatedly relaxes"
        " the one scenario whose move to a more permissive grid value, within the budget,"
        " detects the most validation attempts not yet detected by any scenario per extra"
        " alert; moves that detect no new attempt are ranked by new laundering transactions per"
        " extra alert; it stops when no move detects anything new. A scenario can stay off."
        " Test is scored once, at the chosen thresholds; the tail at the same thresholds,"
        " apart. The same allocation at other budgets gives the budget curve (validation"
        " only); the budget whose validation F1 is highest is also scored on test, as the point"
        " to compare with published F1 scores.",
        "",
        "Greedy allocation is not guaranteed optimal, and attempt recall as the objective"
        " values untyped laundering only once attempts stop gaining; both are stated choices,"
        " not findings.",
    ]
    return "\n".join(lines)


def section_results(r: RulesResult, rules: RuleSet) -> str:
    splits = r.evaluation["splits"]
    lines = [f"### {r.dataset}", ""]
    rows = [
        [
            name,
            n(splits.get(name, {}).get("transactions")),
            n(splits.get(name, {}).get("laundering")),
            n(splits.get(name, {}).get("attempts")),
            *_row_metrics(r.metrics(name, point)),
        ]
        for name, point in (
            ("validation", CONFIGURED),
            ("validation", CHOSEN),
            ("test", CHOSEN),
            ("tail", CHOSEN),
        )
        if name in splits
    ]
    labels = {0: "validation, configured", 1: "validation, chosen", 2: "test, chosen"}
    for i, row in enumerate(rows):
        row[0] = labels.get(i, "tail, chosen")
    lines += [
        "All scenarios together:",
        "",
        table(
            ["split, thresholds", "transactions", "laundering", "attempts", *METRIC_HEADER], rows
        ),
        "",
    ]
    best_budget = r.evaluation.get("best_f1_budget_alerts_per_10k")
    best = [
        [split, *_row_metrics(r.metrics(split, BEST_F1))]
        for split in ("validation", "test")
        if r.metrics(split, BEST_F1) is not None
    ]
    if best:
        lines += [
            f"At the budget with the best validation F1 ({num(best_budget, 0)} alerts per 10,000):",
            "",
            table(["split", *METRIC_HEADER], best),
            "",
        ]
    per = []
    for s in rules.enabled:
        test = r.metrics("test", CHOSEN, s.id)
        val = r.metrics("validation", CONFIGURED, s.id)
        per.append(
            [
                f"`{s.id}`",
                value_text(s.threshold),
                num(val["alerts_per_10k"]) if val is not None else "-",
                pct(val["alert_precision"]) if val is not None else "-",
                pct(val["attempt_recall"]) if val is not None else "-",
                pct(val["untyped_transaction_recall"]) if val is not None else "-",
                value_text(r.chosen.get(s.id)),
                *(
                    [
                        n(test["alerts"]),
                        pct(test["alert_precision"]),
                        pct(test["transaction_precision"]),
                        pct(test["attempt_recall"]),
                        pct(test["untyped_transaction_recall"]),
                        n(test.get("laundering_flagged_only_by_this")),
                    ]
                    if test is not None
                    else ["-"] * 6
                ),
            ]
        )
    lines += [
        "Per scenario: on validation at the configured threshold, and on test at the chosen"
        " one (*only this*: laundering transactions no other chosen scenario flags):",
        "",
        table(
            [
                "scenario",
                "configured",
                "val. per 10,000",
                "val. alert precision",
                "val. attempt recall",
                "val. untyped recall",
                "chosen",
                "test alerts",
                "test alert precision",
                "test tx precision",
                "test attempt recall",
                "test untyped recall",
                "only this",
            ],
            per,
        ),
        "",
    ]
    curve = r.tables["budget_curve"].sort_values("budget_alerts_per_10k")
    lines += [
        "Budget curve (validation, all scenarios, thresholds chosen for each budget):",
        "",
        table(
            [
                "budget",
                "scenarios on",
                "alerts per 10,000",
                "tx precision",
                "tx recall",
                "tx F1",
                "attempt recall",
                "untyped tx recall",
            ],
            [
                [
                    num(c["budget_alerts_per_10k"], 0),
                    n(c["scenarios_on"]),
                    num(c["alerts_per_10k"]),
                    pct(c["transaction_precision"]),
                    pct(c["transaction_recall"]),
                    num(c["transaction_f1"], 3),
                    pct(c["attempt_recall"]),
                    pct(c["untyped_transaction_recall"]),
                ]
                for _, c in curve.iterrows()
            ],
        ),
        "",
    ]
    typ_rows = []
    for split in ("validation", "test"):
        t = r.typology(split, CHOSEN)
        if t.empty:
            continue
        typ_rows.append([split, *(pct(v) for v in _recall_by_typology(t))])
    lines += [
        "Recall by typology at the chosen thresholds (attempts; untyped: transactions):",
        "",
        table(["split", *COLUMNS], typ_rows),
        "",
    ]
    overlap = r.tables["overlap"]
    if not overlap.empty:
        overlap = overlap[overlap["split"] == "test"].sort_values("jaccard", ascending=False)
    if not overlap.empty:
        lines += [
            "Overlap of the chosen scenarios on test (transactions flagged by both):",
            "",
            table(
                ["scenario", "scenario", "flagged by both", "laundering by both", "Jaccard"],
                [
                    [
                        f"`{o['scenario_a']}`",
                        f"`{o['scenario_b']}`",
                        n(o["flagged_both"]),
                        n(o["laundering_both"]),
                        num(o["jaccard"], 3),
                    ]
                    for _, o in overlap.iterrows()
                ],
            ),
            "",
        ]
    else:
        lines += ["No two chosen scenarios flag the same test transaction.", ""]
    return "\n".join(lines)


def strengths(r: RulesResult, rules: RuleSet) -> str:
    """Per typology: the recall of all scenarios at the chosen thresholds on test, and the two
    scenarios with the highest validation recall at their configured thresholds."""
    test = r.typology("test", CHOSEN)
    parts, weak = [], []
    for t in COLUMNS:
        column = "transaction_recall" if t == UNTYPED else "attempt_recall"
        ranked = []
        for s in rules.enabled:
            rows = r.typology("validation", CONFIGURED, s.id)
            value = rows.loc[t, column] if t in rows.index else None
            if not _missing(value):
                ranked.append((float(value), s.id))
        ranked.sort(reverse=True)
        chosen = test.loc[t, column] if t in test.index else None
        best = ", ".join(f"`{sid}` {pct(v)}" for v, sid in ranked[:2])
        parts.append(f"{t} {pct(chosen)} (best alone: {best})")
        if not _missing(chosen) and chosen < WEAK_RECALL:
            weak.append(t)
    weakest = f" Below {pct(WEAK_RECALL, 0)} on test: {', '.join(weak)}." if weak else ""
    return "; ".join(parts) + "." + weakest


def section_typologies(results: Sequence[RulesResult], rules: RuleSet) -> str:
    lines = [
        "## Strengths and blind spots by typology",
        "",
        "![recall by typology](figures/rules_typology_recall.png)",
        "",
        "Recall of all scenarios at the chosen thresholds on test, then the two scenarios that"
        " catch the most of the typology on validation, each alone at its configured threshold:",
        "",
    ]
    lines += [f"- **{r.dataset}.** {strengths(r, rules)}" for r in results]
    return "\n".join(lines)


def section_baseline(results: Sequence[RulesResult]) -> str:
    rows = []
    for r in results:
        m = r.metrics("test", CHOSEN)
        b = r.metrics("test", BEST_F1)
        if m is None:
            continue
        rows.append(
            [
                r.dataset,
                num(m["alerts_per_10k"]),
                n(m["flagged_transactions"]),
                pct(m["transaction_precision"]),
                pct(m["transaction_recall"]),
                num(m["transaction_f1"], 3),
                pct(m["account_recall"]),
                pct(m["attempt_recall"]),
                pct(m["untyped_transaction_recall"]),
                num(b["transaction_f1"], 3) if b is not None else "-",
            ]
        )
    return "\n".join(
        [
            "## The baseline later models must beat",
            "",
            "On the test split, at the thresholds chosen on validation (tail apart):",
            "",
            table(
                [
                    "dataset",
                    "alerts per 10,000",
                    "flagged transactions",
                    "tx precision",
                    "tx recall",
                    "tx F1",
                    "account recall",
                    "attempt recall",
                    "untyped tx recall",
                    "tx F1, best-F1 budget",
                ],
                rows,
            ),
            "",
            "A model beats the rules if, on the same test split and units, it reaches higher"
            " attempt and transaction recall while flagging no more transactions, or a higher"
            " transaction F1. The budget curve gives the rules' recall at other alert volumes"
            " for a comparison at equal workload.",
            "",
            "**Comparing with the AMLworld paper.** Altman et al. (2023) report minority-class"
            " F1, the F1 of the laundering class over transactions, for each model. Rule"
            " metrics are not comparable with those unless measured the same way: the"
            " transaction F1 above is that quantity, on a temporal 60/20/20 split by"
            " transaction count like the paper's, but with the rows after the documented period"
            " kept apart (see [eda.md](eda.md)) and with a threshold chosen for alert volume"
            " rather than for F1. The best-F1 budget column is the closest like-for-like"
            " number the rules give.",
        ]
    )


def section_limits(results: Sequence[RulesResult]) -> str:
    return "\n".join(
        [
            "## Limits",
            "",
            "- The data are a simulation. What works here (cycles, accounts that change"
            " currency, a format that carries every typed transfer) works because of how the"
            " simulator generates laundering; none of it is evidence about real data.",
            "- The design facts were read from the whole file. Thresholds were tuned on"
            " validation only, and test was scored once, but the choice of scenario types and"
            " of fixed parameters (windows, ratios, the amount band of structuring) was made"
            " knowing the profile, and while looking at validation sweeps.",
            "- Several scenarios find little or nothing here: structuring below a reporting"
            " threshold, round amounts, large transfers. AMLworld's laundering moves mid-sized"
            " amounts, so raising an amount threshold removes laundering faster than licit"
            " activity. They are kept, and reported, because they are standard and their"
            " absence of yield is a finding about the data.",
            "- Prevalence differs between splits, so validation precision does not carry over"
            " to test; every table gives each split's own base rate.",
            "- Alerts are not grouped into cases, so alert counts include the same account on"
            " consecutive days. The account unit counts every account touched by a flagged"
            " transaction, counterparties included.",
            "- US-dollar rates are implied by the data over the whole file; they are effectively"
            " fixed in AMLworld, so this lets no information from later days in.",
            *[f"- {line}" for line in _shifts(results)],
            "- The high-degree segment is frozen at the end of train; an account that becomes"
            " high-degree later is treated like any other.",
            "- The greedy allocation and the budget are choices; the budget curve shows what"
            " other budgets give.",
        ]
    )


def _shifts(results: Sequence[RulesResult]) -> list[str]:
    """Scenarios whose candidates per transaction differ most between validation and test."""
    lines = []
    for r in results:
        volume = r.evaluation["splits"]
        worst = None
        for s in r.run["scenarios"]:
            by = s["by_split"]
            if (
                "test" not in by
                or not by["validation"]["candidates"]
                or not by["test"]["candidates"]
            ):
                continue
            rate = (by["test"]["candidates"] / volume["test"]["transactions"]) / (
                by["validation"]["candidates"] / volume["validation"]["transactions"]
            )
            if worst is None or abs(math.log(rate)) > abs(math.log(worst[0])):
                worst = (rate, s["id"])
        if worst is not None and not 0.5 <= worst[0] <= 2:
            lines.append(
                f"{r.dataset}: `{worst[1]}` raises {worst[0]:.1f} times as many candidates per"
                " transaction on test as on validation, so the alert volume its threshold was"
                " chosen for on validation need not hold on test (the cause was not"
                " investigated)."
            )
    return lines


def write_rules_doc(results: Sequence[RulesResult], rules: RuleSet, path: Path) -> Path:
    names = " and ".join(r.dataset for r in results)
    text = "\n\n".join(
        [
            f"# Rules baseline: AMLworld {names}",
            "Generated by `fincrime rules-report --dataset "
            + " ".join(r.dataset for r in results)
            + "` from the gold aggregates of `fincrime rules` and `fincrime rules-eval`; every"
            " number below is recomputed from them on each run. The figures and tables are"
            " aggregate statistics derived from IBM's **AMLworld** synthetic data (Altman et"
            " al., NeurIPS 2023), released under the"
            " [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) licence; no record of the data,"
            " and no alert, appears here.",
            "A rules engine is the baseline of a transaction monitoring system: declarative"
            " scenarios, one per typology or red flag, with thresholds an analyst can read and"
            " change. This document describes the scenarios, how their thresholds were chosen,"
            " and what they catch, so that later models are compared with the same splits and"
            " units.",
            section_scenarios(rules),
            section_facts(results, rules),
            section_engine(results, rules),
            section_method(results),
            "## Results\n\n"
            "![tuning curves](figures/rules_tuning_curves.png)\n\n"
            "![budget curve](figures/rules_budget_curve.png)\n\n"
            + "\n".join(section_results(r, rules) for r in results),
            section_typologies(results, rules),
            section_baseline(results),
            section_limits(results),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path


def render_rules_report(
    data_dir: Path, datasets: Sequence[str], docs_dir: Path, rules: RuleSet
) -> list[Path]:
    """Render every rules figure and ``rules.md``; return the files written."""
    results = [load_rules_result(data_dir, d) for d in dict.fromkeys(datasets)]
    _style()
    written = []
    for name in RULE_FIGURES:
        written.append(FIGURE_BUILDERS[name](results, rules, docs_dir / "figures" / f"{name}.png"))
        log.info("wrote %s", written[-1])
    written.append(write_rules_doc(results, rules, docs_dir / "rules.md"))
    plt.close("all")
    return written
