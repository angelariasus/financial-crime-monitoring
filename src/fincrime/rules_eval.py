"""Score the rules on the evaluation units and choose their thresholds on the validation split.

``fincrime rules-eval --dataset <name>`` reads the candidates written by ``fincrime rules``, the
labels (``is_laundering`` and the patterns file) and the split cut-offs. It writes, under
``gold/rules/``:

* ``eval/sweep``: per scenario, every value of its tuning grid on the validation split;
* ``eval/metrics``: per scenario and for all scenarios together, at the configured and the
  chosen thresholds on validation, and at the chosen ones on test and on the tail; for all
  scenarios together, also at ``best_f1``, the budget of the budget curve with the best
  validation transaction F1 (the point to compare with published F1 scores);
* ``eval/typology_recall``: the same operating points by typology, ``untyped`` included;
* ``eval/overlap``: pairs of scenarios at the chosen thresholds;
* ``eval/budget_curve``: all scenarios together on validation, for several alert budgets;
* ``evaluation.json``: the chosen thresholds, the selection rule and the headline metrics.

**Units** (``fincrime.splits``). A transaction is flagged in a split when an alert of that split
links it and the transaction itself falls in the split; an alert's link to an earlier
transaction (context from a previous split) does not flag it there. An account is flagged when
a flagged transaction touches it, an attempt is detected when one of its transactions in the
split is flagged. *Alert precision* is the share of alerts that link at least one laundering
transaction. Attempts are all laundering, so they have recall only; ``untyped`` laundering has
no attempt and is scored on its transactions.

**Selection rule.** The scenarios share one alert budget, ``tuning.budget_alerts_per_10k``
alerts per 10,000 transactions of the validation split, and their thresholds are chosen
together, on the validation split only, to detect as many laundering attempts as the budget
allows. The allocation is greedy: every scenario starts switched off; at each step, among the
moves that relax one scenario to a more permissive grid value and keep the total within the
budget, the one that detects the most attempts not yet detected by any scenario per extra
alert is taken (ties, and moves that detect no new attempt, go by new laundering transactions
per extra alert); it stops when no move detects anything new. A scenario can stay off. Test is
then scored once, at the chosen values; the tail is scored at the same values and reported
apart.

Each grid value is a *level*: a candidate's level is the number of grid values its score
passes, from the most permissive up, so a value's alerts are the candidates at or above its
level. Every count is computed once per level and accumulated, not once per value.
"""

import json
import logging
import shutil
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from fincrime.datasets import DatasetPaths
from fincrime.scenarios import TYPOLOGIES, UNTYPED, RuleSet
from fincrime.splits import TAIL, TEST, VALIDATION, account_labels, read_cutoffs, with_split
from fincrime.transforms import party_key

log = logging.getLogger(__name__)

EVAL_SPLITS = (VALIDATION, TEST, TAIL)
ALL = "all"  # the scenario id of all scenarios together
CONFIGURED, CHOSEN, BEST_F1 = "configured", "chosen", "best_f1"
PER = 10_000
# Total alert budgets (per 10,000 validation transactions) for the budget curve.
BUDGET_CURVE = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
SELECTION_RULE = (
    "One alert budget for all scenarios, in alerts per 10,000 validation transactions. Starting"
    " with every scenario off, repeatedly relax the one scenario (to any more permissive grid"
    " value within the budget) that detects the most validation attempts not yet detected per"
    " extra alert, then the most new laundering transactions per extra alert; stop when no move"
    " detects anything new."
)
EVAL_TABLES = ("sweep", "metrics", "typology_recall", "overlap", "budget_curve")


class EvaluationError(RuntimeError):
    """The rules cannot be evaluated (no candidates, no validation split)."""


@dataclass(frozen=True)
class Grid:
    """A scenario's tuning grid, from the most permissive value (level 1) to the strictest."""

    scenario_id: str
    parameter: str
    direction: str
    values: tuple[float, ...]
    configured: float

    def level_of(self, value: float) -> int:
        return self.values.index(float(value)) + 1

    def level(self, score: Column) -> Column:
        """How many grid values ``score`` passes."""
        passes = [
            (score >= F.lit(v)) if self.direction == "min" else (score <= F.lit(v))
            for v in self.values
        ]
        total: Column = F.lit(0)
        for condition in passes:
            total = total + condition.cast("int")
        return total


def grids(rules: RuleSet) -> dict[str, Grid]:
    return {
        s.id: Grid(s.id, s.tuning.parameter, s.direction, tuple(s.strictness_order), s.threshold)
        for s in rules.enabled
    }


def _level_column(grid_by_id: Mapping[str, Grid]) -> Column:
    expression: Any = None
    for scenario_id, grid in grid_by_id.items():
        condition = F.col("scenario_id") == scenario_id
        value = grid.level(F.col("score"))
        expression = (F if expression is None else expression).when(condition, value)
    return expression.otherwise(F.lit(0))


# Counting ------------------------------------------------------------------------------------


@dataclass
class Totals:
    """What each split holds: the denominators of recall and of alert volume."""

    transactions: dict[str, int]
    laundering: dict[str, int]
    laundering_by_typology: dict[str, dict[str, int]]
    laundering_accounts: dict[str, int]
    attempts_by_typology: dict[str, dict[str, int]]


def compute_totals(labels: DataFrame, accounts: DataFrame) -> Totals:
    per_split = {
        r["split"]: r
        for r in labels.groupBy("split")
        .agg(
            F.count(F.lit(1)).alias("transactions"),
            F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
        )
        .collect()
    }
    by_typology: dict[str, dict[str, int]] = {}
    for r in (
        labels.where("is_laundering").groupBy("split", "typology").agg(F.count(F.lit(1)).alias("n"))
    ).collect():
        by_typology.setdefault(r["split"], {})[r["typology"]] = int(r["n"])
    attempts: dict[str, dict[str, int]] = {}
    for r in (
        labels.where(F.col("attempt_id").isNotNull())
        .select("split", "attempt_id", "typology")
        .distinct()
        .groupBy("split", "typology")
        .agg(F.count(F.lit(1)).alias("n"))
    ).collect():
        attempts.setdefault(r["split"], {})[r["typology"]] = int(r["n"])
    bad_accounts = {
        r["split"]: int(r["n"])
        for r in accounts.where("is_laundering")
        .groupBy("split")
        .agg(F.count(F.lit(1)).alias("n"))
        .collect()
    }
    return Totals(
        transactions={k: int(v["transactions"]) for k, v in per_split.items()},
        laundering={k: int(v["laundering"] or 0) for k, v in per_split.items()},
        laundering_by_typology=by_typology,
        laundering_accounts=bad_accounts,
        attempts_by_typology=attempts,
    )


def histograms(levels: DataFrame, accounts: DataFrame, alerts: DataFrame) -> dict[str, list[dict]]:
    """Counts per (split, group, level) for every unit.

    ``levels``: one row per (split, group, transaction) with ``level`` >= 1 and the
    transaction's labels; ``alerts``: one row per (split, group, alert) with ``level``,
    ``has_laundering`` and ``account_key``. ``group`` is a scenario or an operating point of
    all scenarios.
    """
    key = ["split", "group", "level"]
    transactions = levels.groupBy(*key, "typology").agg(
        F.count(F.lit(1)).alias("flagged"),
        F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
    )
    touched = (
        levels.select(
            "split",
            "group",
            "level",
            F.explode(F.array("sender_key", "receiver_key")).alias("account_key"),
        )
        .groupBy("split", "group", "account_key")
        .agg(F.max("level").alias("level"))
        .join(accounts.select("split", "account_key", "is_laundering"), on=["split", "account_key"])
        .groupBy(*key)
        .agg(
            F.count(F.lit(1)).alias("flagged"),
            F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
        )
    )
    attempts = (
        levels.where(F.col("attempt_id").isNotNull())
        .groupBy("split", "group", "attempt_id", "typology")
        .agg(F.max("level").alias("level"))
        .groupBy(*key, "typology")
        .agg(F.count(F.lit(1)).alias("detected"))
    )
    alert_counts = alerts.groupBy(*key).agg(
        F.count(F.lit(1)).alias("alerts"),
        F.sum(F.col("has_laundering").cast("long")).alias("productive"),
    )
    subjects = (
        alerts.where(F.col("account_key").isNotNull())
        .groupBy("split", "group", "account_key")
        .agg(F.max("level").alias("level"))
        .groupBy(*key)
        .agg(F.count(F.lit(1)).alias("accounts"))
    )
    return {
        name: [r.asDict() for r in df.collect()]
        for name, df in (
            ("transactions", transactions),
            ("accounts", touched),
            ("attempts", attempts),
            ("alerts", alert_counts),
            ("subjects", subjects),
        )
    }


def _at_level(rows: Iterable[dict], split: str, group: str, level: int, *fields: str) -> dict:
    """Sums of ``fields`` over the rows of (split, group) at ``level`` or above."""
    sums = dict.fromkeys(fields, 0)
    for r in rows:
        if r["split"] == split and r["group"] == group and r["level"] >= level:
            for f in fields:
                sums[f] += r[f] or 0
    return sums


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if not precision or not recall:
        return 0.0 if precision is not None and recall is not None else None
    return 2 * precision * recall / (precision + recall)


def point_metrics(
    hist: Mapping[str, list[dict]], totals: Totals, split: str, group: str, level: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Metrics of one operating point and its recall by typology."""
    tx = [r for r in hist["transactions"] if r["split"] == split and r["group"] == group]
    flagged = _at_level(tx, split, group, level, "flagged", "laundering")
    accounts = _at_level(hist["accounts"], split, group, level, "flagged", "laundering")
    alerts = _at_level(hist["alerts"], split, group, level, "alerts", "productive")
    subjects = _at_level(hist["subjects"], split, group, level, "accounts")
    attempts = [r for r in hist["attempts"] if r["split"] == split and r["group"] == group]
    n = totals.transactions.get(split, 0)
    positives = totals.laundering.get(split, 0)
    typed_total = sum(totals.attempts_by_typology.get(split, {}).values())
    by_typology = totals.laundering_by_typology.get(split, {})
    detected = {
        t: sum(r["detected"] for r in attempts if r["typology"] == t and r["level"] >= level)
        for t in TYPOLOGIES
    }
    flagged_laundering = {
        t: sum(r["laundering"] or 0 for r in tx if r["typology"] == t and r["level"] >= level)
        for t in (*TYPOLOGIES, UNTYPED)
    }
    tx_precision = _ratio(flagged["laundering"], flagged["flagged"])
    tx_recall = _ratio(flagged["laundering"], positives)
    account_precision = _ratio(accounts["laundering"], accounts["flagged"])
    account_recall = _ratio(accounts["laundering"], totals.laundering_accounts.get(split, 0))
    typed_positives = sum(v for k, v in by_typology.items() if k != UNTYPED)
    metrics = {
        "transactions_in_split": n,
        "alerts": alerts["alerts"],
        "alerts_per_10k": _ratio(PER * alerts["alerts"], n),
        "alert_precision": _ratio(alerts["productive"], alerts["alerts"]),
        "alerted_accounts": subjects["accounts"],
        "flagged_transactions": flagged["flagged"],
        "flagged_laundering": flagged["laundering"],
        "transaction_precision": tx_precision,
        "transaction_recall": tx_recall,
        "transaction_f1": _f1(tx_precision, tx_recall),
        "typed_transaction_recall": _ratio(
            sum(v for k, v in flagged_laundering.items() if k != UNTYPED), typed_positives
        ),
        "untyped_transaction_recall": _ratio(
            flagged_laundering[UNTYPED], by_typology.get(UNTYPED, 0)
        ),
        "flagged_accounts": accounts["flagged"],
        "flagged_laundering_accounts": accounts["laundering"],
        "account_precision": account_precision,
        "account_recall": account_recall,
        "account_f1": _f1(account_precision, account_recall),
        "attempts": typed_total,
        "attempts_detected": sum(detected.values()),
        "attempt_recall": _ratio(sum(detected.values()), typed_total),
    }
    typology_rows = []
    for t in (*TYPOLOGIES, UNTYPED):
        present = totals.attempts_by_typology.get(split, {}).get(t, 0) if t != UNTYPED else None
        typology_rows.append(
            {
                "typology": t,
                "attempts": present,
                "attempts_detected": detected.get(t) if t != UNTYPED else None,
                "attempt_recall": _ratio(detected[t], present) if t != UNTYPED else None,
                "laundering_transactions": by_typology.get(t, 0),
                "flagged_laundering_transactions": flagged_laundering[t],
                "transaction_recall": _ratio(flagged_laundering[t], by_typology.get(t, 0)),
            }
        )
    return metrics, typology_rows


def allocate(
    budget_alerts: float,
    alerts_at: Mapping[str, Sequence[int]],
    attempts: Mapping[str, Mapping[Any, int]],
    laundering: Mapping[str, Mapping[Any, int]],
) -> dict[str, int | None]:
    """Greedy thresholds for all scenarios under one alert budget (``SELECTION_RULE``).

    ``alerts_at[s][k - 1]`` is how many alerts scenario ``s`` raises at level ``k`` (its
    ``k``-th grid value from the most permissive); ``attempts[s]`` and ``laundering[s]`` map each
    attempt and laundering transaction the scenario can flag to the strictest level that still
    flags it. Ties go to the move with fewer extra alerts, then to the stricter value. Returns
    the chosen level of every scenario, or None for a scenario left off.
    """
    state: dict[str, int | None] = dict.fromkeys(alerts_at)
    covered: dict[str, dict[Any, int]] = {"attempts": {}, "laundering": {}}
    total = 0

    def flagged(found: Mapping[Any, int], level: int | None) -> set:
        return set() if level is None else {k for k, v in found.items() if v >= level}

    def alerts(s: str, level: int | None) -> int:
        return 0 if level is None else alerts_at[s][level - 1]

    while True:
        best: tuple | None = None
        for s, counts in alerts_at.items():
            current = state[s]
            ceiling = len(counts) + 1 if current is None else current
            for level in range(1, ceiling):
                extra = alerts(s, level) - alerts(s, current)
                if total + extra > budget_alerts:
                    continue
                gains = []
                for unit, found in (("attempts", attempts), ("laundering", laundering)):
                    new = flagged(found.get(s, {}), level) - flagged(found.get(s, {}), current)
                    gains.append(sum(1 for k in new if not covered[unit].get(k)))
                if not any(gains):
                    continue
                rate = tuple(g / extra if extra > 0 else float("inf") for g in gains)
                key = (*rate, -extra, s, level)
                if best is None or key > best[0]:
                    best = (key, s, level, extra)
        if best is None:
            return state
        _, s, level, extra = best
        for unit, found in (("attempts", attempts), ("laundering", laundering)):
            for k in flagged(found.get(s, {}), level) - flagged(found.get(s, {}), state[s]):
                covered[unit][k] = covered[unit].get(k, 0) + 1
        state[s] = level
        total += extra


# The job -------------------------------------------------------------------------------------


def _write_table(rows: list[dict[str, Any]], path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path / "part-00000.parquet", index=False)


def _labelled(transactions: DataFrame, patterns: DataFrame, cutoffs: Any) -> DataFrame:
    """Every transaction with its split, label, typology (``untyped`` for laundering in no
    attempt) and attempt, and the keys of both ends."""
    attempts = patterns.select("transaction_id", "attempt_id", F.col("typology").alias("_typ"))
    return (
        with_split(transactions, cutoffs)
        .join(F.broadcast(attempts), on="transaction_id", how="left")
        .select(
            F.col("split").alias("transaction_split"),
            "transaction_id",
            "is_laundering",
            "attempt_id",
            F.when(F.col("is_laundering"), F.coalesce("_typ", F.lit(UNTYPED))).alias("typology"),
            party_key("sender").alias("sender_key"),
            party_key("receiver").alias("receiver_key"),
            (
                (F.col("sender_bank_id") == F.col("receiver_bank_id"))
                & (F.col("sender_account") == F.col("receiver_account"))
            ).alias("is_self"),
        )
    )


def evaluate_rules(spark: SparkSession, paths: DatasetPaths, rules: RuleSet) -> dict[str, Any]:
    """Sweep, choose and score; write the gold tables and ``evaluation.json``."""
    started = time.perf_counter()
    timings: dict[str, float] = {}
    if not paths.rule_candidates_dir.exists():
        raise EvaluationError(
            f"{paths.rule_candidates_dir} not found; run: fincrime rules --dataset ..."
        )
    cutoffs = read_cutoffs(paths)
    grid_by_id = grids(rules)
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    patterns = spark.read.parquet(str(paths.silver("pattern_transactions")))
    candidates = spark.read.parquet(str(paths.rule_candidates_dir)).where(
        F.col("scenario_id").isin(*grid_by_id) & F.col("split").isin(*EVAL_SPLITS)
    )
    splits = [
        s
        for s in EVAL_SPLITS
        if s in {r["split"] for r in candidates.select("split").distinct().collect()}
    ]
    if VALIDATION not in splits:
        raise EvaluationError("no candidates on the validation split; run fincrime rules first")

    labelled = _labelled(transactions, patterns, cutoffs).persist(StorageLevel.MEMORY_AND_DISK)
    in_eval = labelled.where(F.col("transaction_split").isin(*splits)).withColumnRenamed(
        "transaction_split", "split"
    )
    accounts = (
        account_labels(transactions, cutoffs)
        .where(F.col("split").isin(*splits))
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    totals = compute_totals(in_eval, accounts)
    timings["labels"] = round(time.perf_counter() - started, 1)

    step = time.perf_counter()
    hits = (
        candidates.withColumn("level", _level_column(grid_by_id))
        .select(
            "split",
            F.col("scenario_id").alias("group"),
            "alert_id",
            "account_key",
            "level",
            F.explode("transaction_ids").alias("transaction_id"),
        )
        .join(labelled, on="transaction_id")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    alerts = hits.groupBy("split", "group", "alert_id", "account_key", "level").agg(
        F.max("is_laundering").alias("has_laundering")
    )
    alerts = alerts.persist(StorageLevel.MEMORY_AND_DISK)
    levels = (
        hits.where(F.col("transaction_split") == F.col("split"))
        .groupBy(
            "split",
            "group",
            "transaction_id",
            "is_laundering",
            "typology",
            "attempt_id",
            "sender_key",
            "receiver_key",
            "is_self",
        )
        .agg(F.max("level").alias("level"))
        .withColumn(
            # A self-transfer touches one account (as in fincrime.splits.account_labels).
            "receiver_key",
            F.when(~F.col("is_self"), F.col("receiver_key")),
        )
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    hist = histograms(levels.where(F.col("level") >= 1), accounts, alerts)
    timings["scenario_counts"] = round(time.perf_counter() - step, 1)

    # The validation sets the allocation works on.
    n_validation = totals.transactions[VALIDATION]
    alerts_at: dict[str, list[int]] = {}
    for sid, grid in grid_by_id.items():
        alerts_at[sid] = [
            _at_level(hist["alerts"], VALIDATION, sid, level, "alerts")["alerts"]
            for level in range(1, len(grid.values) + 1)
        ]
    found: dict[str, dict[str, dict[Any, int]]] = {"attempts": {}, "laundering": {}}
    validation = levels.where(F.col("split") == VALIDATION)
    for unit, rows in (
        (
            "attempts",
            validation.where(F.col("attempt_id").isNotNull())
            .groupBy("group", F.col("attempt_id").alias("item"))
            .agg(F.max("level").alias("level")),
        ),
        (
            "laundering",
            validation.where("is_laundering")
            .groupBy("group", F.col("transaction_id").alias("item"))
            .agg(F.max("level").alias("level")),
        ),
    ):
        for r in rows.collect():
            found[unit].setdefault(r["group"], {})[r["item"]] = int(r["level"])

    def select(budget: float) -> dict[str, int | None]:
        return allocate(
            budget * n_validation / PER, alerts_at, found["attempts"], found["laundering"]
        )

    step = time.perf_counter()
    budget = rules.tuning.budget_alerts_per_10k
    chosen = select(budget)
    curve = {b: select(b) for b in BUDGET_CURVE}
    timings["allocation"] = round(time.perf_counter() - step, 1)

    def value_at(grid: Grid, level: int | None) -> float | None:
        return None if level is None else grid.values[level - 1]

    sweep_rows = []
    for sid, grid in grid_by_id.items():
        for level, value in enumerate(grid.values, start=1):
            metrics, _ = point_metrics(hist, totals, VALIDATION, sid, level)
            sweep_rows.append(
                {
                    "scenario_id": sid,
                    "parameter": grid.parameter,
                    "direction": grid.direction,
                    "value": value,
                    "level": level,
                    "configured": value == grid.configured,
                    "chosen": chosen[sid] == level,
                    **metrics,
                }
            )

    # Operating points of all scenarios together.
    def union_groups(points: Mapping[str, Mapping[str, int | None]]) -> tuple[DataFrame, DataFrame]:
        selection = [
            (sid, level, name)
            for name, levels_by_id in points.items()
            for sid, level in levels_by_id.items()
            if level is not None
        ]
        table = F.broadcast(
            spark.createDataFrame(selection, "group string, min_level int, point string")
        )
        passing = F.col("level") >= F.col("min_level")
        flagged = (
            levels.join(table, on="group")
            .where(passing)
            .select(
                "split",
                F.col("point").alias("group"),
                "transaction_id",
                "is_laundering",
                "typology",
                "attempt_id",
                "sender_key",
                "receiver_key",
            )
            .distinct()
            .withColumn("level", F.lit(1))
        )
        raised = (
            alerts.join(table, on="group")
            .where(passing)
            .select(
                "split", F.col("point").alias("group"), "alert_id", "account_key", "has_laundering"
            )
            .withColumn("level", F.lit(1))
        )
        return flagged, raised

    step = time.perf_counter()
    configured = {sid: g.level_of(g.configured) for sid, g in grid_by_id.items()}
    points = {f"{ALL}:{CONFIGURED}": configured, f"{ALL}:{CHOSEN}": chosen}
    points.update({f"{ALL}:budget={b:g}": selection for b, selection in curve.items()})
    # Every budget of the curve is scored on every split, so that the one with the best
    # validation F1 can be reported on test as well.
    flagged, raised = union_groups(points)
    union_hist = histograms(flagged, accounts, raised)
    timings["union_counts"] = round(time.perf_counter() - step, 1)

    # Metrics tables.
    metric_rows, typology_rows = [], []

    def add(split: str, scenario_id: str, point: str, source: Any, group: str, level: int, **extra):
        metrics, by_typology = point_metrics(source, totals, split, group, level)
        base = {"split": split, "scenario_id": scenario_id, "operating_point": point, **extra}
        metric_rows.append({**base, **metrics})
        typology_rows.extend({**base, **row} for row in by_typology)

    for sid, grid in grid_by_id.items():
        common = {"parameter": grid.parameter, "direction": grid.direction}
        add(
            VALIDATION, sid, CONFIGURED, hist, sid, configured[sid], value=grid.configured, **common
        )
        # A scenario left off raises nothing: its level is past the strictest grid value.
        level = chosen[sid] or len(grid.values) + 1
        for split in splits:
            add(split, sid, CHOSEN, hist, sid, level, value=value_at(grid, chosen[sid]), **common)
    add(VALIDATION, ALL, CONFIGURED, union_hist, f"{ALL}:{CONFIGURED}", 1)
    for split in splits:
        add(split, ALL, CHOSEN, union_hist, f"{ALL}:{CHOSEN}", 1)
    budget_rows = []
    for b, selection in curve.items():
        metrics, _ = point_metrics(union_hist, totals, VALIDATION, f"{ALL}:budget={b:g}", 1)
        budget_rows.append(
            {
                "split": VALIDATION,
                "budget_alerts_per_10k": b,
                "scenarios_on": sum(level is not None for level in selection.values()),
                "selection": json.dumps(
                    {sid: value_at(grid_by_id[sid], lv) for sid, lv in selection.items()}
                ),
                **metrics,
            }
        )
    # The budget of the curve with the best validation F1: the point to compare with
    # published F1 scores, chosen on validation like the main one.
    best = max(budget_rows, key=lambda r: (r["transaction_f1"] or 0, -r["budget_alerts_per_10k"]))
    best_budget = best["budget_alerts_per_10k"]
    for split in splits:
        add(split, ALL, BEST_F1, union_hist, f"{ALL}:budget={best_budget:g}", 1)
    for row in metric_rows:
        if row["operating_point"] == BEST_F1:
            row["budget_alerts_per_10k"] = best_budget

    # Overlap of scenarios at the chosen thresholds.
    step = time.perf_counter()
    on = [(sid, level) for sid, level in chosen.items() if level is not None]
    picked = (
        levels.join(
            F.broadcast(spark.createDataFrame(on, "group string, min_level int")), on="group"
        )
        .where(F.col("level") >= F.col("min_level"))
        .select("split", "group", "transaction_id", "is_laundering", "attempt_id")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    a, b = picked.alias("a"), picked.alias("b")
    pairs = (
        a.join(b, on=["split", "transaction_id"])
        .where(F.col("a.group") < F.col("b.group"))
        .groupBy(
            "split", F.col("a.group").alias("scenario_a"), F.col("b.group").alias("scenario_b")
        )
        .agg(
            F.count(F.lit(1)).alias("flagged_both"),
            F.sum(F.col("a.is_laundering").cast("long")).alias("laundering_both"),
            F.count_distinct("a.attempt_id").alias("attempts_both"),
        )
    )
    sizes = {
        (r["split"], r["group"]): r.asDict()
        for r in picked.groupBy("split", "group")
        .agg(
            F.count(F.lit(1)).alias("flagged"),
            F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
        )
        .collect()
    }
    only = {
        (r["split"], r["group"]): int(r["laundering_only"] or 0)
        for r in picked.join(
            picked.groupBy("split", "transaction_id").agg(F.count(F.lit(1)).alias("n")),
            on=["split", "transaction_id"],
        )
        .where(F.col("n") == 1)
        .groupBy("split", "group")
        .agg(F.sum(F.col("is_laundering").cast("long")).alias("laundering_only"))
        .collect()
    }
    overlap_rows = []
    for r in pairs.collect():
        sa, sb = sizes[(r["split"], r["scenario_a"])], sizes[(r["split"], r["scenario_b"])]
        union = sa["flagged"] + sb["flagged"] - r["flagged_both"]
        overlap_rows.append(
            {
                **r.asDict(),
                "flagged_a": sa["flagged"],
                "flagged_b": sb["flagged"],
                "jaccard": _ratio(r["flagged_both"], union),
            }
        )
    for row in metric_rows:
        if row["operating_point"] == CHOSEN and row["scenario_id"] != ALL:
            row["laundering_flagged_only_by_this"] = only.get((row["split"], row["scenario_id"]), 0)
    timings["overlap"] = round(time.perf_counter() - step, 1)

    for name, rows in (
        ("sweep", sweep_rows),
        ("metrics", metric_rows),
        ("typology_recall", typology_rows),
        ("overlap", overlap_rows),
        ("budget_curve", budget_rows),
    ):
        _write_table(rows, paths.rules_eval_table(name))
    for df in (labelled, accounts, hits, alerts, levels, picked):
        df.unpersist()
    timings["total"] = round(time.perf_counter() - started, 1)

    headline = {
        (r["split"], r["scenario_id"], r["operating_point"]): r
        for r in metric_rows
        if r["scenario_id"] == ALL
    }
    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "selection_rule": SELECTION_RULE,
        "budget_alerts_per_10k": budget,
        "best_f1_budget_alerts_per_10k": best_budget,
        "splits": {
            s: {
                "transactions": totals.transactions.get(s, 0),
                "laundering": totals.laundering.get(s, 0),
                "laundering_accounts": totals.laundering_accounts.get(s, 0),
                "attempts": sum(totals.attempts_by_typology.get(s, {}).values()),
            }
            for s in splits
        },
        "chosen": [
            {
                "scenario_id": sid,
                "parameter": grid.parameter,
                "direction": grid.direction,
                "configured_value": grid.configured,
                "chosen_value": value_at(grid, chosen[sid]),
            }
            for sid, grid in grid_by_id.items()
        ],
        "all_scenarios": {
            f"{split}:{point}": headline[(split, ALL, point)]
            for split, _, point in sorted(headline)
        },
        "timings_s": timings,
    }
    paths.rules_evaluation_file.write_text(
        json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return document


def load_eval_tables(paths: DatasetPaths) -> dict[str, pd.DataFrame]:
    """The aggregates written by ``evaluate_rules``."""
    return {name: pd.read_parquet(paths.rules_eval_table(name)) for name in EVAL_TABLES}
