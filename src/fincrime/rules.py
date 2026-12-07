"""The rules engine: run the scenarios of a rule set over the transactions, with Spark.

``fincrime rules --dataset <name>`` reads silver transactions and ``gold/splits.json`` and
writes two tables under ``gold/``, both partitioned by ``split`` and ``scenario_id``:

* ``rules/candidates/``: every candidate alert down to the most permissive value of each
  scenario's tuning grid, with its ``score`` (the quantity the tuned parameter is compared
  with). It is what ``fincrime rules-eval`` sweeps, and the below-the-line population;
* ``alerts/``: the candidates that pass the operating thresholds (the configured ones, or
  those chosen by ``rules-eval`` with ``--thresholds tuned``).

**No labels.** The engine reads the transactions through ``INPUT_COLUMNS``, which leave out
``is_laundering``, and never reads the patterns file. Accounts and banks are not read either:
every segment is derived from the transactions.

**Time.** Monitoring runs as a daily batch. An *evaluation point* is the end of a day, or the
end of a split when a split ends inside a day. At each point an account scenario looks at the
rows of the previous ``lookback_days`` days (the current one included) that happened before the
point, and raises a candidate only if at least one row behind it is new at that point (on that
day and in that split), so the same activity is not alerted twice by the same scenario unless
something new joined it. A split's run therefore sees the earlier splits as context but never a
later row: no alert of the validation split depends on a test transaction. Cycles are alerted
when their last transfer happens; transaction scenarios when the transfer happens.

**Segments.** ``high_degree`` accounts have at least ``segments.high_degree.min_counterparties``
distinct counterparties in the train split. Account scenarios leave them out unless configured
otherwise; the cycle search never goes through them.

**Exact sums.** Dollar values are summed as decimals with ``USD_DECIMAL``'s places (each
transfer's dollar amount rounded once to them), which add up exactly in any order: a floating-point
sum would depend on how the rows are partitioned, and a ratio that lands on a grid value (a weekly
payer at twice its baseline, say) could fall on either side of it from one run to the next.

Each alert carries ``transaction_ids``, the transactions that caused it, sorted; an account
alert keeps every transfer of the window that its rule counted.
"""

import json
import logging
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType

from fincrime import fx, graph
from fincrime.datasets import DatasetPaths
from fincrime.scenarios import RuleSet
from fincrime.splits import TAIL, TEST, TICK, TRAIN, VALIDATION, SplitCutoffs, read_cutoffs

log = logging.getLogger(__name__)

# The only columns of silver transactions the engine reads: the label is not among them.
INPUT_COLUMNS = (
    "transaction_id",
    "timestamp",
    "transaction_date",
    "sender_bank_id",
    "sender_account",
    "receiver_bank_id",
    "receiver_account",
    "amount_paid",
    "payment_currency",
    "amount_received",
    "receiving_currency",
    "payment_format",
)
# Splits the engine runs on. Rules are not trained, so train is only context and the reference
# period of the high-degree segment.
RUN_SPLITS = (VALIDATION, TEST, TAIL)
SPLIT_ORDER = (TRAIN, VALIDATION, TEST, TAIL)

CANDIDATE_COLUMNS = (
    "split",
    "scenario_id",
    "alert_id",
    "unit",
    "severity",
    "account_key",
    "transaction_id",
    "window_start",
    "window_end",
    "alert_time",
    "score_parameter",
    "score",
    "metrics",
    "transactions",
    "transaction_ids",
)
# The columns a scenario builder returns; the engine adds the rest.
_BUILT = (
    "split",
    "account_key",
    "transaction_id",
    "window_start",
    "window_end",
    "alert_time",
    "score",
    "metrics",
    "transaction_ids",
)
_KEY = ["account_key", "split", "eval_day"]
_SECONDS_PER_DAY = 86_400
MAX_PRUNE_ROUNDS = 50


# Dollar amounts are summed as decimals of this type (28 whole digits, 10 decimal places).
USD_DECIMAL = DecimalType(38, 10)


def usd_sum(column: Column, *, exact: bool = False) -> Column:
    """The exact sum of a dollar column, as a double (or as a decimal with ``exact``)."""
    total = F.sum(column.cast(USD_DECIMAL))
    return total if exact else total.cast("double")


class RulesError(RuntimeError):
    """The rules cannot run (no splits file, unknown split, a search that does not converge)."""


# Inputs --------------------------------------------------------------------------------------


def prepare(transactions: DataFrame, rates: DataFrame | None = None) -> DataFrame:
    """The rows every scenario reads: no label, amounts in US dollars, self-transfers removed.

    Columns: ``transaction_id``, ``timestamp``, ``transaction_date``, ``sender_key``,
    ``receiver_key``, ``cross_bank``, ``payment_format``, ``payment_currency``,
    ``receiving_currency``, ``amount_paid`` and ``amount_usd``. The dollar rates are
    ``fx.usd_rates`` of ``transactions`` unless given (``rates``, the same columns).
    """
    rows = transactions.select(*INPUT_COLUMNS)
    rates = fx.usd_rates(rows) if rates is None else rates
    rows = graph.with_party_keys(fx.with_amount_usd(rows, rates))
    return rows.where(F.col("sender_key") != F.col("receiver_key")).select(
        "transaction_id",
        "timestamp",
        "transaction_date",
        "sender_key",
        "receiver_key",
        (F.col("sender_bank_id") != F.col("receiver_bank_id")).alias("cross_bank"),
        "payment_format",
        "payment_currency",
        "receiving_currency",
        "amount_paid",
        "amount_usd",
    )


def high_degree_accounts(rows: DataFrame, cutoffs: SplitCutoffs, minimum: int) -> DataFrame:
    """``account_key`` of accounts with ``minimum`` or more distinct counterparties in train."""
    train = rows.where(F.col("timestamp") < F.lit(cutoffs.validation_start))
    pairs = train.select(
        F.col("sender_key").alias("account_key"), F.col("receiver_key").alias("other")
    ).unionByName(
        train.select(F.col("receiver_key").alias("account_key"), F.col("sender_key").alias("other"))
    )
    return (
        pairs.distinct()
        .groupBy("account_key")
        .agg(F.count(F.lit(1)).alias("counterparties"))
        .where(F.col("counterparties") >= minimum)
    )


@dataclass(frozen=True)
class EvalPoint:
    """One run of the daily batch: rows before ``end`` are visible, rows from ``new_from`` on
    are new. ``split`` is the split the point belongs to."""

    day: date
    split: str
    new_from: datetime
    end: datetime


def eval_points(cutoffs: SplitCutoffs, splits: Sequence[str]) -> list[EvalPoint]:
    """The end of every day of the given splits, cut at the split's end."""
    bounds = cutoffs.bounds()
    points = []
    for split in splits:
        if split not in bounds:
            raise RulesError(f"split {split!r} is not in this dataset's cut-offs")
        low, high = bounds[split]
        day = low.date()
        while datetime.combine(day, datetime.min.time()) < high:
            midnight = datetime.combine(day, datetime.min.time())
            points.append(
                EvalPoint(
                    day=day,
                    split=split,
                    new_from=max(midnight, low),
                    end=min(midnight + timedelta(days=1), high),
                )
            )
            day += timedelta(days=1)
    return points


@dataclass
class Context:
    """What a scenario builder needs: the prepared rows, the evaluation points and segments."""

    spark: SparkSession
    rows: DataFrame
    cutoffs: SplitCutoffs
    splits: tuple[str, ...]
    points: list[EvalPoint]
    high_degree: DataFrame

    def points_frame(self, lookback_days: int) -> DataFrame:
        rows = [
            (p.day, p.split, p.new_from, p.end, p.day - timedelta(days=max(lookback_days - 1, 0)))
            for p in self.points
        ]
        return self.spark.createDataFrame(
            rows,
            "eval_day date, split string, new_from timestamp, window_end timestamp, first_day date",
        ).withColumn("window_start", F.to_timestamp("first_day"))

    def rows_for(self, lookback_days: int) -> DataFrame:
        """The rows any point can see with this lookback (partition pruning on the date)."""
        first = min(p.day for p in self.points) - timedelta(days=max(lookback_days, 1))
        last = max(p.end for p in self.points)
        return self.rows.where(
            (F.col("transaction_date") >= F.lit(first)) & (F.col("timestamp") < F.lit(last))
        )

    def split_of(self, timestamp: Column) -> Column:
        """The split of a timestamp, null unless it is one of the splits being run."""
        split = self.cutoffs.split_column(timestamp)
        return F.when(split.isin(*self.splits), split)

    def without_high_degree(self, rows: DataFrame, column: str = "account_key") -> DataFrame:
        accounts = F.broadcast(self.high_degree.select(F.col("account_key").alias(column)))
        return rows.join(accounts, on=column, how="left_anti")


def windowed(rows: DataFrame, points: DataFrame, lookback_days: int) -> DataFrame:
    """Each row once per evaluation point that sees it, with ``is_new``.

    A row of day ``d`` is seen by the points of days ``d`` to ``d + lookback_days - 1`` whose
    end is after it; it is new at the point of its own day and split.
    """
    days = F.sequence(
        F.col("transaction_date"), F.date_add(F.col("transaction_date"), lookback_days - 1)
    )
    return (
        rows.withColumn("eval_day", F.explode(days))
        .join(F.broadcast(points), on="eval_day")
        .where(F.col("timestamp") < F.col("window_end"))
        .withColumn("is_new", F.col("timestamp") >= F.col("new_from"))
        .drop("new_from", "first_day")
    )


def _formats(rows: DataFrame, formats: Sequence[str] | None) -> DataFrame:
    return rows if not formats else rows.where(F.col("payment_format").isin(*formats))


def _metrics(**columns: Column) -> Column:
    pairs: list[Column] = []
    for name, value in columns.items():
        pairs += [F.lit(name), value.cast("double")]
    return F.create_map(*pairs)


def _with_ids(candidates: DataFrame, linked: DataFrame) -> DataFrame:
    """Attach the sorted ``transaction_ids`` of ``linked`` rows to candidates, by ``_KEY``."""
    ids = (
        linked.join(candidates.select(*_KEY), on=_KEY, how="left_semi")
        .groupBy(*_KEY)
        .agg(F.array_sort(F.collect_set("transaction_id")).alias("transaction_ids"))
    )
    return candidates.join(ids, on=_KEY)


def _account_output(candidates: DataFrame) -> DataFrame:
    return candidates.select(
        "split",
        "account_key",
        F.lit(None).cast("string").alias("transaction_id"),
        "window_start",
        "window_end",
        "alert_time",
        F.col("score").cast("double").alias("score"),
        "metrics",
        "transaction_ids",
    )


def _passes(score: Column, scenario: Any) -> Column:
    """``score`` passes the scenario's tuned parameter at its current value."""
    value = F.lit(float(scenario.threshold))
    return score >= value if scenario.direction == "min" else score <= value


def _param(scenario: Any, name: str) -> float:
    return float(getattr(scenario.parameters, name))


# Account scenarios over a window -------------------------------------------------------------


def _counted_window(
    ctx: Context, scenario: Any, rows: DataFrame, score: str, **metrics: Column
) -> DataFrame:
    """Candidates from rows already keyed by ``account_key``: aggregate each window into
    ``metrics``, keep the windows with new activity whose ``score`` (one of the metrics)
    passes, and link every row of the window."""
    points = ctx.points_frame(scenario.lookback_days)
    if getattr(scenario.parameters, "exclude_high_degree", False):
        rows = ctx.without_high_degree(rows)
    rows = rows.persist(StorageLevel.MEMORY_AND_DISK)
    stats = (
        windowed(rows, points, scenario.lookback_days)
        .groupBy(*_KEY, "window_start", "window_end")
        .agg(
            F.max("is_new").alias("_new"),
            F.max("timestamp").alias("alert_time"),
            *(value.alias(name) for name, value in metrics.items()),
        )
        .withColumn("score", F.col(score))
    )
    candidates = (
        stats.where(F.col("_new") & _passes(F.col("score"), scenario))
        .withColumn("metrics", _metrics(**{name: F.col(name) for name in metrics}))
        .localCheckpoint()
    )
    subjects = candidates.select("account_key").distinct()
    linked = windowed(
        rows.join(subjects, on="account_key", how="left_semi"), points, scenario.lookback_days
    )
    result = _account_output(_with_ids(candidates, linked)).localCheckpoint()
    rows.unpersist()
    return result


def structuring(ctx: Context, scenario: Any) -> DataFrame:
    """Transfers sent in ``[threshold * (1 - margin), threshold)`` USD; score: how many."""
    p = scenario.parameters
    low = p.reporting_threshold_usd * (1 - p.margin)
    rows = _formats(ctx.rows_for(scenario.lookback_days), p.payment_formats).where(
        (F.col("amount_usd") >= low) & (F.col("amount_usd") < p.reporting_threshold_usd)
    )
    rows = rows.withColumnRenamed("sender_key", "account_key")
    return _counted_window(
        ctx,
        scenario,
        rows,
        "transfers",
        transfers=F.count(F.lit(1)),
        total_usd=usd_sum(F.col("amount_usd")),
        counterparties=F.count_distinct("receiver_key"),
    )


def fan(ctx: Context, scenario: Any) -> DataFrame:
    """Distinct counterparties paid (``out``) or paid by (``in``) in the window."""
    p = scenario.parameters
    subject, other = (
        ("sender_key", "receiver_key") if p.direction == "out" else ("receiver_key", "sender_key")
    )
    rows = _formats(ctx.rows_for(scenario.lookback_days), p.payment_formats).where(
        F.col("amount_usd") >= p.min_amount_usd
    )
    if p.cross_bank_only:
        rows = rows.where("cross_bank")
    rows = rows.withColumnRenamed(subject, "account_key").withColumnRenamed(other, "counterparty")
    return _counted_window(
        ctx,
        scenario,
        rows,
        "counterparties",
        counterparties=F.count_distinct("counterparty"),
        transfers=F.count(F.lit(1)),
        total_usd=usd_sum(F.col("amount_usd")),
    )


def _flows(ctx: Context, scenario: Any) -> DataFrame:
    """Each transfer at both ends: ``direction`` ``in`` for the receiver, ``out`` for the
    sender, keyed by ``account_key``, with the currency on that end."""
    p = scenario.parameters
    rows = _formats(ctx.rows_for(scenario.lookback_days), p.payment_formats)
    columns = ["transaction_id", "timestamp", "transaction_date", "amount_usd"]
    flows = rows.select(
        F.col("receiver_key").alias("account_key"),
        F.lit("in").alias("direction"),
        F.col("receiving_currency").alias("currency"),
        *columns,
    ).unionByName(
        rows.select(
            F.col("sender_key").alias("account_key"),
            F.lit("out").alias("direction"),
            F.col("payment_currency").alias("currency"),
            *columns,
        )
    )
    if p.exclude_high_degree:
        flows = ctx.without_high_degree(flows)
    return flows


def _in_then_out(
    ctx: Context,
    scenario: Any,
    *,
    min_inflow_usd: float,
    out_filter: Callable[[], Column],
    in_aggregates: Mapping[str, Column] | None = None,
    finish: Callable[[DataFrame], DataFrame],
) -> DataFrame:
    """Shared by pass-through and currency change: per window, the in-flow, then the out-flow
    after the first in-flow that ``out_filter`` keeps (it may use ``in_aggregates``, extra
    aggregates of the in-flow by name); ``finish`` scores and filters the windows."""
    extra = dict(in_aggregates or {})
    points = ctx.points_frame(scenario.lookback_days)
    flows = _flows(ctx, scenario).persist(StorageLevel.MEMORY_AND_DISK)
    seen = windowed(flows, points, scenario.lookback_days)
    is_in = F.col("direction") == "in"
    inflow = (
        seen.groupBy(*_KEY, "window_start", "window_end")
        .agg(
            F.min(F.when(is_in, F.col("timestamp"))).alias("first_in"),
            usd_sum(F.when(is_in, F.col("amount_usd"))).alias("in_usd"),
            F.count(F.when(is_in, F.lit(1))).alias("in_transfers"),
            F.max(F.when(is_in, F.col("is_new"))).alias("_new_in"),
            F.max(F.when(is_in, F.col("timestamp"))).alias("_last_in"),
            *(value.alias(name) for name, value in extra.items()),
        )
        .where(F.col("in_usd") >= min_inflow_usd)
    )
    after = (F.col("direction") == "out") & (F.col("timestamp") > F.col("first_in"))
    outflow = (
        seen.join(inflow.select(*_KEY, "first_in", *extra), on=_KEY)
        .where(after & out_filter())
        .groupBy(*_KEY)
        .agg(
            usd_sum(F.col("amount_usd")).alias("out_usd"),
            F.count(F.lit(1)).alias("out_transfers"),
            F.max("is_new").alias("_new_out"),
            F.max("timestamp").alias("_last_out"),
        )
    )
    joined = inflow.join(outflow, on=_KEY).where(
        F.coalesce("_new_in", F.lit(False)) | F.col("_new_out")
    )
    candidates = (
        finish(joined)
        .withColumn("alert_time", F.greatest("_last_in", "_last_out"))
        .localCheckpoint()
    )
    subjects = candidates.select("account_key").distinct()
    linked = (
        windowed(
            flows.join(subjects, on="account_key", how="left_semi"), points, scenario.lookback_days
        )
        .join(candidates.select(*_KEY, "first_in", *extra), on=_KEY)
        .where(is_in | (after & out_filter()))
    )
    result = _account_output(_with_ids(candidates, linked)).localCheckpoint()
    flows.unpersist()
    return result


def pass_through(ctx: Context, scenario: Any) -> DataFrame:
    """Out-flow after the first in-flow, as a share of the in-flow between ``min_pass_ratio``
    and ``max_pass_ratio``, all of it within ``max_hours`` of the first in-flow; score: the tuned
    one of those hours, that ratio or the in-flow."""
    p = scenario.parameters

    def finish(joined: DataFrame) -> DataFrame:
        ratio = F.col("out_usd") / F.col("in_usd")
        hours = (F.unix_timestamp("_last_out") - F.unix_timestamp("first_in")) / 3600
        score = {"max_hours": hours, "min_pass_ratio": ratio, "min_inflow_usd": F.col("in_usd")}
        return (
            joined.where((ratio >= p.min_pass_ratio) & (ratio <= p.max_pass_ratio))
            .where(hours <= p.max_hours)
            .withColumn("score", score[scenario.tuning.parameter])
            .withColumn(
                "metrics",
                _metrics(
                    in_usd=F.col("in_usd"),
                    out_usd=F.col("out_usd"),
                    pass_ratio=ratio,
                    in_transfers=F.col("in_transfers"),
                    out_transfers=F.col("out_transfers"),
                    hours_first_in_to_last_out=hours,
                ),
            )
        )

    return _in_then_out(
        ctx,
        scenario,
        min_inflow_usd=p.min_inflow_usd,
        out_filter=lambda: F.lit(True),
        finish=finish,
    )


def currency_change(ctx: Context, scenario: Any) -> DataFrame:
    """Out-flow, after the first in-flow, in currencies the window's in-flows did not use;
    score: the smaller of that and the in-flow (what changed currency in the account)."""

    def finish(joined: DataFrame) -> DataFrame:
        return (
            joined.withColumn("score", F.least("in_usd", "out_usd"))
            .where(_passes(F.col("score"), scenario))
            .withColumn(
                "metrics",
                _metrics(
                    in_usd=F.col("in_usd"),
                    out_other_currency_usd=F.col("out_usd"),
                    in_currencies=F.size("in_currencies"),
                    in_transfers=F.col("in_transfers"),
                    out_transfers=F.col("out_transfers"),
                ),
            )
        )

    in_currencies = F.collect_set(F.when(F.col("direction") == "in", F.col("currency")))
    return _in_then_out(
        ctx,
        scenario,
        min_inflow_usd=0.0,
        out_filter=lambda: ~F.array_contains(F.col("in_currencies"), F.col("currency")),
        in_aggregates={"in_currencies": in_currencies},
        finish=finish,
    )


def activity_change(ctx: Context, scenario: Any) -> DataFrame:
    """A day's value on one side against the account's daily mean over the previous
    ``lookback_days`` (days before the data begin do not count); score: the ratio, or the
    day's value when that is the tuned parameter."""
    p = scenario.parameters
    history = scenario.lookback_days
    subject = "sender_key" if p.side == "out" else "receiver_key"
    rows = ctx.rows_for(history).withColumnRenamed(subject, "account_key")
    if p.exclude_high_degree:
        rows = ctx.without_high_degree(rows)
    rows = rows.persist(StorageLevel.MEMORY_AND_DISK)
    points = ctx.points_frame(1)
    current = (
        windowed(rows, points, 1)
        .groupBy(*_KEY, "window_start", "window_end")
        .agg(
            usd_sum(F.col("amount_usd")).alias("current_usd"),
            F.count(F.lit(1)).alias("transfers"),
            F.max("is_new").alias("_new"),
            F.max("timestamp").alias("alert_time"),
        )
    )
    current = current.where(F.col("_new") & (F.col("current_usd") >= p.min_current_usd))
    daily = rows.groupBy("account_key", "transaction_date").agg(
        usd_sum(F.col("amount_usd"), exact=True).alias("usd")
    )
    past = (
        daily.withColumn(
            "eval_day",
            F.explode(
                F.sequence(
                    F.date_add("transaction_date", 1), F.date_add("transaction_date", history)
                )
            ),
        )
        .groupBy("account_key", "eval_day")
        .agg(F.sum("usd").cast("double").alias("history_usd"))
    )
    data_start = ctx.cutoffs.start.date()
    history_days = F.least(F.lit(history), F.datediff("eval_day", F.lit(data_start)))
    baseline = F.coalesce(F.col("history_usd"), F.lit(0.0)) / F.col("history_days")
    ratio = F.col("current_usd") / F.greatest(F.col("baseline_usd"), F.lit(p.baseline_floor_usd))
    score = F.col("current_usd") if scenario.tuning.parameter == "min_current_usd" else ratio
    scored = (
        current.join(past, on=["account_key", "eval_day"], how="left")
        .withColumn("history_days", history_days)
        .where(F.col("history_days") >= 1)
        .withColumn("baseline_usd", baseline)
        .withColumn("ratio", ratio)
        .where(F.col("ratio") >= p.min_ratio)
        .withColumn("score", score)
    )
    candidates = scored.withColumn(
        "metrics",
        _metrics(
            current_usd=F.col("current_usd"),
            baseline_daily_usd=F.col("baseline_usd"),
            ratio=F.col("ratio"),
            history_days=F.col("history_days"),
            transfers=F.col("transfers"),
        ),
    ).localCheckpoint()
    subjects = candidates.select("account_key").distinct()
    linked = windowed(rows.join(subjects, on="account_key", how="left_semi"), points, 1)
    result = _account_output(_with_ids(candidates, linked)).localCheckpoint()
    rows.unpersist()
    return result


# Cycles --------------------------------------------------------------------------------------


def _prune(edges: DataFrame) -> DataFrame:
    """Drop edges at accounts that do not both send and receive, until none is left to drop:
    such an account cannot lie on a cycle."""
    count = edges.count()
    for _ in range(MAX_PRUNE_ROUNDS):
        both = (
            edges.select(F.col("src").alias("node"))
            .distinct()
            .join(edges.select(F.col("dst").alias("node")).distinct(), on="node")
        )
        pruned = (
            edges.join(both.withColumnRenamed("node", "src"), on="src", how="left_semi")
            .join(both.withColumnRenamed("node", "dst"), on="dst", how="left_semi")
            .localCheckpoint()
        )
        remaining = pruned.count()
        edges = pruned
        if remaining == count:
            return edges
        count = remaining
    raise RulesError(f"edge pruning did not converge in {MAX_PRUNE_ROUNDS} rounds")


def cycle(ctx: Context, scenario: Any) -> DataFrame:
    """Time-ordered simple cycles of ``min_hops`` to ``max_hops`` hops within
    ``lookback_days``; score: the smallest hop amount, or the number of hops.

    A hop is an *edge*: one day's transfers from one account to another, summed. A path is
    extended by an edge leaving its last account no earlier than the path's arrival there
    (time order is checked with each edge's first and last transfer) and within the span; it
    closes into a cycle when the edge returns to its first account. Every rotation of a cycle
    that respects time order is the same cycle, kept once, at its earliest start.
    """
    p = scenario.parameters
    span = scenario.lookback_days * _SECONDS_PER_DAY
    tuned = scenario.tuning.parameter
    max_hops, floor = int(p.max_hops), p.min_hop_usd
    rows = _formats(ctx.rows_for(scenario.lookback_days), p.payment_formats)
    rows = ctx.without_high_degree(ctx.without_high_degree(rows, "sender_key"), "receiver_key")
    edges = (
        rows.groupBy(
            F.col("sender_key").alias("src"), F.col("receiver_key").alias("dst"), "transaction_date"
        )
        .agg(
            F.min("timestamp").alias("t0"),
            F.max("timestamp").alias("t1"),
            usd_sum(F.col("amount_usd")).alias("usd"),
            F.collect_list("transaction_id").alias("ids"),
        )
        .where(F.col("usd") >= floor)
        .withColumn("eid", F.xxhash64("src", "dst", "transaction_date"))
        .localCheckpoint()
    )
    graph_edges = _prune(edges.select("eid", "src", "dst", "t0", "t1", "usd"))
    step = graph_edges.select(
        F.col("src").alias("end"),
        F.col("dst").alias("next"),
        F.col("eid").alias("e_id"),
        F.col("t0").alias("e_t0"),
        F.col("t1").alias("e_t1"),
        F.col("usd").alias("e_usd"),
    )
    paths = graph_edges.select(
        F.col("src").alias("start"),
        F.col("dst").alias("end"),
        F.array("src", "dst").alias("nodes"),
        F.array("eid").alias("eids"),
        F.col("t0").alias("t_first"),
        F.col("t0").alias("t_arrive"),
        F.col("t1").alias("t_last"),
        F.col("usd").alias("min_usd"),
        F.col("usd").alias("total_usd"),
    ).localCheckpoint()
    found = []
    for hops in range(2, max_hops + 1):
        arrive = F.greatest("t_arrive", "e_t0")
        extended = (
            paths.join(step, on="end")
            .where(F.col("e_t1") >= F.col("t_arrive"))
            .where(F.unix_timestamp(arrive) - F.unix_timestamp("t_first") <= span)
            .select(
                "start",
                "next",
                "nodes",
                F.array_append("eids", F.col("e_id")).alias("eids"),
                "t_first",
                arrive.alias("t_arrive"),
                F.greatest("t_last", "e_t1").alias("t_last"),
                F.least("min_usd", "e_usd").alias("min_usd"),
                (F.col("total_usd") + F.col("e_usd")).alias("total_usd"),
            )
            .localCheckpoint()
        )
        if hops >= p.min_hops:
            found.append(
                extended.where(F.col("next") == F.col("start")).withColumn("hops", F.lit(hops))
            )
        if hops < max_hops:
            paths = (
                extended.where(~F.array_contains("nodes", F.col("next")))
                .select(
                    "start",
                    F.col("next").alias("end"),
                    F.array_append("nodes", F.col("next")).alias("nodes"),
                    "eids",
                    "t_first",
                    "t_arrive",
                    "t_last",
                    "min_usd",
                    "total_usd",
                )
                .localCheckpoint()
            )
    schema = (
        "start string, eids array<bigint>, t_first timestamp, t_last timestamp,"
        " min_usd double, total_usd double, hops int"
    )
    cycles = ctx.spark.createDataFrame([], schema)
    for part in found:
        cycles = cycles.unionByName(
            part.select("start", "eids", "t_first", "t_last", "min_usd", "total_usd", "hops")
        )
    # One row per cycle (its set of edges), at the rotation that starts first.
    cycles = (
        cycles.withColumn("cycle_key", F.array_sort("eids"))
        .groupBy("cycle_key")
        .agg(
            F.min_by(
                F.struct("start", "t_first", "t_last", "min_usd", "total_usd", "hops"), "t_first"
            ).alias("c")
        )
        .select("cycle_key", "c.*")
        .withColumn("split", ctx.split_of(F.col("t_last")))
        .where(F.col("split").isNotNull())
    )
    score = F.col("hops") if tuned == "max_hops" else F.col("min_usd")
    cycles = cycles.withColumn("score", score.cast("double")).where(
        _passes(F.col("score"), scenario)
    )
    ids = (
        cycles.select("cycle_key", F.explode("cycle_key").alias("eid"))
        .join(edges.select("eid", "ids"), on="eid")
        .groupBy("cycle_key")
        .agg(F.array_sort(F.flatten(F.collect_list("ids"))).alias("transaction_ids"))
    )
    return cycles.join(ids, on="cycle_key").select(
        "split",
        F.col("start").alias("account_key"),
        F.lit(None).cast("string").alias("transaction_id"),
        F.col("t_first").alias("window_start"),
        (F.col("t_last") + F.expr("INTERVAL 1 MINUTE")).alias("window_end"),
        F.col("t_last").alias("alert_time"),
        "score",
        _metrics(
            hops=F.col("hops"),
            min_hop_usd=F.col("min_usd"),
            total_usd=F.col("total_usd"),
            span_hours=(F.unix_timestamp("t_last") - F.unix_timestamp("t_first")) / 3600,
        ).alias("metrics"),
        "transaction_ids",
    )


# Transaction scenarios -----------------------------------------------------------------------


def _transaction_output(rows: DataFrame, ctx: Context, **metrics: Column) -> DataFrame:
    tick = F.expr(f"INTERVAL {int(TICK.total_seconds())} SECONDS")
    return (
        rows.withColumn("split", ctx.split_of(F.col("timestamp")))
        .where(F.col("split").isNotNull())
        .select(
            "split",
            F.lit(None).cast("string").alias("account_key"),
            "transaction_id",
            F.col("timestamp").alias("window_start"),
            (F.col("timestamp") + tick).alias("window_end"),
            F.col("timestamp").alias("alert_time"),
            F.col("score").cast("double").alias("score"),
            _metrics(amount_usd=F.col("amount_usd"), **metrics).alias("metrics"),
            F.array("transaction_id").alias("transaction_ids"),
        )
    )


def _in_run(ctx: Context) -> DataFrame:
    """Rows of the splits being run (transaction scenarios need no lookback)."""
    first = min(p.new_from for p in ctx.points)
    last = max(p.end for p in ctx.points)
    return ctx.rows.where(
        (F.col("transaction_date") >= F.lit(first.date()))
        & (F.col("timestamp") >= F.lit(first))
        & (F.col("timestamp") < F.lit(last))
    )


def round_amount(ctx: Context, scenario: Any) -> DataFrame:
    """Transfers of a whole multiple of ``round_unit`` in their own currency; score: USD."""
    p = scenario.parameters
    rows = _formats(_in_run(ctx), p.payment_formats).where(
        F.col("amount_paid") % F.lit(p.round_unit) == 0
    )
    rows = rows.withColumn("score", F.col("amount_usd")).where(_passes(F.col("score"), scenario))
    return _transaction_output(rows, ctx, round_unit=F.lit(p.round_unit))


def transaction_risk(ctx: Context, scenario: Any) -> DataFrame:
    """Transfers in the configured formats, route and sender segment, optionally only to a
    counterparty the sender has never paid before; score: USD."""
    p = scenario.parameters
    rows = _formats(_in_run(ctx), p.payment_formats)
    if p.route == "cross_bank":
        rows = rows.where("cross_bank")
    elif p.route == "same_bank":
        rows = rows.where(~F.col("cross_bank"))
    segment = F.broadcast(ctx.high_degree.select(F.col("account_key").alias("sender_key")))
    if p.sender_segment == "high_degree":
        rows = rows.join(segment, on="sender_key", how="left_semi")
    elif p.sender_segment == "regular":
        rows = rows.join(segment, on="sender_key", how="left_anti")
    rows = rows.withColumn("score", F.col("amount_usd")).where(_passes(F.col("score"), scenario))
    if p.new_counterparty_only:
        # The first transfer of a pair is new; only earlier rows decide that.
        first = ctx.rows.groupBy("sender_key", "receiver_key").agg(
            F.min("timestamp").alias("_first")
        )
        rows = rows.join(first, on=["sender_key", "receiver_key"]).where(
            F.col("timestamp") == F.col("_first")
        )
    return _transaction_output(rows, ctx, cross_bank=F.col("cross_bank").cast("int"))


BUILDERS: dict[str, Callable[[Context, Any], DataFrame]] = {
    "structuring": structuring,
    "pass_through": pass_through,
    "fan": fan,
    "cycle": cycle,
    "round_amount": round_amount,
    "transaction_risk": transaction_risk,
    "activity_change": activity_change,
    "currency_change": currency_change,
}


def candidates(ctx: Context, scenario: Any) -> DataFrame:
    """Every candidate of ``scenario`` down to its most permissive tuning value."""
    built = BUILDERS[scenario.type](ctx, scenario.at_permissive())
    subject = F.coalesce("account_key", "transaction_id")
    content = F.concat_ws(
        "\x1f",
        F.lit(scenario.id),
        F.col("split"),
        subject,
        F.date_format("window_start", "yyyy-MM-dd HH:mm"),
        F.date_format("window_end", "yyyy-MM-dd HH:mm"),
        F.array_join("transaction_ids", ","),
    )
    return built.select(*_BUILT).select(
        "split",
        F.lit(scenario.id).alias("scenario_id"),
        F.substring(F.sha2(content, 256), 1, 24).alias("alert_id"),
        F.lit(scenario.unit).alias("unit"),
        F.lit(scenario.severity).alias("severity"),
        "account_key",
        "transaction_id",
        "window_start",
        "window_end",
        "alert_time",
        F.lit(scenario.tuning.parameter).alias("score_parameter"),
        "score",
        "metrics",
        F.size("transaction_ids").alias("transactions"),
        "transaction_ids",
    )


def alerts_of(candidate_rows: DataFrame, rules: RuleSet) -> DataFrame:
    """The candidates that pass each scenario's current threshold."""
    condition: Any = F.lit(False)
    for scenario in rules.enabled:
        condition = condition | (
            (F.col("scenario_id") == scenario.id) & _passes(F.col("score"), scenario)
        )
    return candidate_rows.where(condition)


# The job -------------------------------------------------------------------------------------


def build_context(
    spark: SparkSession,
    transactions: DataFrame,
    cutoffs: SplitCutoffs,
    rules: RuleSet,
    splits: Sequence[str] = RUN_SPLITS,
    rates: DataFrame | None = None,
) -> Context:
    ordered = tuple(s for s in SPLIT_ORDER if s in splits)
    points = eval_points(cutoffs, ordered)
    if not points:
        raise RulesError(f"no evaluation point in splits {list(splits)}")
    rows = prepare(transactions, rates).persist(StorageLevel.MEMORY_AND_DISK)
    minimum = rules.segments.high_degree.min_counterparties
    high_degree = high_degree_accounts(rows, cutoffs, minimum).localCheckpoint()
    return Context(spark, rows, cutoffs, ordered, points, high_degree)


def _clear(directory: Path, splits: Sequence[str]) -> None:
    for split in splits:
        shutil.rmtree(directory / f"split={split}", ignore_errors=True)


def run_rules(
    spark: SparkSession,
    paths: DatasetPaths,
    rules: RuleSet,
    *,
    splits: Sequence[str] = RUN_SPLITS,
    thresholds: str = "config",
) -> dict[str, Any]:
    """Run every enabled scenario on ``splits``; write candidates, alerts and ``run.json``.

    Only the partitions of the splits being run are replaced.
    """
    if not paths.splits_file.exists():
        raise RulesError(f"{paths.splits_file} not found; run: fincrime splits --dataset ...")
    cutoffs = read_cutoffs(paths)
    started = time.perf_counter()
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    ctx = build_context(spark, transactions, cutoffs, rules, splits)
    high_degree = ctx.high_degree.count()
    log.info("%s: %d high-degree accounts in train", paths.dataset, high_degree)
    timings: dict[str, float] = {"prepare": round(time.perf_counter() - started, 1)}
    _clear(paths.rule_candidates_dir, ctx.splits)
    _clear(paths.alerts_dir, ctx.splits)
    for scenario in rules.enabled:
        step = time.perf_counter()
        candidates(ctx, scenario).write.mode("append").partitionBy("split", "scenario_id").parquet(
            str(paths.rule_candidates_dir)
        )
        timings[scenario.id] = round(time.perf_counter() - step, 1)
        log.info("%s: %s in %.1f s", paths.dataset, scenario.id, timings[scenario.id])
    written = spark.read.parquet(str(paths.rule_candidates_dir)).where(
        F.col("split").isin(*ctx.splits)
    )
    step = time.perf_counter()
    alerts_of(written, rules).write.mode("append").partitionBy("split", "scenario_id").parquet(
        str(paths.alerts_dir)
    )
    timings["alerts"] = round(time.perf_counter() - step, 1)
    counts = {
        (r["split"], r["scenario_id"]): r.asDict()
        for r in written.groupBy("split", "scenario_id")
        .agg(F.count(F.lit(1)).alias("candidates"))
        .collect()
    }
    alert_counts = {
        (r["split"], r["scenario_id"]): r["alerts"]
        for r in spark.read.parquet(str(paths.alerts_dir))
        .where(F.col("split").isin(*ctx.splits))
        .groupBy("split", "scenario_id")
        .agg(F.count(F.lit(1)).alias("alerts"))
        .collect()
    }
    ctx.rows.unpersist()
    timings["total"] = round(time.perf_counter() - started, 1)
    run = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "splits": list(ctx.splits),
        "thresholds": thresholds,
        "high_degree_accounts": high_degree,
        "high_degree_min_counterparties": rules.segments.high_degree.min_counterparties,
        "scenarios": [
            {
                "id": s.id,
                "type": s.type,
                "unit": s.unit,
                "parameter": s.tuning.parameter,
                "direction": s.direction,
                "threshold": s.threshold,
                "permissive": s.permissive,
                "by_split": {
                    split: {
                        "candidates": int(counts.get((split, s.id), {}).get("candidates", 0)),
                        "alerts": int(alert_counts.get((split, s.id), 0)),
                    }
                    for split in ctx.splits
                },
            }
            for s in rules.enabled
        ],
        "timings_s": timings,
    }
    paths.rules_run_file.parent.mkdir(parents=True, exist_ok=True)
    paths.rules_run_file.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return run


def tuned_thresholds(paths: DatasetPaths) -> dict[str, float | None]:
    """The thresholds ``fincrime rules-eval`` chose on the validation split (None: off)."""
    if not paths.rules_evaluation_file.exists():
        raise RulesError(
            f"{paths.rules_evaluation_file} not found; run: fincrime rules-eval --dataset ..."
        )
    document = json.loads(paths.rules_evaluation_file.read_text(encoding="utf-8"))
    return {s["scenario_id"]: s["chosen_value"] for s in document["chosen"]}
