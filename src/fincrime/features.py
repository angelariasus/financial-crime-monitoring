"""Features of every transaction for the supervised model, without leakage, with Spark.

``fincrime features --dataset <name>`` reads the silver transactions, the gold US-dollar rates
(``gold/profile/fx_rates``), the split cut-offs and the scenarios file, and writes under
``gold/features/``:

* ``transactions/``: one row per transaction, partitioned by ``split``: ``transaction_id``,
  ``timestamp`` and every feature of ``FEATURE_GROUPS`` (float32, NaN when undefined);
* ``rule_candidates/``: the rules engine's candidates on every split, train included;
* ``graph_snapshots/``: the graph metrics of each day's snapshot (``fincrime.graph_features``);
* ``features.json``: the feature list by group, the categorical features and their codes, the
  windows, the tie rule, row counts and timings.

**No labels.** The job reads the transactions through ``rules.INPUT_COLUMNS``, which leave out
``is_laundering``; it never reads the patterns file. A test checks it.

**Time.** Every feature of a transaction at minute ``t`` is a function of the transaction's own
fields and of rows strictly before ``t``. The clock has minute resolution, and rows of the same
minute do not see each other (the tie rule): the order of two transfers within a minute is
unknown. By group:

* *own*: the transaction's fields only (amount, format, currencies, route, hour, ...);
* *sender and receiver history* (``s_`` and ``r_``): the account's transfers in the windows
  of ``history.WINDOWS`` before ``t`` (``fincrime.history``);
* *pair*: earlier transfers between the same two accounts, either way (dollar sums exact, as
  in the history);
* *pattern*: short temporal cycles and scatter-gather paths through the transaction's ends,
  made of transfers in the ``PATTERN_WINDOW_MIN`` minutes before ``t``, each path in time order;
* *graph*: the ends' metrics in the snapshot of the days before the transaction's day;
* *rules*: for each account scenario, the most recent candidate of each end that the daily batch
  had produced by ``t`` (a candidate counts from the end of its evaluation point, when the batch
  that computes it has run, never from its last transfer: a candidate's existence at that last
  transfer would reveal that no later transfer joined it that day); for each transaction
  scenario, whether the transaction itself is a candidate;
* *segment*: whether each end is a high-degree account, from the train split as in the rules.

Two inputs are not strictly causal, and both are documented in ``docs/model.md``: the dollar
rate of a currency on a day is computed over that day's transfers (in AMLworld the implied rates
vary by less than 2e-4 over the whole period), and the high-degree segment of a train
transaction uses the whole train split, as the rules engine does (a lookahead inside train only:
validation and test see train as the past).
"""

import json
import logging
import shutil
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from fincrime import fx, graph, history, rules
from fincrime.datasets import DatasetPaths
from fincrime.graph_features import METRICS, snapshot_edges, snapshot_metrics
from fincrime.scenarios import PAYMENT_FORMATS, RuleSet
from fincrime.splits import SplitCutoffs, read_cutoffs

log = logging.getLogger(__name__)

PATTERN_WINDOW_MIN = 3 * 1_440
GRAPH_LOOKBACK_DAYS = 7
HISTORY_BUCKETS = 2048
TIE_RULE = (
    "A transaction at minute t sees rows with timestamps strictly before t. The clock has"
    " minute resolution and rows of the same minute do not see each other."
)

OWN_FEATURES = (
    "amount_usd",
    "log_amount_usd",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "cross_bank",
    "cross_currency",
    "self_transfer",
    "hour",
    "weekday",
    "round_100",
    "round_1000",
    "whole_amount",
)
CATEGORICAL = ("payment_format", "payment_currency", "receiving_currency")
PAIR_FEATURES = (
    "pair_prior_n",
    "pair_prior_usd",
    "pair_gap_min",
    "pair_reverse_n",
    "pair_reverse_gap_min",
)
PATTERN_FEATURES = ("cycle2_n", "cycle3_n", "sg_paths_n", "sg_gather_n")
SEGMENT_FEATURES = ("s_high_degree", "r_high_degree")
ENDS = ("s", "r")


class FeatureError(RuntimeError):
    """The features cannot be built (no splits file, no rates, a key collision)."""


# Inputs --------------------------------------------------------------------------------------


def _codes(column: Column, values: Sequence[str]) -> Column:
    """The index of ``column`` in ``values``; null for a value not in the list."""
    expression: Any = None
    for i, value in enumerate(values):
        expression = (F if expression is None else expression).when(column == value, F.lit(i))
    return expression


def prepare(transactions: DataFrame, rates: DataFrame, currencies: Sequence[str]) -> DataFrame:
    """The rows every feature group reads: no label, US dollars, keys and integer ids.

    ``sender_id`` and ``receiver_id`` are 64-bit hashes of the account keys, ``minute`` the
    timestamp in whole minutes since the epoch.
    """
    rows = transactions.select(*rules.INPUT_COLUMNS)
    rows = graph.with_party_keys(fx.with_amount_usd(rows, rates))
    return rows.select(
        "transaction_id",
        "timestamp",
        "transaction_date",
        (F.col("timestamp").cast("long") / 60).cast("long").alias("minute"),
        "sender_key",
        "receiver_key",
        F.xxhash64("sender_key").alias("sender_id"),
        F.xxhash64("receiver_key").alias("receiver_id"),
        "sender_bank_id",
        "receiver_bank_id",
        (F.col("sender_key") == F.col("receiver_key")).alias("is_self"),
        "payment_format",
        _codes(F.col("payment_format"), PAYMENT_FORMATS).alias("format_code"),
        _codes(F.col("payment_currency"), currencies).alias("paid_code"),
        _codes(F.col("receiving_currency"), currencies).alias("received_code"),
        "payment_currency",
        "receiving_currency",
        "amount_paid",
        F.coalesce(F.col("amount_usd"), F.lit(0.0)).alias("amount_usd"),
    )


def check_ids(rows: DataFrame) -> int:
    """Raise if two account keys share an id; return the number of accounts."""
    ends = rows.select(F.col("sender_key").alias("k"), F.col("sender_id").alias("i")).unionByName(
        rows.select(F.col("receiver_key").alias("k"), F.col("receiver_id").alias("i"))
    )
    counts = ends.distinct().agg(
        F.count(F.lit(1)).alias("pairs"), F.count_distinct("i").alias("ids")
    )
    row = counts.first()
    if row["pairs"] != row["ids"]:
        raise FeatureError("two account keys hash to the same id")
    return int(row["ids"])


def _flag(condition: Column) -> Column:
    return condition.cast("float")


def own_features(rows: DataFrame, *keep: str | Column) -> DataFrame:
    """``transaction_id``, the ``keep`` columns and the features of the transaction itself."""
    amount = F.col("amount_paid")
    return rows.select(
        "transaction_id",
        *keep,
        F.col("amount_usd").cast("float").alias("amount_usd"),
        F.log10(F.greatest(F.col("amount_usd"), F.lit(1e-6))).cast("float").alias("log_amount_usd"),
        F.col("format_code").cast("float").alias("payment_format"),
        F.col("paid_code").cast("float").alias("payment_currency"),
        F.col("received_code").cast("float").alias("receiving_currency"),
        _flag(F.col("sender_bank_id") != F.col("receiver_bank_id")).alias("cross_bank"),
        _flag(F.col("payment_currency") != F.col("receiving_currency")).alias("cross_currency"),
        _flag(F.col("is_self")).alias("self_transfer"),
        F.hour("timestamp").cast("float").alias("hour"),
        F.dayofweek("timestamp").cast("float").alias("weekday"),
        _flag(amount % 100 == 0).alias("round_100"),
        _flag(amount % 1000 == 0).alias("round_1000"),
        _flag(amount % 1 == 0).alias("whole_amount"),
    )


# History -------------------------------------------------------------------------------------


def _history_schema(names: Sequence[str]) -> str:
    return "account long, minute long, " + ", ".join(f"{n} float" for n in names)


def history_features(rows: DataFrame, windows: dict[str, int] = history.WINDOWS) -> DataFrame:
    """Per (account, minute) at which the account transacts: ``fincrime.history`` features.

    Events are the non-self transfers at both ends; queries every transaction's sender and
    receiver at its minute (self-transfers included). Rows are grouped by a hash bucket of the
    account so that each Python call handles many accounts at once.
    """
    names = history.feature_names(windows)
    others = rows.where(~F.col("is_self"))
    is_ach = F.col("payment_format") == "ACH"
    common = [F.lit(0).alias("kind"), "minute", F.col("amount_usd").alias("usd")]
    events = others.select(
        F.col("sender_id").alias("account"),
        *common,
        F.lit(True).alias("outgoing"),
        F.col("receiver_id").alias("counterparty"),
        F.col("receiver_bank_id").cast("long").alias("bank"),
        F.coalesce("paid_code", F.lit(-1)).cast("long").alias("currency"),
        is_ach.alias("ach"),
    ).unionByName(
        others.select(
            F.col("receiver_id").alias("account"),
            *common,
            F.lit(False).alias("outgoing"),
            F.col("sender_id").alias("counterparty"),
            F.col("sender_bank_id").cast("long").alias("bank"),
            F.coalesce("received_code", F.lit(-1)).cast("long").alias("currency"),
            is_ach.alias("ach"),
        )
    )
    queries = (
        rows.select(F.col("sender_id").alias("account"), "minute")
        .unionByName(rows.select(F.col("receiver_id").alias("account"), "minute"))
        .distinct()
        .select(
            "account",
            F.lit(1).alias("kind"),
            "minute",
            F.lit(0.0).alias("usd"),
            F.lit(False).alias("outgoing"),
            F.lit(0).cast("long").alias("counterparty"),
            F.lit(0).cast("long").alias("bank"),
            F.lit(0).cast("long").alias("currency"),
            F.lit(False).alias("ach"),
        )
    )

    def compute(group: pd.DataFrame) -> pd.DataFrame:
        ev = group[group["kind"] == 0]
        qu = group[group["kind"] == 1]
        values = history.account_history(
            {c: ev[c].to_numpy() for c in ev.columns},
            {"account": qu["account"].to_numpy(), "minute": qu["minute"].to_numpy()},
            windows,
        )
        out = pd.DataFrame(values, columns=names)
        out.insert(0, "minute", qu["minute"].to_numpy())
        out.insert(0, "account", qu["account"].to_numpy())
        return out

    bucket = F.pmod(F.col("account"), F.lit(HISTORY_BUCKETS))
    return (
        events.unionByName(queries)
        .withColumn("bucket", bucket)
        .groupBy("bucket")
        .applyInPandas(compute, _history_schema(names))
    )


# Pairs and patterns --------------------------------------------------------------------------


def pair_usd(rows: DataFrame) -> DataFrame:
    """``pair_prior_usd``: the exact dollar sum of the earlier transfers of the transaction's
    directed pair (``history.prior_sums``; a floating-point running sum would depend on the order
    of the rows). Rows are grouped by a hash bucket of the pair."""
    pairs = rows.select(
        "transaction_id", "sender_id", "receiver_id", "minute", F.col("amount_usd").alias("usd")
    )

    def compute(group: pd.DataFrame) -> pd.DataFrame:
        _, sender = np.unique(group["sender_id"].to_numpy(), return_inverse=True)
        receivers, receiver = np.unique(group["receiver_id"].to_numpy(), return_inverse=True)
        pair = sender.astype(np.int64) * len(receivers) + receiver
        minute = group["minute"].to_numpy()
        total = history.prior_sums(pair, minute, group["usd"].to_numpy(), pair, minute)
        return pd.DataFrame(
            {"transaction_id": group["transaction_id"], "pair_prior_usd": total.astype(np.float32)}
        )

    bucket = F.pmod(F.xxhash64("sender_id", "receiver_id"), F.lit(HISTORY_BUCKETS))
    return (
        pairs.withColumn("bucket", bucket)
        .groupBy("bucket")
        .applyInPandas(compute, "transaction_id string, pair_prior_usd float")
    )


def pair_features(rows: DataFrame) -> DataFrame:
    """Earlier transfers between the transaction's two accounts, in its direction and back."""
    low = F.least("sender_id", "receiver_id")
    high = F.greatest("sender_id", "receiver_id")
    forward = F.col("sender_id") <= F.col("receiver_id")
    past = (
        Window.partitionBy(low, high).orderBy("minute").rangeBetween(Window.unboundedPreceding, -1)
    )
    with_counts = rows.select(
        "transaction_id",
        "minute",
        "is_self",
        forward.alias("forward"),
        F.sum(forward.cast("long")).over(past).alias("n_up"),
        F.sum((~forward).cast("long")).over(past).alias("n_down"),
        F.max(F.when(forward, F.col("minute"))).over(past).alias("last_up"),
        F.max(F.when(~forward, F.col("minute"))).over(past).alias("last_down"),
    )
    fwd = F.col("forward")

    def pick(same: str, other: str, reverse: bool) -> Column:
        first, second = (other, same) if reverse else (same, other)
        return F.when(fwd, F.col(first)).otherwise(F.col(second))

    not_self = ~F.col("is_self")
    counts = with_counts.select(
        "transaction_id",
        F.coalesce(pick("n_up", "n_down", False), F.lit(0)).cast("float").alias("pair_prior_n"),
        (F.col("minute") - pick("last_up", "last_down", False)).cast("float").alias("pair_gap_min"),
        F.when(not_self, F.coalesce(pick("n_up", "n_down", True), F.lit(0)))
        .cast("float")
        .alias("pair_reverse_n"),
        F.when(not_self, F.col("minute") - pick("last_up", "last_down", True))
        .cast("float")
        .alias("pair_reverse_gap_min"),
    )
    return counts.join(pair_usd(rows), on="transaction_id").select("transaction_id", *PAIR_FEATURES)


def pattern_features(
    rows: DataFrame, hubs: DataFrame, window_min: int = PATTERN_WINDOW_MIN
) -> DataFrame:
    """Short temporal patterns through each non-self transfer ``s -> r`` at minute ``t``.

    All of them are made of distinct (sender, receiver, minute) transfers in ``[t - window, t)``;
    a two-hop path ``a -> w -> b`` is in time order (its first transfer no later than its
    second) and never goes through a high-degree account ``w``, which bounds the search:

    * ``cycle2_n``: transfers ``r -> s`` (the transaction closes a two-step cycle);
    * ``cycle3_n``: distinct ``w`` with a path ``r -> w -> s`` (it closes a three-step cycle);
    * ``sg_paths_n``: distinct ``w`` with a path ``s -> w -> r`` (``s`` already reached ``r``);
    * ``sg_gather_n``: distinct ``u`` (not high-degree) that paid ``s`` and reached ``r`` through
      another account (the transaction completes a scatter-gather from ``u`` to ``r``).

    Transactions without any pattern get 0; self-transfers get null.
    """
    hub_ids = F.broadcast(hubs.select(F.col("account_id").alias("w")))
    transfers = (
        rows.where(~F.col("is_self"))
        .select(F.col("sender_id").alias("a"), F.col("receiver_id").alias("b"), "minute")
        .distinct()
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    first_leg = transfers.select("a", F.col("b").alias("w"), F.col("minute").alias("t1")).join(
        hub_ids, on="w", how="left_anti"
    )
    second_leg = transfers.select(F.col("a").alias("w"), "b", F.col("minute").alias("t2"))
    paths = (
        first_leg.join(second_leg, on="w")
        .where(
            (F.col("t1") <= F.col("t2"))
            & (F.col("t2") < F.col("t1") + window_min)
            & (F.col("a") != F.col("b"))
        )
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    queries = rows.where(~F.col("is_self")).select(
        "transaction_id",
        F.col("sender_id").alias("s"),
        F.col("receiver_id").alias("r"),
        F.col("minute").alias("t"),
    )
    # A path (t1, t2) is usable at t when t2 < t and t1 >= t - window.
    usable = (F.col("t2") < F.col("t")) & (F.col("t1") >= F.col("t") - window_min)

    def through(a: str, b: str, name: str) -> DataFrame:
        return (
            queries.join(paths.withColumnsRenamed({"a": a, "b": b}), on=[a, b])
            .where(usable)
            .groupBy("transaction_id")
            .agg(F.count_distinct("w").alias(name))
        )

    cycle3 = through("r", "s", "cycle3_n")
    sg_paths = through("s", "r", "sg_paths_n")
    cycle2 = (
        queries.join(transfers.withColumnsRenamed({"a": "r", "b": "s", "minute": "t0"}), ["r", "s"])
        .where((F.col("t0") < F.col("t")) & (F.col("t0") >= F.col("t") - window_min))
        .groupBy("transaction_id")
        .agg(F.count(F.lit(1)).alias("cycle2_n"))
    )
    hub_u = F.broadcast(hubs.select(F.col("account_id").alias("u")))
    hub_s = F.broadcast(hubs.select(F.col("account_id").alias("s")))
    sources = (
        queries.join(hub_s, on="s", how="left_anti")
        .join(transfers.withColumnsRenamed({"a": "u", "b": "s", "minute": "t0"}), on="s")
        .where(
            (F.col("t0") < F.col("t"))
            & (F.col("t0") >= F.col("t") - window_min)
            & (F.col("u") != F.col("r"))
        )
        .join(hub_u, on="u", how="left_anti")
        .select("transaction_id", "s", "r", "t", "u")
        .distinct()
    )
    gather = (
        sources.join(paths.withColumnsRenamed({"a": "u", "b": "r"}), on=["u", "r"])
        .where(usable & (F.col("w") != F.col("s")))
        .groupBy("transaction_id")
        .agg(F.count_distinct("u").alias("sg_gather_n"))
    )
    result = rows.select("transaction_id", "is_self")
    for part in (cycle2, cycle3, sg_paths, gather):
        result = result.join(part, on="transaction_id", how="left")
    return result.select(
        "transaction_id",
        *(
            F.when(~F.col("is_self"), F.coalesce(F.col(n), F.lit(0))).cast("float").alias(n)
            for n in PATTERN_FEATURES
        ),
    )


# Graph snapshots -----------------------------------------------------------------------------


def graph_snapshots(
    spark: SparkSession,
    rows: DataFrame,
    out_dir: Path,
    lookback_days: int = GRAPH_LOOKBACK_DAYS,
) -> dict[str, Any]:
    """Compute every day's snapshot metrics with igraph; write them to ``out_dir`` (Parquet,
    one file per day: ``account``, ``snapshot_date`` and ``METRICS``)."""
    first_day = rows.agg(F.min("transaction_date")).first()[0]
    last_day = rows.agg(F.max("transaction_date")).first()[0]
    edges = (
        rows.where(~F.col("is_self"))
        .select(
            F.datediff("transaction_date", F.lit(first_day)).alias("day"),
            F.col("sender_id").alias("src"),
            F.col("receiver_id").alias("dst"),
        )
        .distinct()
        .toPandas()
    )
    day = edges["day"].to_numpy()
    src = edges["src"].to_numpy()
    dst = edges["dst"].to_numpy()
    del edges
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = []
    for offset in range((last_day - first_day).days + 1):
        snapshot = first_day + timedelta(days=offset)
        s, d = snapshot_edges(day, src, dst, offset, lookback_days)
        nodes, values = snapshot_metrics(s, d)
        table = pa.table(
            {
                "account": nodes,
                "snapshot_date": pa.array([snapshot] * len(nodes), type=pa.date32()),
                **{m: values[m] for m in METRICS},
            }
        )
        pq.write_table(table, out_dir / f"snapshot-{snapshot.isoformat()}.parquet")
        sizes.append({"date": snapshot.isoformat(), "nodes": len(nodes), "edges": len(s)})
    return {"lookback_days": lookback_days, "snapshots": sizes}


def graph_features(spark: SparkSession, out_dir: Path) -> DataFrame:
    """Snapshot metrics keyed by (account, snapshot_date)."""
    return spark.read.parquet(str(out_dir))


# Rules ---------------------------------------------------------------------------------------


def rule_candidates(
    spark: SparkSession,
    transactions: DataFrame,
    cutoffs: SplitCutoffs,
    ruleset: RuleSet,
    out_dir: Path,
    rates: DataFrame,
) -> dict[str, float]:
    """Run every enabled scenario on every split, train included, at the dollar rates the
    other features use; write the candidates."""
    splits = tuple(cutoffs.bounds())
    ctx = rules.build_context(spark, transactions, cutoffs, ruleset, splits, rates)
    shutil.rmtree(out_dir, ignore_errors=True)
    timings = {}
    for scenario in ruleset.enabled:
        started = time.perf_counter()
        rules.candidates(ctx, scenario).write.mode("append").partitionBy(
            "split", "scenario_id"
        ).parquet(str(out_dir))
        timings[scenario.id] = round(time.perf_counter() - started, 1)
        log.info("rule candidates %s in %.1f s", scenario.id, timings[scenario.id])
    ctx.rows.unpersist()
    return timings


def available_at(scenario_type: str) -> Column:
    """When the daily batch has a candidate: the end of its evaluation point.

    Account scenarios over a window are computed at an evaluation point from the rows before its
    end (``window_end``). A cycle is made of whole days' transfers, so it is known at the
    midnight after its last transfer.
    """
    if scenario_type == "cycle":
        return F.to_timestamp(F.date_add(F.to_date("alert_time"), 1))
    return F.col("window_end")


def rule_features(
    candidates: DataFrame, rows: DataFrame, ruleset: RuleSet
) -> tuple[DataFrame, DataFrame, list[str], list[str]]:
    """Rule features per (account, minute) and per transaction.

    Account scenarios: for each end, the score of its most recent candidate available by the
    transaction's minute (``rule_<id>_score``; the best one if several became available at
    once) and the minutes since it became available (``rule_<id>_age_min``). Transaction
    scenarios: ``rule_<id>`` is 1 when the transaction is a candidate.
    """
    account_scenarios = [s for s in ruleset.enabled if s.unit == "account"]
    transaction_scenarios = [s for s in ruleset.enabled if s.unit == "transaction"]
    parts = []
    for s in account_scenarios:
        best = F.max("score") if s.direction == "min" else F.min("score")
        parts.append(
            candidates.where(F.col("scenario_id") == s.id)
            .select(
                F.xxhash64("account_key").alias("account"),
                (available_at(s.type).cast("long") / 60).cast("long").alias("minute"),
                "score",
            )
            .groupBy("account", "minute")
            .agg(best.alias(f"_score_{s.id}"))
            .withColumn(f"_at_{s.id}", F.col("minute"))
        )
    queries = (
        rows.select(F.col("sender_id").alias("account"), "minute")
        .unionByName(rows.select(F.col("receiver_id").alias("account"), "minute"))
        .distinct()
        .withColumn("kind", F.lit(1))
    )
    stream = queries
    for part in parts:
        stream = stream.unionByName(part.withColumn("kind", F.lit(0)), allowMissingColumns=True)
    so_far = (
        Window.partitionBy("account")
        .orderBy("minute", "kind")
        .rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )
    account_columns = []
    selected = [F.col("account"), F.col("minute")]
    for s in account_scenarios:
        score, age = f"rule_{s.id}_score", f"rule_{s.id}_age_min"
        selected += [
            F.last(f"_score_{s.id}", ignorenulls=True).over(so_far).cast("float").alias(score),
            (F.col("minute") - F.last(f"_at_{s.id}", ignorenulls=True).over(so_far))
            .cast("float")
            .alias(age),
        ]
        account_columns += [score, age]
    per_account = stream.select(*selected, "kind").where(F.col("kind") == 1).drop("kind")

    flags = [f"rule_{s.id}" for s in transaction_scenarios]
    ids = [s.id for s in transaction_scenarios]
    per_transaction = (
        candidates.where(F.col("scenario_id").isin(*ids) & F.col("transaction_id").isNotNull())
        .groupBy("transaction_id")
        .pivot("scenario_id", ids)
        .agg(F.lit(1.0))
    )
    per_transaction = rows.select("transaction_id").join(
        per_transaction, on="transaction_id", how="left"
    )
    per_transaction = per_transaction.select(
        "transaction_id",
        *(F.coalesce(F.col(i), F.lit(0.0)).cast("float").alias(f"rule_{i}") for i in ids),
    )
    return per_account, per_transaction, account_columns, flags


# The job -------------------------------------------------------------------------------------


def _prefixed(df: DataFrame, prefix: str, keys: Sequence[str]) -> DataFrame:
    return df.select(
        *(F.col(k).alias(f"{prefix}{k}") for k in keys),
        *(F.col(c).alias(f"{prefix}_{c}") for c in df.columns if c not in keys),
    )


def build_features(
    spark: SparkSession,
    paths: DatasetPaths,
    ruleset: RuleSet,
    *,
    reuse_rule_candidates: bool = False,
) -> dict[str, Any]:
    """Compute every feature group and write ``gold/features``; return ``features.json``."""
    if not paths.splits_file.exists():
        raise FeatureError(f"{paths.splits_file} not found; run: fincrime splits --dataset ...")
    rates_path = paths.profile_table("fx_rates")
    if not rates_path.exists():
        raise FeatureError(f"{rates_path} not found; run: fincrime profile --dataset ...")
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        log.info("%s: %s in %.1f s", paths.dataset, name, timings[name])
        return time.perf_counter()

    cutoffs = read_cutoffs(paths)
    # The snapshot edges reach Python through Arrow.
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    rates = spark.read.parquet(str(rates_path))
    currencies = sorted(r["currency"] for r in rates.select("currency").distinct().collect())
    rows = prepare(transactions, rates, currencies).persist(StorageLevel.MEMORY_AND_DISK)
    accounts = check_ids(rows)
    minimum = ruleset.segments.high_degree.min_counterparties
    hubs = (
        rules.high_degree_accounts(rows.where(~F.col("is_self")), cutoffs, minimum)
        .select(F.xxhash64("account_key").alias("account_id"))
        .localCheckpoint()
    )
    n_hubs = hubs.count()
    step = lap("prepare", started)

    shutil.rmtree(paths.features_table, ignore_errors=True)
    work = paths.features_dir / "_work"
    shutil.rmtree(work, ignore_errors=True)

    if reuse_rule_candidates and paths.feature_rule_candidates_dir.exists():
        rule_timings: dict[str, float] = {"reused": 0.0}
    else:
        rule_timings = rule_candidates(
            spark, transactions, cutoffs, ruleset, paths.feature_rule_candidates_dir, rates
        )
    step = lap("rule_candidates", step)

    graph_meta = graph_snapshots(spark, rows, paths.graph_snapshots_dir)
    step = lap("graph_snapshots", step)

    hist = history_features(rows)
    hist.write.mode("overwrite").parquet(str(work / "history"))
    step = lap("history", step)

    candidates = spark.read.parquet(str(paths.feature_rule_candidates_dir))
    per_account, per_transaction, rule_account_columns, rule_flags = rule_features(
        candidates, rows, ruleset
    )
    per_account.write.mode("overwrite").parquet(str(work / "rules_account"))
    per_transaction.write.mode("overwrite").parquet(str(work / "rules_transaction"))
    step = lap("rule_features", step)

    pair_features(rows).write.mode("overwrite").parquet(str(work / "pairs"))
    step = lap("pairs", step)
    pattern_features(rows, hubs).write.mode("overwrite").parquet(str(work / "patterns"))
    step = lap("patterns", step)

    # Everything known about an account at a minute, for both ends at once.
    snapshots = graph_features(spark, paths.graph_snapshots_dir)
    account_time = (
        spark.read.parquet(str(work / "history"))
        .join(spark.read.parquet(str(work / "rules_account")), on=["account", "minute"])
        .withColumn("snapshot_date", F.to_date(F.timestamp_seconds(F.col("minute") * 60)))
        .join(snapshots, on=["account", "snapshot_date"], how="left")
        .drop("snapshot_date")
    )
    account_time.write.mode("overwrite").parquet(str(work / "account_time"))
    account_time = spark.read.parquet(str(work / "account_time"))
    end_columns = [c for c in account_time.columns if c not in ("account", "minute")]
    step = lap("account_time", step)

    hub_flags = hubs.withColumn("_hub", F.lit(1.0))
    base = (
        own_features(
            rows,
            "timestamp",
            "minute",
            "sender_id",
            "receiver_id",
            cutoffs.split_column().alias("split"),
        )
        .join(spark.read.parquet(str(work / "pairs")), on="transaction_id")
        .join(spark.read.parquet(str(work / "patterns")), on="transaction_id")
        .join(spark.read.parquet(str(work / "rules_transaction")), on="transaction_id")
    )
    for end, key in (("s", "sender_id"), ("r", "receiver_id")):
        side = _prefixed(account_time, end, ["account", "minute"]).withColumnRenamed(
            f"{end}account", key
        )
        base = base.join(side.withColumnRenamed(f"{end}minute", "minute"), on=[key, "minute"])
        base = base.join(
            F.broadcast(hub_flags.select(F.col("account_id").alias(key), "_hub")),
            on=key,
            how="left",
        ).withColumn(f"{end}_high_degree", F.coalesce(F.col("_hub"), F.lit(0.0)).cast("float"))
        base = base.drop("_hub")

    history_names = history.feature_names()
    groups = {
        "own": list(OWN_FEATURES),
        "history": [f"{e}_{n}" for e in ENDS for n in history_names],
        "pair": list(PAIR_FEATURES),
        "pattern": list(PATTERN_FEATURES),
        "graph": [f"{e}_{m}" for e in ENDS for m in METRICS],
        "rules": [f"{e}_{c}" for e in ENDS for c in rule_account_columns] + rule_flags,
        "segment": list(SEGMENT_FEATURES),
    }
    expected = {f"{e}_{c}" for e in ENDS for c in end_columns}
    listed = set(groups["history"]) | set(groups["graph"]) | set(groups["rules"])
    missing = expected - listed
    if missing:
        raise FeatureError(f"end features without a group: {sorted(missing)}")
    names = [n for group in groups.values() for n in group]
    (
        base.where(F.col("split").isNotNull())
        .select("split", "transaction_id", "timestamp", *names)
        .write.mode("overwrite")
        .partitionBy("split")
        .parquet(str(paths.features_table))
    )
    step = lap("assemble", step)
    counts = {
        r["split"]: int(r["count"])
        for r in spark.read.parquet(str(paths.features_table)).groupBy("split").count().collect()
    }
    shutil.rmtree(work, ignore_errors=True)
    rows.unpersist()
    timings["total"] = round(time.perf_counter() - started, 1)
    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tie_rule": TIE_RULE,
        "label_columns_read": [],
        "windows_min": history.WINDOWS,
        "pattern_window_min": PATTERN_WINDOW_MIN,
        "graph": graph_meta,
        "groups": groups,
        "features": names,
        "categorical": list(CATEGORICAL),
        "codes": {
            "payment_format": list(PAYMENT_FORMATS),
            "payment_currency": currencies,
            "receiving_currency": currencies,
        },
        "rows": counts,
        "accounts": accounts,
        "high_degree_accounts": n_hubs,
        "high_degree_min_counterparties": minimum,
        "cutoffs": cutoffs.to_dict(),
        "rule_candidate_timings_s": rule_timings,
        "timings_s": timings,
    }
    paths.features_file.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def read_feature_spec(paths: DatasetPaths) -> dict[str, Any]:
    if not paths.features_file.exists():
        raise FeatureError(f"{paths.features_file} not found; run: fincrime features --dataset ...")
    return json.loads(paths.features_file.read_text(encoding="utf-8"))
