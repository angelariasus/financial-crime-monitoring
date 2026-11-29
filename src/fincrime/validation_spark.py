"""The validation checks that need Spark: identity facts, the segment's lookahead and the
prefix check of the features on the real data.

``fincrime validate-spark --dataset <name>`` writes under ``gold/validation/facts/``:

* ``identity/``: for every transaction of validation, test and the tail, whether its sender,
  its receiver or its pair (either direction) had a laundering transaction in train, and
  whether each end transacted in train at all. These read the labels: they are facts for the
  validation, never features.
* ``high_degree.json``: when each account of the high-degree segment reached the segment's
  threshold of distinct counterparties inside train, and how many train transactions touch a
  segment account before that moment (where the segment flag looks ahead), with their
  laundering. Aggregates only: no account is named.

``fincrime validate-prefix --dataset <name> --cut <minute>`` copies the silver transactions
before the cut into a scratch lake, rebuilds every feature there with the same splits file and
scenarios, and compares every feature of every transaction before the cut with the full
feature table. With ``--rates full`` the dollar rates of the full data are passed in, so any
difference means a feature read a row at or after the cut; with ``--rates prefix`` the rates
are recomputed on the cut data, which measures the one input known to look ahead within a day.
"""

import json
import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from fincrime import fx
from fincrime.datasets import DatasetPaths
from fincrime.features import build_features, read_feature_spec
from fincrime.scenarios import RuleSet
from fincrime.splits import TRAIN, read_cutoffs, with_split
from fincrime.transforms import party_key
from fincrime.validation import validation_dir
from fincrime.validation_stats import classify_differences

log = logging.getLogger(__name__)

FACT_SPLITS = ("validation", "test", "tail")


def _keys(transactions: DataFrame) -> DataFrame:
    return transactions.select(
        "transaction_id",
        "timestamp",
        "is_laundering",
        party_key("sender").alias("sender_key"),
        party_key("receiver").alias("receiver_key"),
    )


def identity_facts(spark: SparkSession, paths: DatasetPaths, out: Path) -> dict[str, Any]:
    """Per scored transaction: its ends' and pair's laundering in train (see module doc)."""
    cutoffs = read_cutoffs(paths)
    rows = with_split(_keys(spark.read.parquet(str(paths.silver("transactions")))), cutoffs)
    train = rows.where(F.col("split") == TRAIN)
    bad = train.where("is_laundering")
    bad_accounts = (
        bad.select(F.col("sender_key").alias("key"))
        .union(bad.select(F.col("receiver_key").alias("key")))
        .distinct()
    )
    seen = (
        train.select(F.col("sender_key").alias("key"))
        .union(train.select(F.col("receiver_key").alias("key")))
        .distinct()
    )
    pair = F.when(
        F.col("sender_key") < F.col("receiver_key"),
        F.concat_ws("|", "sender_key", "receiver_key"),
    ).otherwise(F.concat_ws("|", "receiver_key", "sender_key"))
    bad_pairs = bad.select(pair.alias("pair")).distinct()
    scored = rows.where(F.col("split").isin(*FACT_SPLITS)).withColumn("pair", pair)

    def flag(frame: DataFrame, table: DataFrame, left: str, right: str, name: str) -> DataFrame:
        marked = table.select(F.col(right).alias(left)).withColumn(name, F.lit(True))
        return frame.join(marked, left, "left")

    facts = flag(scored, bad_accounts, "sender_key", "key", "sender_bad")
    facts = flag(facts, bad_accounts, "receiver_key", "key", "receiver_bad")
    facts = flag(facts, seen, "sender_key", "key", "sender_seen")
    facts = flag(facts, seen, "receiver_key", "key", "receiver_seen")
    facts = flag(facts, bad_pairs, "pair", "pair", "pair_bad")
    columns = ["sender_bad", "receiver_bad", "pair_bad", "sender_seen", "receiver_seen"]
    facts = facts.select(
        "transaction_id", "split", *(F.coalesce(F.col(c), F.lit(False)).alias(c) for c in columns)
    )
    facts.write.mode("overwrite").partitionBy("split").parquet(str(out))
    counts = (
        spark.read.parquet(str(out))
        .groupBy("split")
        .agg(
            F.count(F.lit(1)).alias("rows"),
            *(F.sum(F.col(c).cast("long")).alias(c) for c in columns),
        )
        .collect()
    )
    return {r["split"]: r.asDict() for r in counts}


def high_degree_facts(spark: SparkSession, paths: DatasetPaths, minimum: int) -> dict[str, Any]:
    """When each segment account reached ``minimum`` counterparties in train (see module doc)."""
    cutoffs = read_cutoffs(paths)
    rows = _keys(spark.read.parquet(str(paths.silver("transactions"))))
    train = rows.where(
        (F.col("timestamp") < F.lit(cutoffs.validation_start))
        & (F.col("sender_key") != F.col("receiver_key"))
    )
    ends = train.select(
        F.col("sender_key").alias("key"), F.col("receiver_key").alias("other"), "timestamp"
    ).unionByName(
        train.select(
            F.col("receiver_key").alias("key"), F.col("sender_key").alias("other"), "timestamp"
        )
    )
    first = ends.groupBy("key", "other").agg(F.min("timestamp").alias("first_seen"))
    ranked = first.withColumn(
        "rank",
        F.row_number().over(Window.partitionBy("key").orderBy("first_seen", "other")),
    )
    totals = first.groupBy("key").agg(F.count(F.lit(1)).alias("counterparties"))
    reached = (
        ranked.where(F.col("rank") == minimum)
        .select("key", F.col("first_seen").alias("reached_at"))
        .join(totals, "key")
    )
    hubs = reached.collect()
    start = cutoffs.start
    reached_hours = sorted((r["reached_at"] - start).total_seconds() / 3_600 for r in hubs)
    marks = spark.createDataFrame(
        [(r["key"], r["reached_at"]) for r in hubs], "key string, reached_at timestamp"
    )
    touching = (
        rows.where(F.col("timestamp") < F.lit(cutoffs.validation_start))
        .join(F.broadcast(marks.withColumnRenamed("key", "sender_key")), "sender_key", "left")
        .withColumnRenamed("reached_at", "sender_reached")
        .join(
            F.broadcast(
                marks.withColumnRenamed("key", "receiver_key").withColumnRenamed(
                    "reached_at", "receiver_reached"
                )
            ),
            "receiver_key",
            "left",
        )
    )
    early = (
        F.col("sender_reached").isNotNull() & (F.col("timestamp") < F.col("sender_reached"))
    ) | (F.col("receiver_reached").isNotNull() & (F.col("timestamp") < F.col("receiver_reached")))
    any_hub = F.col("sender_reached").isNotNull() | F.col("receiver_reached").isNotNull()
    row = touching.agg(
        F.count(F.lit(1)).alias("train_rows"),
        F.sum(F.col("is_laundering").cast("long")).alias("train_laundering"),
        F.sum(any_hub.cast("long")).alias("rows_touching_segment"),
        F.sum((any_hub & F.col("is_laundering")).cast("long")).alias("laundering_touching_segment"),
        F.sum(early.cast("long")).alias("rows_before_threshold"),
        F.sum((early & F.col("is_laundering")).cast("long")).alias("laundering_before_threshold"),
    ).collect()[0]
    train_hours = (cutoffs.validation_start - start).total_seconds() / 3_600
    return {
        "min_counterparties": minimum,
        "accounts": len(hubs),
        "train_hours": train_hours,
        "hours_to_threshold": {
            "min": reached_hours[0] if reached_hours else None,
            "median": reached_hours[len(reached_hours) // 2] if reached_hours else None,
            "max": reached_hours[-1] if reached_hours else None,
        },
        "counterparties_in_train": sorted(int(r["counterparties"]) for r in hubs),
        **{k: int(v or 0) for k, v in row.asDict().items()},
    }


def validation_facts(spark: SparkSession, paths: DatasetPaths) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = validation_dir(paths) / "facts"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = read_feature_spec(paths)
    identity = identity_facts(spark, paths, out_dir / "identity")
    step = time.perf_counter()
    high_degree = high_degree_facts(spark, paths, int(spec["high_degree_min_counterparties"]))
    high_degree["segment_accounts_in_features"] = spec.get("high_degree_accounts")
    (out_dir / "high_degree.json").write_text(json.dumps(high_degree, indent=2) + "\n", "utf-8")
    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "identity": identity,
        "high_degree": high_degree,
        "timings_s": {
            "identity": round(step - started, 1),
            "high_degree": round(time.perf_counter() - step, 1),
        },
    }
    (out_dir / "facts.json").write_text(json.dumps(document, indent=2, default=str) + "\n", "utf-8")
    return document


# The prefix check -----------------------------------------------------------------------------


def prefix_lake(
    spark: SparkSession, paths: DatasetPaths, cut: datetime, rates: str, root: Path
) -> DatasetPaths:
    """A scratch lake holding the silver transactions before ``cut``, the splits file and the
    dollar rates (of the full data, or recomputed on the cut rows)."""
    shutil.rmtree(root, ignore_errors=True)
    scratch = DatasetPaths(root, paths.dataset)
    rows = spark.read.parquet(str(paths.silver("transactions"))).where(
        F.col("timestamp") < F.lit(cut)
    )
    rows.write.mode("overwrite").partitionBy("transaction_date").parquet(
        str(scratch.silver("transactions"))
    )
    if rates == "full":
        full = spark.read.parquet(str(paths.profile_table("fx_rates")))
    else:
        full = fx.usd_rates(spark.read.parquet(str(scratch.silver("transactions"))))
    full.write.mode("overwrite").parquet(str(scratch.profile_table("fx_rates")))
    scratch.splits_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paths.splits_file, scratch.splits_file)
    return scratch


def compare_features(
    spark: SparkSession, full: DatasetPaths, cut_lake: DatasetPaths, cut: datetime, names: list[str]
) -> dict[str, Any]:
    """Every feature of every transaction before ``cut``: equal (NaN equal to NaN, null to
    null) in both tables, or not."""
    a = spark.read.parquet(str(full.features_table)).where(F.col("timestamp") < F.lit(cut))
    b = spark.read.parquet(str(cut_lake.features_table))
    a = a.select("transaction_id", *(F.col(n).alias(f"a_{n}") for n in names))
    b = b.select("transaction_id", *(F.col(n).alias(f"b_{n}") for n in names))
    joined = a.join(b, "transaction_id", "full_outer")
    aggregates = [
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.col(f"a_{names[0]}").isNull().cast("long")).alias("only_in_cut"),
        F.sum(F.col(f"b_{names[0]}").isNull().cast("long")).alias("only_in_full"),
    ]
    for n in names:
        differs = ~F.col(f"a_{n}").eqNullSafe(F.col(f"b_{n}"))
        aggregates.append(F.sum(differs.cast("long")).alias(f"d_{n}"))
        a_n, b_n = F.col(f"a_{n}"), F.col(f"b_{n}")
        # NaN and null sort above every number in Spark: only pairs of numbers are measured,
        # and a number against NaN or null is counted apart.
        numbers = a_n.isNotNull() & b_n.isNotNull() & ~F.isnan(a_n) & ~F.isnan(b_n)
        gap = F.when(numbers, F.abs(a_n - b_n))
        aggregates.append(F.max(gap).alias(f"m_{n}"))
        aggregates.append(F.max(gap / F.greatest(F.abs(a_n), F.lit(1e-12))).alias(f"r_{n}"))
        aggregates.append(F.sum((differs & ~numbers).cast("long")).alias(f"x_{n}"))
    row = joined.agg(*aggregates).collect()[0].asDict()
    per_feature = {
        n: {
            "rows_different": int(row[f"d_{n}"] or 0),
            "max_abs_difference": row[f"m_{n}"],
            "max_relative_difference": row[f"r_{n}"],
            "rows_missing_on_one_side": int(row[f"x_{n}"] or 0),
        }
        for n in names
        if row[f"d_{n}"]
    }
    return {
        "rows_compared": int(row["rows"]),
        "rows_only_in_full": int(row["only_in_full"] or 0),
        "rows_only_in_cut": int(row["only_in_cut"] or 0),
        "values_compared": int(row["rows"]) * len(names),
        "values_different": sum(v["rows_different"] for v in per_feature.values()),
        "features_different": per_feature,
    }


def score_effect(
    spark: SparkSession,
    full: DatasetPaths,
    cut_lake: DatasetPaths,
    cut: datetime,
    names: list[str],
    work: Path,
) -> dict[str, Any]:
    """The champion's scores of the validation and test transactions before the cut whose
    features differ between the two tables, scored on each table: how far they move and how
    many decisions change at the champion's thresholds (the others score identically)."""
    import numpy as np
    import pyarrow.dataset as pds

    from fincrime.validation_runs import Champion

    champion = Champion.of(full)
    used = champion.names
    a = (
        spark.read.parquet(str(full.features_table))
        .where((F.col("timestamp") < F.lit(cut)) & F.col("split").isin("validation", "test"))
        .select("transaction_id", "split", *(F.col(n).alias(f"a_{n}") for n in names))
    )
    b = spark.read.parquet(str(cut_lake.features_table)).select(
        "transaction_id", *(F.col(n).alias(f"b_{n}") for n in names)
    )
    differs = None
    for n in names:
        one = ~F.col(f"a_{n}").eqNullSafe(F.col(f"b_{n}"))
        differs = one if differs is None else differs | one
    a.join(b, "transaction_id").where(differs).select(
        "split", *(f"a_{n}" for n in used), *(f"b_{n}" for n in used)
    ).write.mode("overwrite").parquet(str(work))
    booster = champion.booster()
    points = {p: champion.threshold(p) for p in ("best_f1", "budget_10", "budget_100")}
    out: dict[str, Any] = {}
    for batch in pds.dataset(work, format="parquet").to_batches(batch_size=262_144):
        split = batch.column(0).to_numpy(zero_copy_only=False)
        Xa = np.column_stack([batch.column(f"a_{n}").to_numpy(zero_copy_only=False) for n in used])
        Xb = np.column_stack([batch.column(f"b_{n}").to_numpy(zero_copy_only=False) for n in used])
        sa = booster.predict(Xa.astype(np.float32), num_iteration=champion.rounds)
        sb = booster.predict(Xb.astype(np.float32), num_iteration=champion.rounds)
        for name in np.unique(split):
            m = split == name
            entry = out.setdefault(
                str(name), {"rows": 0, "max_abs_score_change": 0.0, "decision_changes": {}}
            )
            entry["rows"] += int(m.sum())
            delta = np.abs(sa[m] - sb[m])
            entry["max_abs_score_change"] = max(
                entry["max_abs_score_change"], float(delta.max()) if len(delta) else 0.0
            )
            for p, t in points.items():
                changed = int(((sa[m] >= t) != (sb[m] >= t)).sum())
                entry["decision_changes"][p] = entry["decision_changes"].get(p, 0) + changed
    return out


def prefix_check(
    spark: SparkSession,
    paths: DatasetPaths,
    ruleset: RuleSet,
    cut: datetime,
    *,
    rates: str = "full",
    keep_scratch: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    tag = f"{cut:%Y%m%dT%H%M}-{rates}"
    root = paths.data_dir / "validation" / "prefix" / f"{paths.dataset}-{tag}"
    scratch = prefix_lake(spark, paths, cut, rates, root)
    copied = time.perf_counter()
    spec = build_features(spark, scratch, ruleset)
    built = time.perf_counter()
    names = list(read_feature_spec(paths)["features"])
    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cut": cut.isoformat(timespec="minutes"),
        "rates": rates,
        "features": len(names),
        "rows_in_cut_lake": spec["rows"],
        **compare_features(spark, paths, scratch, cut, names),
    }
    compared = time.perf_counter()
    if document["values_different"]:
        document["classified"] = classify_differences(document["features_different"])
        document["score_effect"] = score_effect(spark, paths, scratch, cut, names, root / "pairs")
    document["timings_s"] = {
        "copy": round(copied - started, 1),
        "features": round(built - copied, 1),
        "compare": round(compared - built, 1),
        "score_effect": round(time.perf_counter() - compared, 1),
    }
    out = validation_dir(paths) / f"prefix-{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")
    if not keep_scratch:
        shutil.rmtree(root, ignore_errors=True)
    return document
