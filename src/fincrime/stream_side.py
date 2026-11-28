"""The side tables the streaming scorer reads from batch, and how it reads them.

Some inputs of the champion's features are not computed one transfer at a time, in streaming
as in a bank: they come from the nightly batch, which publishes them for the next day.
``fincrime stream-prepare --dataset <name>`` (Spark) writes them to ``gold/stream/side/``:

* ``accounts.parquet``: every account key and its 64-bit id (``xxhash64``), the key of the
  snapshot graph files;
* ``hubs.parquet``: the high-degree segment, accounts with ``segments.high_degree.
  min_counterparties`` or more counterparties in the train split (as the rules engine);
* ``candidates.parquet``: the account scenarios' candidates of the rules engine (the table
  ``fincrime features`` reads), one row per scenario, account and minute from which the daily
  batch has them (``features.available_at``), with the best score of that minute;
* ``rates.parquet``: the US-dollar rate of each currency and day (``gold/profile/fx_rates``);
* ``side.json``: row counts and the inputs' dates.

The daily snapshot graph metrics are read where ``fincrime features`` wrote them
(``gold/features/graph_snapshots``, one file per day). ``load_side`` reads all of it with
pyarrow; no Spark is needed to score.
"""

import json
import logging
import shutil
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.graph_features import METRICS
from fincrime.stream_state import SideTables, Transfer

log = logging.getLogger(__name__)

# The published fields of a transfer: what the producer puts on the topic. The label
# (``is_laundering``) is not among them, and neither is anything derived from the patterns file.
PAYLOAD_COLUMNS = Transfer._fields


class SideTableError(RuntimeError):
    """A side table is missing or was built from other inputs."""


def prepare_side_tables(spark: Any, paths: DatasetPaths, ruleset: Any) -> dict[str, Any]:
    """Write ``gold/stream/side/`` from the silver transactions, the profile's rates, the split
    cut-offs and the feature job's rule candidates; return ``side.json``."""
    from pyspark.sql import functions as F

    from fincrime import features, rules
    from fincrime.splits import read_cutoffs

    for needed in (paths.features_file, paths.feature_rule_candidates_dir, paths.splits_file):
        if not needed.exists():
            raise SideTableError(f"{needed} not found; run: fincrime features --dataset ...")
    started = time.perf_counter()
    out = paths.stream_side_dir
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    cutoffs = read_cutoffs(paths)
    rates = spark.read.parquet(str(paths.profile_table("fx_rates")))
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    spec = features.read_feature_spec(paths)
    rows = features.prepare(transactions, rates, spec["codes"]["payment_currency"])

    keys = (
        rows.select(F.col("sender_key").alias("account_key"))
        .union(rows.select(F.col("receiver_key").alias("account_key")))
        .distinct()
        .select("account_key", F.xxhash64("account_key").alias("account_id"))
    )
    accounts = keys.toPandas()
    pq.write_table(pa.Table.from_pandas(accounts, preserve_index=False), out / "accounts.parquet")

    minimum = ruleset.segments.high_degree.min_counterparties
    hubs = rules.high_degree_accounts(rows.where(~F.col("is_self")), cutoffs, minimum).toPandas()
    pq.write_table(
        pa.Table.from_pandas(hubs[["account_key"]], preserve_index=False), out / "hubs.parquet"
    )

    candidates = spark.read.parquet(str(paths.feature_rule_candidates_dir))
    parts = []
    for scenario in ruleset.enabled:
        if scenario.unit != "account":
            continue
        best = F.max("score") if scenario.direction == "min" else F.min("score")
        parts.append(
            candidates.where(F.col("scenario_id") == scenario.id)
            .select(
                "account_key",
                (features.available_at(scenario.type).cast("long") / 60)
                .cast("long")
                .alias("minute"),
                "score",
            )
            .groupBy("account_key", "minute")
            .agg(best.alias("score"))
            .withColumn("scenario_id", F.lit(scenario.id))
        )
    table = parts[0]
    for part in parts[1:]:
        table = table.unionByName(part)
    frame = table.select("scenario_id", "account_key", "minute", "score").toPandas()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), out / "candidates.parquet")

    rate_rows = rates.select("currency", "transaction_date", "usd_per_unit").toPandas()
    pq.write_table(pa.Table.from_pandas(rate_rows, preserve_index=False), out / "rates.parquet")

    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features_generated_at": spec["generated_at"],
        "accounts": len(accounts),
        "hubs": len(hubs),
        "high_degree_min_counterparties": minimum,
        "candidates": len(frame),
        "candidates_by_scenario": {
            str(k): int(v) for k, v in frame["scenario_id"].value_counts().sort_index().items()
        },
        "rates": len(rate_rows),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "side.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def _snapshot_reader(directory: Path):
    names = list(METRICS)

    def read(day: date) -> tuple[np.ndarray, np.ndarray] | None:
        path = directory / f"snapshot-{day.isoformat()}.parquet"
        if not path.exists():
            return None
        table = pq.read_table(path, columns=["account", *names])
        ids = table.column("account").to_numpy()
        values = np.column_stack(
            [table.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names]
        )
        return ids, values

    return read


def load_side(paths: DatasetPaths) -> SideTables:
    """The side tables of ``gold/stream/side`` as the online state takes them."""
    side_dir = paths.stream_side_dir
    if not (side_dir / "side.json").exists():
        raise SideTableError(f"{side_dir} not found; run: fincrime stream-prepare --dataset ...")
    document = json.loads((side_dir / "side.json").read_text(encoding="utf-8"))
    spec = json.loads(paths.features_file.read_text(encoding="utf-8"))
    if document["features_generated_at"] != spec["generated_at"]:
        raise SideTableError(
            "the side tables were built from other features; run: fincrime stream-prepare"
        )
    accounts = pq.read_table(side_dir / "accounts.parquet")
    hubs = pq.read_table(side_dir / "hubs.parquet").column("account_key").to_pylist()
    candidates = pq.read_table(side_dir / "candidates.parquet")
    rates_table = pq.read_table(side_dir / "rates.parquet")
    rates = {
        (c, d): r
        for c, d, r in zip(
            rates_table.column("currency").to_pylist(),
            rates_table.column("transaction_date").to_pylist(),
            rates_table.column("usd_per_unit").to_pylist(),
            strict=True,
        )
    }
    score = pc.fill_null(candidates.column("score").cast(pa.float64()), float("nan"))
    return SideTables(
        rates=rates,
        accounts=(
            accounts.column("account_key").to_pylist(),
            accounts.column("account_id").to_numpy(),
        ),
        hubs=set(hubs),
        candidates=(
            candidates.column("scenario_id").to_pylist(),
            candidates.column("account_key").to_pylist(),
            candidates.column("minute").to_numpy(),
            score.to_numpy(),
        ),
        snapshot=_snapshot_reader(paths.graph_snapshots_dir),
    )


def silver_batches(
    paths: DatasetPaths,
    start: datetime | None,
    end: datetime | None,
    batch_rows: int = 65_536,
):
    """Silver transactions with ``start <= timestamp < end`` in time order, day by day, as
    pyarrow record batches of the published columns (never the label)."""
    dataset = pds.dataset(paths.silver("transactions"), format="parquet", partitioning="hive")
    partitioned = {
        p.split("transaction_date=")[1].split("/")[0]
        for p in (f.replace("\\", "/") for f in dataset.files)
        if "transaction_date=" in p
    }
    if partitioned:
        days = sorted(date.fromisoformat(d) for d in partitioned)
    else:
        stamps = dataset.to_table(columns=["timestamp"]).column("timestamp")
        if len(stamps) == 0:
            return
        first, last = pc.min_max(stamps).values()
        first_day, last_day = first.as_py().date(), last.as_py().date()
        days = [first_day + timedelta(days=k) for k in range((last_day - first_day).days + 1)]
    columns = list(PAYLOAD_COLUMNS)
    for day in days:
        if start is not None and day < start.date():
            continue
        if end is not None and day > end.date():
            continue
        low = datetime.combine(day, datetime.min.time())
        high = low + timedelta(days=1)
        if start is not None:
            low = max(low, start)
        if end is not None:
            high = min(high, end)
        condition = (pc.field("timestamp") >= pa.scalar(low, pa.timestamp("ns"))) & (
            pc.field("timestamp") < pa.scalar(high, pa.timestamp("ns"))
        )
        if partitioned:
            condition = condition & (pc.field("transaction_date") == day.isoformat())
        table = dataset.to_table(columns=columns, filter=condition)
        if table.num_rows == 0:
            continue
        table = table.sort_by([("timestamp", "ascending"), ("transaction_id", "ascending")])
        yield from table.to_batches(max_chunksize=batch_rows)


def transfers_of(batch: pa.RecordBatch | pa.Table) -> list[Transfer]:
    """Rows of the payload columns as ``Transfer`` tuples (minute timestamps, decimal strings)."""
    columns = []
    for name in PAYLOAD_COLUMNS:
        column = batch.column(name)
        if name == "timestamp":
            column = pc.strftime(column, format="%Y-%m-%dT%H:%M")
        elif name in ("amount_paid", "amount_received"):
            column = column.cast(pa.string())
        columns.append(column.to_pylist())
    return [Transfer(*row) for row in zip(*columns, strict=True)]
