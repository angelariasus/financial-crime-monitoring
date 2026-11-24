"""Profile one dataset: aggregate tables of volumes, laundering, typologies and graph structure.

``fincrime profile`` reads the silver tables and writes, under ``gold/profile/``, one Parquet
table per aggregate (``PROFILE_TABLES``) and ``summary.json`` with the key numbers. Everything
that touches transactions runs in Spark; only the final aggregates, a few hundred rows at most,
are collected.

Labels used throughout: a transaction is ``licit``, ``typed`` (laundering listed in an attempt
of the patterns file) or ``untyped`` (laundering in no listed attempt). Amounts are compared in
US dollars (see ``fx``). The documented period is the number of days the paper gives for the
dataset, from its first day; ``in_window`` is false after it.
"""

import json
import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from fincrime import fx, graph
from fincrime.datasets import DOCUMENTED, DatasetPaths
from fincrime.transforms import account_key

log = logging.getLogger(__name__)

LICIT, TYPED, UNTYPED = "licit", "typed", "untyped"
CRYPTO_GROUP, NO_COUNTRY_GROUP = "Crypto", "No country"

# Amount bands in US dollars: decades from below $10 to $10M and above.
AMOUNT_BANDS = ("< 10", "10-100", "100-1K", "1K-10K", "10K-100K", "100K-1M", "1M-10M", ">= 10M")
HISTOGRAM_BINS_PER_DECADE = 4
# An entity holding at least this many accounts is a hub: one counterparty behind many nodes.
HUB_MIN_ACCOUNTS = 100
HUB_TABLE_ROWS = 20
# An account with at least this many distinct counterparties is a high-degree account.
HIGH_DEGREE = 1000
# Bands of accounts per entity: (largest count in the band, name); the last band is open.
ENTITY_SIZE_BANDS = (
    (1, "1"),
    (2, "2"),
    (5, "3-5"),
    (10, "6-10"),
    (99, "11-99"),
    (999, "100-999"),
    (None, ">= 1000"),
)

PROFILE_TABLES = (
    "daily",
    "payment_format",
    "payment_currency",
    "currency_pair",
    "amount_band",
    "amount_histogram",
    "round_amounts",
    "bank_side",
    "bank_route",
    "self_transfers",
    "fx_rates",
    "label_kinds",
    "label_payment_format",
    "attempts",
    "typologies",
    "typology_payment_format",
    "degree_distribution",
    "degree_by_label",
    "component_sizes",
    "entity_types",
    "entity_size",
    "hub_entities",
    "hub_involvement",
    "high_degree_senders",
)


# Enriched transactions -----------------------------------------------------------------------


def _bank_group(country: Column, crypto: Column) -> Column:
    return (
        F.when(crypto, F.lit(CRYPTO_GROUP))
        .when(country.isNotNull(), country)
        .otherwise(F.lit(NO_COUNTRY_GROUP))
    )


def enrich(
    transactions: DataFrame,
    banks: DataFrame,
    pattern_transactions: DataFrame,
    rates: DataFrame,
    window_end: date | None,
) -> DataFrame:
    """Silver transactions with what the profile groups by.

    Adds ``sender_key``/``receiver_key``, ``amount_usd``, ``label`` (licit/typed/untyped),
    ``is_self``, ``same_bank``, ``cross_currency``, ``sender_group``/``receiver_group`` (the
    bank's country, ``Crypto`` or ``No country``), ``crypto_involved`` and ``in_window``.
    """
    typed_ids = (
        pattern_transactions.select("transaction_id").distinct().withColumn("_typed", F.lit(True))
    )
    bank_side = banks.select("bank_id", "bank_country", "is_crypto_bank")

    def side(prefix: str) -> DataFrame:
        return F.broadcast(
            bank_side.select(
                F.col("bank_id").alias(f"{prefix}_bank_id"),
                _bank_group(F.col("bank_country"), F.col("is_crypto_bank")).alias(
                    f"{prefix}_group"
                ),
                F.col("is_crypto_bank").alias(f"_{prefix}_crypto"),
            )
        )

    enriched = (
        graph.with_party_keys(fx.with_amount_usd(transactions, rates))
        .join(F.broadcast(typed_ids), on="transaction_id", how="left")
        .join(side("sender"), on="sender_bank_id", how="left")
        .join(side("receiver"), on="receiver_bank_id", how="left")
    )
    label = (
        F.when(~F.col("is_laundering"), F.lit(LICIT))
        .when(F.col("_typed").isNotNull(), F.lit(TYPED))
        .otherwise(F.lit(UNTYPED))
    )
    in_window = F.lit(True) if window_end is None else F.col("transaction_date") < F.lit(window_end)
    return enriched.select(
        "transaction_id",
        "timestamp",
        "transaction_date",
        "sender_bank_id",
        "receiver_bank_id",
        "sender_key",
        "receiver_key",
        "payment_format",
        "payment_currency",
        "receiving_currency",
        "amount_paid",
        "amount_usd",
        "is_laundering",
        label.alias("label"),
        (F.col("sender_key") == F.col("receiver_key")).alias("is_self"),
        (F.col("sender_bank_id") == F.col("receiver_bank_id")).alias("same_bank"),
        (F.col("payment_currency") != F.col("receiving_currency")).alias("cross_currency"),
        F.coalesce("sender_group", F.lit(NO_COUNTRY_GROUP)).alias("sender_group"),
        F.coalesce("receiver_group", F.lit(NO_COUNTRY_GROUP)).alias("receiver_group"),
        (
            F.coalesce("_sender_crypto", F.lit(False))
            | F.coalesce("_receiver_crypto", F.lit(False))
        ).alias("crypto_involved"),
        in_window.alias("in_window"),
    )


# Volume and prevalence tables ----------------------------------------------------------------


def _label_counts() -> list[Column]:
    """Counts by label and the dollar volume, for any grouping of enriched transactions."""
    return [
        F.count(F.lit(1)).alias("transactions"),
        F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
        F.sum((F.col("label") == TYPED).cast("long")).alias("typed"),
        F.sum((F.col("label") == UNTYPED).cast("long")).alias("untyped"),
        F.sum("amount_usd").alias("amount_usd"),
    ]


def _share(condition: Column) -> Column:
    return F.avg(condition.cast("double"))


def daily(enriched: DataFrame) -> DataFrame:
    return (
        enriched.groupBy("transaction_date", "in_window")
        .agg(*_label_counts())
        .withColumn("day_of_week", F.date_format("transaction_date", "EEE"))
        .orderBy("transaction_date")
    )


def payment_format(enriched: DataFrame) -> DataFrame:
    return (
        enriched.groupBy("payment_format")
        .agg(*_label_counts(), F.sum(F.col("is_self").cast("long")).alias("self_transfers"))
        .orderBy(F.desc("transactions"))
    )


def payment_currency(enriched: DataFrame) -> DataFrame:
    return (
        enriched.groupBy("payment_currency").agg(*_label_counts()).orderBy(F.desc("transactions"))
    )


def currency_pair(enriched: DataFrame) -> DataFrame:
    return (
        enriched.groupBy("cross_currency", "payment_currency", "receiving_currency")
        .agg(*_label_counts())
        .orderBy(F.desc("transactions"))
    )


def amount_band_index(usd: Column) -> Column:
    """Index into ``AMOUNT_BANDS``: the decade of the dollar amount, clipped to the bands."""
    decade = F.floor(F.log10(usd))
    return F.when(usd.isNotNull(), F.least(F.greatest(decade, F.lit(0)), F.lit(7)).cast("int"))


def amount_band(enriched: DataFrame) -> DataFrame:
    labels = F.array(*(F.lit(name) for name in AMOUNT_BANDS))
    return (
        enriched.withColumn("band_index", amount_band_index(F.col("amount_usd")))
        .groupBy("band_index")
        .agg(*_label_counts())
        .withColumn("band", F.when(F.col("band_index").isNotNull(), labels[F.col("band_index")]))
        .orderBy("band_index")
    )


def amount_histogram(enriched: DataFrame) -> DataFrame:
    """Transactions by label and quarter-decade bin of the dollar amount.

    ``log10_usd`` is the bin's lower edge.
    """
    width = 1 / HISTOGRAM_BINS_PER_DECADE
    edge = F.floor(F.log10("amount_usd") / width) * width
    return (
        enriched.where(F.col("amount_usd") > 0)
        .groupBy("label", edge.alias("log10_usd"))
        .agg(F.count(F.lit(1)).alias("transactions"))
        .orderBy("label", "log10_usd")
    )


def round_amounts(enriched: DataFrame) -> DataFrame:
    """How round the amount paid is, in its own currency, by label."""
    paid = F.col("amount_paid")
    kind = (
        F.when(paid % 1000 == 0, F.lit("multiple of 1000"))
        .when(paid % 100 == 0, F.lit("multiple of 100"))
        .when(paid % 1 == 0, F.lit("whole units"))
        .otherwise(F.lit("fractional"))
    )
    return (
        enriched.groupBy("label", kind.alias("roundness"))
        .agg(F.count(F.lit(1)).alias("transactions"))
        .orderBy("label", "roundness")
    )


def bank_side(enriched: DataFrame) -> DataFrame:
    """Transactions by the sender's and by the receiver's bank group (country/Crypto/none)."""
    measures = ("is_laundering", "label", "amount_usd")
    sides = enriched.select(
        F.lit("sender").alias("side"), F.col("sender_group").alias("bank_group"), *measures
    ).unionByName(
        enriched.select(
            F.lit("receiver").alias("side"), F.col("receiver_group").alias("bank_group"), *measures
        )
    )
    return sides.groupBy("side", "bank_group").agg(*_label_counts()).orderBy("side", "bank_group")


def bank_route(enriched: DataFrame) -> DataFrame:
    """Transactions by route: same bank, same country, cross-border, crypto or no-country."""
    route = (
        F.when(F.col("same_bank"), F.lit("same bank"))
        .when(F.col("crypto_involved"), F.lit("involves a crypto bank"))
        .when(
            (F.col("sender_group") == NO_COUNTRY_GROUP)
            | (F.col("receiver_group") == NO_COUNTRY_GROUP),
            F.lit("involves a no-country bank"),
        )
        .when(F.col("sender_group") == F.col("receiver_group"), F.lit("same country"))
        .otherwise(F.lit("cross-border"))
    )
    return (
        enriched.groupBy(route.alias("route")).agg(*_label_counts()).orderBy(F.desc("transactions"))
    )


def self_transfers(enriched: DataFrame) -> DataFrame:
    return (
        enriched.groupBy("payment_format", "is_self")
        .agg(*_label_counts())
        .orderBy("payment_format", "is_self")
    )


# Labels and typologies -----------------------------------------------------------------------


def label_kinds(enriched: DataFrame) -> DataFrame:
    """Licit, typed and untyped transactions side by side."""
    return (
        enriched.groupBy("label")
        .agg(
            F.count(F.lit(1)).alias("transactions"),
            F.count_distinct("sender_key").alias("senders"),
            F.count_distinct("receiver_key").alias("receivers"),
            F.avg("amount_usd").alias("mean_usd"),
            F.percentile_approx("amount_usd", [0.1, 0.5, 0.9]).alias("usd_p10_p50_p90"),
            _share(F.col("is_self")).alias("self_share"),
            _share(~F.col("same_bank")).alias("cross_bank_share"),
            _share(F.col("cross_currency")).alias("cross_currency_share"),
            _share(F.col("crypto_involved")).alias("crypto_share"),
            _share(F.col("in_window")).alias("in_window_share"),
        )
        .orderBy("label")
    )


def label_payment_format(enriched: DataFrame, pattern_transactions: DataFrame) -> DataFrame:
    """Transactions by group and payment format; a group is licit, untyped or a typology."""
    typology = pattern_transactions.groupBy("transaction_id").agg(F.min("typology").alias("typ"))
    return (
        enriched.join(F.broadcast(typology), on="transaction_id", how="left")
        .withColumn("group", F.coalesce("typ", "label"))
        .groupBy("group", "payment_format")
        .agg(F.count(F.lit(1)).alias("transactions"))
        .orderBy("group", "payment_format")
    )


def _distinct_of(*columns: str) -> Column:
    """Number of distinct values taken by any of ``columns`` within a group."""
    return F.size(F.array_distinct(F.flatten(F.collect_list(F.array(*columns)))))


def attempts(
    enriched: DataFrame, pattern_transactions: DataFrame, window_end: date | None
) -> DataFrame:
    """One row per laundering attempt: size, accounts, banks, currencies, time span, amounts."""
    rows = enriched.join(
        pattern_transactions.select("transaction_id", "attempt_id", "typology"), "transaction_id"
    )
    after = F.lit(False) if window_end is None else F.col("end") >= F.lit(window_end)
    starts_after = F.lit(False) if window_end is None else F.col("start") >= F.lit(window_end)
    return (
        rows.groupBy("attempt_id", "typology")
        .agg(
            F.count(F.lit(1)).alias("transactions"),
            _distinct_of("sender_key", "receiver_key").alias("accounts"),
            _distinct_of("sender_bank_id", "receiver_bank_id").alias("banks"),
            _distinct_of("payment_currency", "receiving_currency").alias("currencies"),
            F.count_distinct("payment_format").alias("payment_formats"),
            F.min("timestamp").alias("start"),
            F.max("timestamp").alias("end"),
            F.sum("amount_usd").alias("amount_usd"),
            F.max("amount_usd").alias("max_usd"),
            _share(~F.col("same_bank")).alias("cross_bank_share"),
            _share(F.col("cross_currency")).alias("cross_currency_share"),
            F.sum(F.col("is_self").cast("long")).alias("self_transfers"),
        )
        .withColumn(
            "duration_hours",
            (F.unix_timestamp("end") - F.unix_timestamp("start")) / F.lit(3600.0),
        )
        .withColumn("ends_after_window", after)
        .withColumn("starts_after_window", starts_after)
        .orderBy("attempt_id")
    )


def typologies(
    enriched: DataFrame, pattern_transactions: DataFrame, attempt_table: DataFrame
) -> DataFrame:
    """One row per typology: attempt sizes and spans, and transaction-level shares and amounts."""
    quartiles = [0.25, 0.5, 0.75]
    per_attempt = attempt_table.groupBy("typology").agg(
        F.count(F.lit(1)).alias("attempts"),
        F.sum("transactions").alias("transactions"),
        F.avg("transactions").alias("transactions_per_attempt_mean"),
        F.percentile_approx("transactions", quartiles).alias("transactions_per_attempt_q"),
        F.min("transactions").alias("transactions_per_attempt_min"),
        F.max("transactions").alias("transactions_per_attempt_max"),
        F.percentile_approx("accounts", quartiles).alias("accounts_q"),
        F.max("accounts").alias("accounts_max"),
        F.percentile_approx("duration_hours", quartiles).alias("duration_hours_q"),
        F.max("duration_hours").alias("duration_hours_max"),
        F.avg("banks").alias("banks_mean"),
        F.max("banks").alias("banks_max"),
        F.avg("currencies").alias("currencies_mean"),
        _share(F.col("currencies") > 1).alias("multi_currency_attempt_share"),
        F.avg("payment_formats").alias("payment_formats_mean"),
        F.percentile_approx("amount_usd", [0.5]).alias("attempt_usd_median"),
        F.sum(F.col("ends_after_window").cast("long")).alias("attempts_ending_after_window"),
    )
    rows = enriched.join(
        pattern_transactions.select("transaction_id", "typology"), on="transaction_id"
    )
    per_transaction = rows.groupBy("typology").agg(
        F.percentile_approx("amount_usd", [0.1, 0.5, 0.9]).alias("usd_p10_p50_p90"),
        _share(~F.col("same_bank")).alias("cross_bank_hop_share"),
        _share(F.col("cross_currency")).alias("cross_currency_share"),
        _share(F.col("crypto_involved")).alias("crypto_share"),
        _share(F.col("is_self")).alias("self_share"),
    )
    return per_attempt.join(per_transaction, on="typology").orderBy("typology")


def typology_payment_format(enriched: DataFrame, pattern_transactions: DataFrame) -> DataFrame:
    rows = enriched.join(
        pattern_transactions.select("transaction_id", "typology"), on="transaction_id"
    )
    return (
        rows.groupBy("typology", "payment_format")
        .agg(F.count(F.lit(1)).alias("transactions"))
        .orderBy("typology", "payment_format")
    )


# Graph ---------------------------------------------------------------------------------------


def degree_distribution(activity: DataFrame) -> DataFrame:
    stacked = activity.select(
        F.lit("out").alias("direction"),
        F.col("out_degree").alias("degree"),
        "is_laundering_account",
    ).unionByName(
        activity.select(
            F.lit("in").alias("direction"),
            F.col("in_degree").alias("degree"),
            "is_laundering_account",
        )
    )
    return (
        stacked.groupBy("direction", "degree")
        .agg(
            F.count(F.lit(1)).alias("accounts"),
            F.sum(F.col("is_laundering_account").cast("long")).alias("laundering_accounts"),
        )
        .orderBy("direction", "degree")
    )


def degree_by_label(activity: DataFrame) -> DataFrame:
    """Degree and activity of accounts with and without laundering."""
    metrics = activity.select(
        "is_laundering_account",
        F.expr(
            "stack(3, 'in_degree', in_degree, 'out_degree', out_degree,"
            " 'transactions', sent + received + self_transfers) as (metric, value)"
        ),
    )
    return (
        metrics.groupBy("is_laundering_account", "metric")
        .agg(
            F.count(F.lit(1)).alias("accounts"),
            F.avg("value").alias("mean"),
            F.percentile_approx("value", [0.5, 0.9, 0.99]).alias("p50_p90_p99"),
            F.max("value").alias("max"),
        )
        .orderBy("metric", "is_laundering_account")
    )


def component_sizes(components: DataFrame, activity: DataFrame) -> DataFrame:
    sized = (
        components.join(activity.select("account_key", "is_laundering_account"), "account_key")
        .groupBy("component")
        .agg(
            F.count(F.lit(1)).alias("size"),
            F.sum(F.col("is_laundering_account").cast("long")).alias("laundering_accounts"),
        )
    )
    return (
        sized.groupBy("size")
        .agg(
            F.count(F.lit(1)).alias("components"),
            F.sum("size").alias("accounts"),
            F.sum("laundering_accounts").alias("laundering_accounts"),
        )
        .orderBy(F.desc("size"))
    )


def entity_activity(accounts: DataFrame, entities: DataFrame, activity: DataFrame) -> DataFrame:
    """One row per entity: its type, accounts, and the activity of those accounts."""
    keyed = accounts.select(
        account_key(F.col("bank_id"), F.col("account")).alias("account_key"), "entity_id"
    )
    joined = keyed.join(activity, on="account_key", how="left")
    return (
        joined.groupBy("entity_id")
        .agg(
            F.count(F.lit(1)).alias("accounts"),
            F.sum(F.col("sent").isNotNull().cast("long")).alias("active_accounts"),
            F.sum(F.coalesce("sent", F.lit(0))).alias("sent"),
            F.sum(F.coalesce("received", F.lit(0))).alias("received"),
            F.sum(F.coalesce("self_transfers", F.lit(0))).alias("self_transfers"),
            F.sum(F.coalesce("in_degree", F.lit(0))).alias("in_degree"),
            F.sum(F.coalesce("out_degree", F.lit(0))).alias("out_degree"),
            F.sum(F.coalesce(F.col("is_laundering_account"), F.lit(False)).cast("long")).alias(
                "laundering_accounts"
            ),
        )
        .join(entities.select("entity_id", "entity_type"), on="entity_id", how="left")
    )


def entity_types(entity_stats: DataFrame) -> DataFrame:
    return (
        entity_stats.groupBy("entity_type")
        .agg(
            F.count(F.lit(1)).alias("entities"),
            F.sum("accounts").alias("accounts"),
            F.max("accounts").alias("max_accounts_per_entity"),
            F.sum("active_accounts").alias("active_accounts"),
            F.sum("sent").alias("sent"),
            F.sum("received").alias("received"),
            F.sum("self_transfers").alias("self_transfers"),
            F.sum("laundering_accounts").alias("laundering_accounts"),
            F.sum((F.col("accounts") >= HUB_MIN_ACCOUNTS).cast("long")).alias("hub_entities"),
        )
        .orderBy(F.desc("accounts"))
    )


def entity_size(entity_stats: DataFrame) -> DataFrame:
    """Entities by type and number of accounts held (``ENTITY_SIZE_BANDS``)."""
    accounts = F.col("accounts")
    band = F.lit(ENTITY_SIZE_BANDS[-1][1])
    for upper, name in reversed(ENTITY_SIZE_BANDS[:-1]):
        band = F.when(accounts <= upper, F.lit(name)).otherwise(band)
    order = F.array_position(F.array(*(F.lit(n) for _, n in ENTITY_SIZE_BANDS)), band)
    return (
        entity_stats.groupBy("entity_type", band.alias("accounts_band"))
        .agg(
            F.min(order).alias("band_order"),
            F.count(F.lit(1)).alias("entities"),
            F.sum("accounts").alias("accounts"),
            F.sum("sent").alias("sent"),
            F.sum("received").alias("received"),
            F.sum("laundering_accounts").alias("laundering_accounts"),
        )
        .orderBy("entity_type", "band_order")
    )


def high_degree_senders(enriched: DataFrame, activity: DataFrame) -> DataFrame:
    """Transactions by whether the sender has at least ``HIGH_DEGREE`` distinct counterparties
    (in either direction), by label and payment format."""
    high = activity.where(
        (F.col("out_degree") >= HIGH_DEGREE) | (F.col("in_degree") >= HIGH_DEGREE)
    ).select(F.col("account_key").alias("sender_key"), F.lit(True).alias("high_degree_sender"))
    return (
        enriched.join(F.broadcast(high), on="sender_key", how="left")
        .fillna(False, subset=["high_degree_sender"])
        .groupBy("high_degree_sender", "payment_format")
        .agg(*_label_counts(), F.count_distinct("sender_key").alias("senders"))
        .orderBy("high_degree_sender", "payment_format")
    )


def hub_involvement(enriched: DataFrame, hub_accounts: DataFrame) -> DataFrame:
    """Transactions by whether the sender and the receiver belong to a hub entity."""
    hubs = F.broadcast(hub_accounts.select("account_key").distinct())
    flagged = (
        enriched.join(
            hubs.withColumnRenamed("account_key", "sender_key").withColumn(
                "sender_hub", F.lit(True)
            ),
            on="sender_key",
            how="left",
        )
        .join(
            hubs.withColumnRenamed("account_key", "receiver_key").withColumn(
                "receiver_hub", F.lit(True)
            ),
            on="receiver_key",
            how="left",
        )
        .fillna(False, subset=["sender_hub", "receiver_hub"])
    )
    return (
        flagged.groupBy("sender_hub", "receiver_hub")
        .agg(*_label_counts())
        .orderBy("sender_hub", "receiver_hub")
    )


# Running the profile -------------------------------------------------------------------------


def _rows(df: DataFrame) -> list[dict[str, Any]]:
    return [row.asDict(recursive=True) for row in df.collect()]


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def write_summary(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")


def _ratio(part: float | int | None, whole: float | int | None) -> float | None:
    return part / whole if part is not None and whole else None


def run_profile(spark: SparkSession, paths: DatasetPaths) -> dict[str, Any]:
    """Compute every profile table, write them and ``summary.json``; return the summary."""

    def silver(table: str) -> DataFrame:
        return spark.read.parquet(str(paths.silver(table)))

    timings: dict[str, float] = {}

    def timed(step: str, run: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        result = run()
        timings[step] = round(time.perf_counter() - started, 1)
        log.info("%s: %s in %.1f s", paths.dataset, step, timings[step])
        return result

    def write(name: str, df: DataFrame) -> DataFrame:
        target = paths.profile_table(name)
        timed(name, lambda: df.coalesce(1).write.mode("overwrite").parquet(str(target)))
        return spark.read.parquet(str(target))

    transactions = silver("transactions")
    pattern_transactions = silver("pattern_transactions").persist()
    documented = DOCUMENTED.get(paths.dataset)
    bounds = transactions.agg(F.min("timestamp").alias("first"), F.max("timestamp").alias("last"))
    bounds = bounds.first()
    window_end = documented.window_end(bounds["first"].date()) if documented else None

    rates = write("fx_rates", fx.usd_rates(transactions))
    enriched = enrich(transactions, silver("banks"), pattern_transactions, rates, window_end)
    enriched = enriched.persist(StorageLevel.MEMORY_AND_DISK)
    total = timed("enrich", enriched.count)

    tables: dict[str, DataFrame] = {"fx_rates": rates}
    for name, build in (
        ("daily", daily),
        ("payment_format", payment_format),
        ("payment_currency", payment_currency),
        ("currency_pair", currency_pair),
        ("amount_band", amount_band),
        ("amount_histogram", amount_histogram),
        ("round_amounts", round_amounts),
        ("bank_side", bank_side),
        ("bank_route", bank_route),
        ("self_transfers", self_transfers),
        ("label_kinds", label_kinds),
    ):
        tables[name] = write(name, build(enriched))
    tables["label_payment_format"] = write(
        "label_payment_format", label_payment_format(enriched, pattern_transactions)
    )
    tables["attempts"] = write("attempts", attempts(enriched, pattern_transactions, window_end))
    tables["typologies"] = write(
        "typologies", typologies(enriched, pattern_transactions, tables["attempts"])
    )
    tables["typology_payment_format"] = write(
        "typology_payment_format", typology_payment_format(enriched, pattern_transactions)
    )

    # Untyped laundering that touches an account of a listed attempt.
    typed_rows = enriched.where(F.col("label") == TYPED)
    attempt_accounts = (
        typed_rows.select(F.col("sender_key").alias("k"))
        .union(typed_rows.select(F.col("receiver_key").alias("k")))
        .distinct()
    )
    untyped = enriched.where(F.col("label") == UNTYPED).select("sender_key", "receiver_key")
    touching = timed(
        "untyped_overlap",
        lambda: untyped.join(
            F.broadcast(attempt_accounts),
            (F.col("sender_key") == F.col("k")) | (F.col("receiver_key") == F.col("k")),
            how="left_semi",
        ).count(),
    )

    activity = graph.account_activity(enriched).persist(StorageLevel.MEMORY_AND_DISK)
    tables["degree_distribution"] = write("degree_distribution", degree_distribution(activity))
    tables["degree_by_label"] = write("degree_by_label", degree_by_label(activity))
    tables["high_degree_senders"] = write(
        "high_degree_senders", high_degree_senders(enriched, activity)
    )
    edges = graph.undirected_edges(enriched).persist(StorageLevel.MEMORY_AND_DISK)
    edge_count = timed("edges", edges.count)
    components = timed(
        "components",
        lambda: graph.weakly_connected_components(activity, edges).localCheckpoint(),
    )
    tables["component_sizes"] = write("component_sizes", component_sizes(components, activity))

    accounts = silver("accounts")
    entity_stats = entity_activity(accounts, silver("entities"), activity).persist()
    tables["entity_types"] = write("entity_types", entity_types(entity_stats))
    tables["entity_size"] = write("entity_size", entity_size(entity_stats))
    tables["hub_entities"] = write(
        "hub_entities", entity_stats.orderBy(F.desc("accounts")).limit(HUB_TABLE_ROWS)
    )
    hub_ids = entity_stats.where(F.col("accounts") >= HUB_MIN_ACCOUNTS).select("entity_id")
    hub_accounts = accounts.join(F.broadcast(hub_ids), "entity_id").select(
        account_key(F.col("bank_id"), F.col("account")).alias("account_key")
    )
    tables["hub_involvement"] = write("hub_involvement", hub_involvement(enriched, hub_accounts))

    summary = build_summary(
        paths.dataset,
        tables,
        total=total,
        first=bounds["first"],
        last=bounds["last"],
        documented_days=documented.days if documented else None,
        window_end=window_end,
        untyped_touching_attempt_accounts=touching,
        edges=edge_count,
        accounts_in_file=accounts.count(),
        high_degree_accounts=activity.where(
            (F.col("out_degree") >= HIGH_DEGREE) | (F.col("in_degree") >= HIGH_DEGREE)
        ).count(),
    )
    summary["timings_s"] = timings
    write_summary(summary, paths.profile_summary)
    for df in (enriched, activity, edges, entity_stats, pattern_transactions):
        df.unpersist()
    return summary


def build_summary(
    dataset: str,
    tables: dict[str, DataFrame],
    *,
    total: int,
    first: datetime,
    last: datetime,
    documented_days: int | None,
    window_end: date | None,
    untyped_touching_attempt_accounts: int,
    edges: int,
    accounts_in_file: int,
    high_degree_accounts: int,
) -> dict[str, Any]:
    """The key numbers of a profile, from its (small) tables."""
    labels = {row["label"]: row for row in _rows(tables["label_kinds"])}
    laundering = sum(labels[k]["transactions"] for k in (TYPED, UNTYPED) if k in labels)
    untyped = labels.get(UNTYPED, {}).get("transactions", 0)
    days = _rows(tables["daily"])
    tail = [d for d in days if not d["in_window"]]
    tail_rows = sum(d["transactions"] for d in tail)
    tail_laundering = sum(d["laundering"] for d in tail)
    formats = _rows(tables["payment_format"])
    self_rows = _rows(tables["self_transfers"])
    self_total = sum(r["transactions"] for r in self_rows if r["is_self"])
    pairs = _rows(tables["currency_pair"])
    cross = [r for r in pairs if r["cross_currency"]]
    rates = _rows(tables["fx_rates"])
    attempts_rows = _rows(tables["attempts"])
    sizes = _rows(tables["component_sizes"])
    degree = _rows(tables["degree_by_label"])
    hubs = _rows(tables["hub_involvement"])
    bands = _rows(tables["amount_band"])

    rate_spread: dict[str, float] = {}
    for currency in {r["currency"] for r in rates if r["source"] == "daily"}:
        values = [
            r["usd_per_unit"] for r in rates if r["currency"] == currency and r["source"] == "daily"
        ]
        rate_spread[currency] = (max(values) - min(values)) / (sum(values) / len(values))

    nodes = sum(r["accounts"] for r in sizes)
    largest = sizes[0] if sizes else {"size": 0, "laundering_accounts": 0}
    laundering_accounts = sum(r["laundering_accounts"] for r in sizes)
    hub_touch = [r for r in hubs if r["sender_hub"] or r["receiver_hub"]]
    high = [r for r in _rows(tables["high_degree_senders"]) if r["high_degree_sender"]]
    hub_bands = {
        name for upper, name in ENTITY_SIZE_BANDS if upper is None or upper >= HUB_MIN_ACCOUNTS
    }
    hub_sizes = [r for r in _rows(tables["entity_size"]) if r["accounts_band"] in hub_bands]

    return {
        "dataset": dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "transactions": total,
        "laundering": laundering,
        "laundering_one_in": total / laundering if laundering else None,
        "typed_laundering": laundering - untyped,
        "untyped_laundering": untyped,
        "untyped_share": _ratio(untyped, laundering),
        "untyped_touching_attempt_accounts": untyped_touching_attempt_accounts,
        "period": {
            "first": first,
            "last": last,
            "days_with_data": len(days),
            "documented_days": documented_days,
            "window_end_exclusive": window_end,
            "tail_transactions": tail_rows,
            "tail_laundering": tail_laundering,
            "tail_laundering_share": _ratio(tail_laundering, tail_rows),
            "tail_typed_laundering": sum(d["typed"] for d in tail),
        },
        "payment_formats": {
            r["payment_format"]: {
                "transactions": r["transactions"],
                "laundering": r["laundering"],
                "laundering_share_of_all": _ratio(r["laundering"], laundering),
            }
            for r in formats
        },
        "self_transfers": {
            "transactions": self_total,
            "share": _ratio(self_total, total),
            "laundering": sum(r["laundering"] for r in self_rows if r["is_self"]),
        },
        "cross_currency": {
            "transactions": sum(r["transactions"] for r in cross),
            "laundering": sum(r["laundering"] for r in cross),
            "pairs": len(cross),
        },
        "fx": {
            "method": "amount-weighted daily ratio of USD to foreign amounts over cross-currency"
            " transfers with USD on one side; period rate, then one-step triangulation, as"
            " fallbacks",
            "currencies": len({r["currency"] for r in rates}),
            "rows_by_source": _count_by(rates, "source"),
            "max_relative_daily_spread": max(rate_spread.values()) if rate_spread else None,
            "unpriced_transactions": sum(
                r["transactions"] for r in bands if r["band_index"] is None
            ),
        },
        "attempts": {
            "attempts": len(attempts_rows),
            "by_typology": _count_by(attempts_rows, "typology"),
            "ending_after_window": sum(1 for a in attempts_rows if a["ends_after_window"]),
            "starting_after_window": sum(1 for a in attempts_rows if a["starts_after_window"]),
        },
        "graph": {
            "accounts_in_file": accounts_in_file,
            "active_accounts": nodes,
            "edges_undirected": edges,
            "components": sum(r["components"] for r in sizes),
            "largest_component": largest["size"],
            "largest_component_share": _ratio(largest["size"], nodes),
            "singleton_components": next((r["components"] for r in sizes if r["size"] == 1), 0),
            "laundering_accounts": laundering_accounts,
            "laundering_accounts_in_largest": largest["laundering_accounts"],
            "degree_by_label": degree,
            "hub_min_accounts": HUB_MIN_ACCOUNTS,
            "hub_entities": sum(r["entities"] for r in hub_sizes),
            "hub_accounts": sum(r["accounts"] for r in hub_sizes),
            "hub_entities_by_type": _sum_by(hub_sizes, "entity_type", "entities"),
            "transactions_touching_hubs": sum(r["transactions"] for r in hub_touch),
            "laundering_touching_hubs": sum(r["laundering"] for r in hub_touch),
            "high_degree": HIGH_DEGREE,
            "high_degree_accounts": high_degree_accounts,
            "transactions_sent_by_high_degree": sum(r["transactions"] for r in high),
            "laundering_sent_by_high_degree": sum(r["laundering"] for r in high),
            "untyped_sent_by_high_degree": sum(r["untyped"] for r in high),
            "typed_sent_by_high_degree": sum(r["typed"] for r in high),
        },
    }


def _sum_by(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, int]:
    sums: dict[str, int] = {}
    for row in rows:
        sums[row[key]] = sums.get(row[key], 0) + row[value]
    return dict(sorted(sums.items()))


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row[key]] = counts.get(row[key], 0) + 1
    return dict(sorted(counts.items()))
