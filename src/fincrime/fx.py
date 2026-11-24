"""US-dollar equivalents of transaction amounts, from exchange rates implied by the data.

AMLworld publishes no exchange rates, but every cross-currency transfer states both what was
paid and what was received. Where one side is in US dollars the pair gives a rate, so a rate
per currency and day is the ratio of the dollar amounts to the foreign amounts over that day's
pairs::

    usd_per_unit(c, d) = sum(USD side) / sum(c side)    over day d's transfers between USD and c

Summing before dividing weights each pair by its size: amounts are rounded to cents (Bitcoin
to 1e-6), so the ratio of a small pair is noisy while large pairs pin the rate down.

A currency without a dollar pair on some day takes its rate over the whole period. A currency
that never trades against the dollar is priced through the currencies it does trade against
(one step: ``c -> k -> USD``). What remains unpriced has no rate and its rows get a null
``amount_usd``; the profile reports how many.

Limits: the rates are those of the simulator, not market rates, and they say nothing about the
time of day. In HI-Small and HI-Medium the implied daily rates of every currency agree to
within 2e-4 of each other (they look like fixed rates with rounding noise), so the choice of
day or period barely matters there; the per-day rate is kept so that a simulation with moving
rates would still be priced correctly.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

USD = "US Dollar"

RATE_COLUMNS = ("currency", "transaction_date", "usd_per_unit", "pairs", "source")


def _dollar_pairs(transactions: DataFrame) -> DataFrame:
    """Cross-currency transfers with US dollars on one side: (currency, date, usd, units)."""
    paid_usd = F.col("payment_currency") == USD
    return transactions.where(
        (F.col("payment_currency") != F.col("receiving_currency"))
        & (paid_usd | (F.col("receiving_currency") == USD))
    ).select(
        F.when(paid_usd, F.col("receiving_currency"))
        .otherwise(F.col("payment_currency"))
        .alias("currency"),
        "transaction_date",
        F.when(paid_usd, F.col("amount_paid"))
        .otherwise(F.col("amount_received"))
        .cast("double")
        .alias("usd"),
        F.when(paid_usd, F.col("amount_received"))
        .otherwise(F.col("amount_paid"))
        .cast("double")
        .alias("units"),
    )


def _triangulated_rates(transactions: DataFrame, direct: DataFrame) -> DataFrame:
    """Period rates of currencies with no dollar pair, through currencies that have one."""
    sides = transactions.where(F.col("payment_currency") != F.col("receiving_currency")).select(
        F.col("payment_currency").alias("currency"),
        F.col("amount_paid").cast("double").alias("units"),
        F.col("receiving_currency").alias("via"),
        F.col("amount_received").cast("double").alias("via_units"),
    )
    sides = sides.unionByName(
        sides.select(
            F.col("via").alias("currency"),
            F.col("via_units").alias("units"),
            F.col("currency").alias("via"),
            F.col("units").alias("via_units"),
        )
    )
    known = direct.select(F.col("currency").alias("via"), F.col("usd_per_unit").alias("via_rate"))
    unknown = sides.join(direct.select("currency"), on="currency", how="left_anti")
    return (
        unknown.join(known, on="via")
        .groupBy("currency")
        .agg(
            (F.sum(F.col("via_units") * F.col("via_rate")) / F.sum("units")).alias("usd_per_unit"),
            F.count(F.lit(1)).alias("pairs"),
        )
    )


def usd_rates(transactions: DataFrame) -> DataFrame:
    """US dollars per unit of every currency on every day of ``transactions``.

    One row per (currency, transaction_date) for every currency paid or received and every
    date present, with ``pairs`` (the transfers behind the rate) and ``source``: ``usd``
    (the dollar itself), ``daily`` (that day's pairs), ``period`` (the currency's pairs over all
    days), ``triangulated`` (through another currency) or ``none`` (no rate; ``usd_per_unit``
    null).
    """
    pairs = _dollar_pairs(transactions)
    daily = pairs.groupBy("currency", "transaction_date").agg(
        (F.sum("usd") / F.sum("units")).alias("daily_rate"), F.count(F.lit(1)).alias("day_pairs")
    )
    period = pairs.groupBy("currency").agg(
        (F.sum("usd") / F.sum("units")).alias("usd_per_unit"), F.count(F.lit(1)).alias("pairs")
    )
    triangulated = _triangulated_rates(transactions, period).withColumnRenamed(
        "usd_per_unit", "via_rate"
    )

    currencies = (
        transactions.select(F.col("payment_currency").alias("currency"))
        .union(transactions.select(F.col("receiving_currency").alias("currency")))
        .distinct()
    )
    grid = currencies.crossJoin(transactions.select("transaction_date").distinct())
    joined = (
        grid.join(daily, on=["currency", "transaction_date"], how="left")
        .join(period, on="currency", how="left")
        .join(triangulated.withColumnRenamed("pairs", "via_pairs"), on="currency", how="left")
    )
    is_usd = F.col("currency") == USD
    source = (
        F.when(is_usd, F.lit("usd"))
        .when(F.col("daily_rate").isNotNull(), F.lit("daily"))
        .when(F.col("usd_per_unit").isNotNull(), F.lit("period"))
        .when(F.col("via_rate").isNotNull(), F.lit("triangulated"))
        .otherwise(F.lit("none"))
    )
    rate = (
        F.when(is_usd, F.lit(1.0))
        .otherwise(F.coalesce("daily_rate", "usd_per_unit", "via_rate"))
        .alias("usd_per_unit")
    )
    used_pairs = (
        F.when(is_usd, F.lit(0))
        .otherwise(F.coalesce("day_pairs", "pairs", "via_pairs", F.lit(0)))
        .cast("long")
        .alias("pairs")
    )
    return joined.select(
        "currency", "transaction_date", rate, used_pairs, source.alias("source")
    ).orderBy("currency", "transaction_date")


def with_amount_usd(transactions: DataFrame, rates: DataFrame) -> DataFrame:
    """Add ``amount_usd`` (double): the amount paid, at its currency's rate on its date.

    For a cross-currency transfer the paid and received sides convert to the same dollars up to
    rounding, so the paid side stands for both.
    """
    paid_rate = F.broadcast(
        rates.select(
            F.col("currency").alias("payment_currency"),
            "transaction_date",
            F.col("usd_per_unit").alias("_paid_rate"),
        )
    )
    return (
        transactions.join(paid_rate, on=["payment_currency", "transaction_date"], how="left")
        .withColumn("amount_usd", F.col("amount_paid").cast("double") * F.col("_paid_rate"))
        .drop("_paid_rate")
    )
