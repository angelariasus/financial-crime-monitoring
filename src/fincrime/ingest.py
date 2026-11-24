"""Ingest one dataset: raw files to bronze Parquet (text) to silver Parquet (typed).

Every table is written with ``overwrite``, so re-running replaces the previous output.
"""

import logging
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from fincrime import transforms
from fincrime.datasets import DatasetPaths
from fincrime.patterns import read_patterns
from fincrime.schemas import (
    ACCOUNTS_BRONZE,
    ACCOUNTS_HEADER,
    TRANSACTIONS_BRONZE,
    TRANSACTIONS_HEADER,
    TRANSACTIONS_RAW_COLUMNS,
    check_header,
)

log = logging.getLogger(__name__)

PATTERNS_BRONZE = StructType(
    [
        StructField("attempt_id", IntegerType(), nullable=False),
        StructField("typology", StringType(), nullable=False),
        StructField("detail", StringType(), nullable=True),
        StructField("position", IntegerType(), nullable=False),
        *(StructField(name, StringType(), nullable=True) for name in TRANSACTIONS_RAW_COLUMNS),
    ]
)


class MissingRawFilesError(FileNotFoundError):
    """The raw files of a dataset have not been downloaded."""


def _first_line(path: Path) -> str:
    with path.open(encoding="utf-8") as handle:
        return handle.readline()


def _quiet_header_checker(spark: SparkSession) -> None:
    """Silence Spark's warning that the header names differ from the schema's.

    They differ by design (the schema renames the columns by position) and the header has just
    been checked against the published one; other warnings keep their level.
    """
    jvm = spark.sparkContext._jvm
    if jvm is None:
        return
    log4j = jvm.org.apache.logging.log4j
    log4j.core.config.Configurator.setLevel(
        "org.apache.spark.sql.catalyst.csv.CSVHeaderChecker", log4j.Level.ERROR
    )


def read_raw_csv(spark: SparkSession, path: Path, schema: StructType, header: tuple) -> DataFrame:
    """Read a raw CSV with the given positional schema after checking its header.

    The header is compared with the expected one before Spark sees the file, because Spark
    applies a user schema by position and would otherwise accept any header. ``FAILFAST`` turns a
    row with the wrong number of fields into an error instead of a row padded with nulls.
    """
    check_header(_first_line(path), header, path.name)
    _quiet_header_checker(spark)
    return spark.read.csv(
        str(path), schema=schema, header=True, enforceSchema=True, mode="FAILFAST"
    )


def read_raw_patterns(spark: SparkSession, path: Path) -> DataFrame:
    rows = [row.as_tuple() for row in read_patterns(path)]
    return spark.createDataFrame(rows, schema=PATTERNS_BRONZE)


def _write(df: DataFrame, path: Path, *, partition_by: str | None = None) -> None:
    writer = df.write.mode("overwrite")
    if partition_by:
        writer = writer.partitionBy(partition_by)
    writer.parquet(str(path))


def write_bronze(spark: SparkSession, paths: DatasetPaths) -> None:
    missing = [path.name for path in paths.raw_files if not path.exists()]
    if missing:
        raise MissingRawFilesError(
            f"missing {', '.join(missing)} in {paths.raw_dir}; "
            f"run: fincrime download --dataset {paths.dataset}"
        )
    _write(
        read_raw_csv(spark, paths.transactions_csv, TRANSACTIONS_BRONZE, TRANSACTIONS_HEADER),
        paths.bronze("transactions"),
    )
    _write(
        read_raw_csv(spark, paths.accounts_csv, ACCOUNTS_BRONZE, ACCOUNTS_HEADER),
        paths.bronze("accounts"),
    )
    _write(read_raw_patterns(spark, paths.patterns_txt), paths.bronze("laundering_patterns"))


def write_silver(spark: SparkSession, paths: DatasetPaths) -> None:
    bronze_transactions = spark.read.parquet(str(paths.bronze("transactions")))
    bronze_accounts = spark.read.parquet(str(paths.bronze("accounts")))
    bronze_patterns = spark.read.parquet(str(paths.bronze("laundering_patterns")))

    transactions = transforms.build_transactions(bronze_transactions)
    # One file per day, rows in time order: the later stages read whole days in sequence.
    _write(
        transactions.repartition("transaction_date").sortWithinPartitions(
            "timestamp", "transaction_id"
        ),
        paths.silver("transactions"),
        partition_by="transaction_date",
    )
    _write(transforms.build_accounts(bronze_accounts).coalesce(4), paths.silver("accounts"))
    _write(transforms.build_banks(bronze_accounts).coalesce(1), paths.silver("banks"))
    _write(transforms.build_entities(bronze_accounts).coalesce(1), paths.silver("entities"))

    patterns = transforms.build_laundering_patterns(bronze_patterns).orderBy(
        "attempt_id", "position"
    )
    _write(patterns.coalesce(1), paths.silver("laundering_patterns"))
    resolved = transforms.resolve_pattern_transactions(
        spark.read.parquet(str(paths.silver("laundering_patterns"))),
        spark.read.parquet(str(paths.silver("transactions"))),
    )
    _write(resolved.coalesce(1), paths.silver("pattern_transactions"))


def ingest(spark: SparkSession, paths: DatasetPaths) -> dict[str, float]:
    """Run bronze then silver for one dataset; return the seconds each step took."""
    timings: dict[str, float] = {}
    for step, run in (("bronze", write_bronze), ("silver", write_silver)):
        started = time.perf_counter()
        log.info("%s: writing %s", paths.dataset, step)
        run(spark, paths)
        timings[step] = round(time.perf_counter() - started, 1)
        log.info("%s: %s written in %.1f s", paths.dataset, step, timings[step])
    return timings
