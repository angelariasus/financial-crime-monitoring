"""Data quality checks on the silver tables of one dataset.

Two kinds of check:

* **hard** checks guard the contract later stages rely on (complete loads, typed values, unique
  keys, resolvable references). Any failure makes ``fincrime check`` exit non-zero.
* **informational** checks measure properties of the data that are worth knowing but are not
  errors (prevalence, rows outside the documented period, exact duplicates). They report
  ``ok`` or ``warn`` and never fail the run.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from fincrime.datasets import DOCUMENTED, DatasetPaths

log = logging.getLogger(__name__)

Severity = Literal["hard", "info"]
PREVALENCE_TOLERANCE = 0.10  # relative gap to the published prevalence before warning

TRANSACTION_COLUMNS = (
    "transaction_id",
    "timestamp",
    "sender_bank_id",
    "sender_account",
    "receiver_bank_id",
    "receiver_account",
    "amount_paid",
    "payment_currency",
    "amount_received",
    "receiving_currency",
    "payment_format",
    "is_laundering",
    "transaction_date",
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    severity: Severity
    passed: bool
    value: Any
    message: str

    @property
    def status(self) -> str:
        if self.severity == "hard":
            return "pass" if self.passed else "fail"
        return "ok" if self.passed else "warn"


@dataclass
class QualityReport:
    dataset: str
    checks: list[CheckResult]
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks if check.severity == "hard")

    @property
    def hard_failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.severity == "hard" and not c.passed]

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "generated_at": self.generated_at,
            "passed": self.passed,
            "checks": [asdict(c) | {"status": c.status} for c in self.checks],
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")


def count_raw_records(path: Path) -> int:
    """Data lines of a CSV file: every line but the header, counted without parsing."""
    lines, last = 0, b"\n"
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        lines += 1
    return max(lines - 1, 0)


# Hard checks ---------------------------------------------------------------------------------


def row_counts(table: str, **counts: int) -> CheckResult:
    """Every layer holds the same number of records (e.g. raw=..., bronze=..., silver=...)."""
    passed = len(set(counts.values())) == 1
    detail = ", ".join(f"{layer} {n:,}" for layer, n in counts.items())
    return CheckResult(f"row_count.{table}", "hard", passed, counts, detail)


def no_nulls(table: str, df: DataFrame, columns: Sequence[str]) -> CheckResult:
    """No nulls in ``columns``: a null in silver means a raw value was missing or did not parse."""
    row = df.select([F.sum(F.col(c).isNull().cast("long")).alias(c) for c in columns]).first()
    nulls = {c: int(row[c] or 0) for c in columns}
    offending = {c: n for c, n in nulls.items() if n}
    message = "no nulls" if not offending else f"nulls in {offending}"
    return CheckResult(f"no_nulls.{table}", "hard", not offending, offending, message)


def unique_key(table: str, df: DataFrame, key: Sequence[str]) -> CheckResult:
    rows = df.count()
    distinct = df.select(*key).distinct().count()
    duplicates = rows - distinct
    message = f"{duplicates:,} duplicate keys ({', '.join(key)}) in {rows:,} rows"
    return CheckResult(f"unique_key.{table}", "hard", duplicates == 0, duplicates, message)


def positive_amounts(transactions: DataFrame) -> CheckResult:
    bad = transactions.where((F.col("amount_paid") <= 0) | (F.col("amount_received") <= 0)).count()
    message = f"{bad:,} transactions with a zero or negative amount"
    return CheckResult("positive_amounts.transactions", "hard", bad == 0, bad, message)


def transactions_reference_accounts(transactions: DataFrame, accounts: DataFrame) -> CheckResult:
    """Both ends of every transaction are an account of the accounts file."""
    keys = accounts.select("bank_id", "account")
    missing = {}
    for side in ("sender", "receiver"):
        ends = transactions.select(
            F.col(f"{side}_bank_id").alias("bank_id"), F.col(f"{side}_account").alias("account")
        )
        missing[side] = ends.join(keys, on=["bank_id", "account"], how="left_anti").count()
    total = sum(missing.values())
    message = f"{missing['sender']:,} senders and {missing['receiver']:,} receivers not in accounts"
    return CheckResult("references.transactions_accounts", "hard", total == 0, missing, message)


def patterns_resolve(patterns: DataFrame, transactions: DataFrame) -> CheckResult:
    """Every transaction listed in the patterns file is found in the transactions file."""
    rows = patterns.count()
    unmatched = patterns.join(
        transactions.select("transaction_id"), on="transaction_id", how="left_anti"
    ).count()
    value = {"pattern_rows": rows, "matched": rows - unmatched, "unmatched": unmatched}
    message = f"{rows - unmatched:,} of {rows:,} pattern rows match a transaction"
    return CheckResult("references.patterns_transactions", "hard", unmatched == 0, value, message)


def pattern_transactions_are_laundering(
    pattern_transactions: DataFrame, transactions: DataFrame
) -> CheckResult:
    """A transaction listed in a laundering attempt is labelled as laundering."""
    labels = pattern_transactions.join(
        transactions.select("transaction_id", "is_laundering"), on="transaction_id"
    )
    contradicting = labels.where(~F.col("is_laundering")).count()
    message = f"{contradicting:,} pattern transactions labelled as not laundering"
    return CheckResult(
        "labels.pattern_transactions", "hard", contradicting == 0, contradicting, message
    )


# Informational checks ------------------------------------------------------------------------


def laundering_prevalence(transactions: DataFrame, documented_one_in: int | None) -> CheckResult:
    row = transactions.agg(
        F.count(F.lit(1)).alias("rows"), F.sum(F.col("is_laundering").cast("long")).alias("pos")
    ).first()
    rows, positives = int(row["rows"]), int(row["pos"] or 0)
    one_in = rows / positives if positives else None
    value = {
        "transactions": rows,
        "laundering": positives,
        "rate": positives / rows if rows else None,
        "one_in": round(one_in, 1) if one_in else None,
        "documented_one_in": documented_one_in,
    }
    if documented_one_in is None:
        passed = True
    else:
        passed = one_in is not None and abs(one_in / documented_one_in - 1) <= PREVALENCE_TOLERANCE
    shown = f"1 in {one_in:,.0f}" if one_in else "none"
    message = f"{positives:,} laundering of {rows:,} ({shown}; published 1 in {documented_one_in})"
    return CheckResult("prevalence.laundering", "info", passed, value, message)


def documented_period(transactions: DataFrame, documented_days: int | None) -> CheckResult:
    """Rows after the number of days the dataset is documented to span, from its first day."""
    bounds = transactions.agg(
        F.min("timestamp").alias("first"), F.max("timestamp").alias("last")
    ).first()
    first, last = bounds["first"], bounds["last"]
    value: dict[str, Any] = {"first": str(first), "last": str(last), "documented_days": None}
    if documented_days is None or first is None:
        return CheckResult("period.documented_window", "info", True, value, "no documented window")
    end = first.date() + timedelta(days=documented_days)
    after = (
        transactions.where(F.col("transaction_date") >= F.lit(end))
        .agg(
            F.count(F.lit(1)).alias("rows"), F.sum(F.col("is_laundering").cast("long")).alias("pos")
        )
        .first()
    )
    rows_after, laundering_after = int(after["rows"]), int(after["pos"] or 0)
    value |= {
        "documented_days": documented_days,
        "window_end_exclusive": str(end),
        "rows_after_window": rows_after,
        "laundering_after_window": laundering_after,
    }
    message = (
        f"{first} to {last}; {rows_after:,} rows ({laundering_after:,} laundering) on or after "
        f"{end}, beyond the documented {documented_days} days"
    )
    return CheckResult("period.documented_window", "info", rows_after == 0, value, message)


def exact_duplicates(transactions: DataFrame) -> CheckResult:
    """Rows identical in every published field (the id tells them apart)."""
    content = [c for c in transactions.columns if c != "transaction_id"]
    rows = transactions.count()
    duplicates = rows - transactions.select(*content).distinct().count()
    message = f"{duplicates:,} rows repeat another row field for field"
    return CheckResult(
        "duplicates.transaction_content", "info", duplicates == 0, duplicates, message
    )


def laundering_outside_patterns(
    transactions: DataFrame, pattern_transactions: DataFrame
) -> CheckResult:
    laundering = transactions.where(F.col("is_laundering")).select("transaction_id")
    total = laundering.count()
    outside = laundering.join(
        pattern_transactions.select("transaction_id"), on="transaction_id", how="left_anti"
    ).count()
    value = {"laundering": total, "in_a_pattern": total - outside, "in_no_pattern": outside}
    message = f"{outside:,} of {total:,} laundering transactions belong to no listed attempt"
    return CheckResult("patterns.laundering_coverage", "info", outside == 0, value, message)


def transactions_in_several_attempts(pattern_transactions: DataFrame) -> CheckResult:
    shared = (
        pattern_transactions.groupBy("transaction_id")
        .agg(F.countDistinct("attempt_id").alias("attempts"))
        .where(F.col("attempts") > 1)
        .count()
    )
    message = f"{shared:,} transactions are listed in more than one attempt"
    return CheckResult("patterns.shared_transactions", "info", shared == 0, shared, message)


def account_numbers_across_banks(accounts: DataFrame) -> CheckResult:
    """Account numbers that exist at more than one bank: why accounts are keyed by both."""
    shared = accounts.groupBy("account").count().where(F.col("count") > 1).count()
    message = f"{shared:,} account numbers exist at more than one bank"
    return CheckResult("keys.account_number_shared", "info", True, shared, message)


def bank_id_paddings(bronze_transactions: DataFrame) -> CheckResult:
    """How many padded spellings of bank ids the transactions file uses for the same bank."""
    spellings = (
        bronze_transactions.select(F.col("from_bank").alias("raw"))
        .union(bronze_transactions.select(F.col("to_bank").alias("raw")))
        .distinct()
        .withColumn("bank_id", F.col("raw").try_cast("int"))
    )
    row = spellings.agg(
        F.count(F.lit(1)).alias("spellings"), F.countDistinct("bank_id").alias("banks")
    ).first()
    value = {"spellings": int(row["spellings"]), "banks": int(row["banks"])}
    message = f"{value['spellings']:,} raw spellings for {value['banks']:,} banks"
    return CheckResult("keys.bank_id_spellings", "info", True, value, message)


def accounts_without_transactions(transactions: DataFrame, accounts: DataFrame) -> CheckResult:
    ends = (
        transactions.select(
            F.col("sender_bank_id").alias("bank_id"), F.col("sender_account").alias("account")
        )
        .union(
            transactions.select(
                F.col("receiver_bank_id").alias("bank_id"),
                F.col("receiver_account").alias("account"),
            )
        )
        .distinct()
    )
    idle = accounts.join(ends, on=["bank_id", "account"], how="left_anti").count()
    message = f"{idle:,} accounts never send or receive"
    return CheckResult("coverage.idle_accounts", "info", True, idle, message)


# Running all checks --------------------------------------------------------------------------


def run_checks(spark: SparkSession, paths: DatasetPaths) -> QualityReport:
    def silver(table: str) -> DataFrame:
        return spark.read.parquet(str(paths.silver(table)))

    def bronze(table: str) -> DataFrame:
        return spark.read.parquet(str(paths.bronze(table)))

    transactions = silver("transactions")
    accounts = silver("accounts")
    banks = silver("banks")
    entities = silver("entities")
    patterns = silver("laundering_patterns")
    pattern_transactions = silver("pattern_transactions")
    bronze_transactions = bronze("transactions")
    documented = DOCUMENTED.get(paths.dataset)

    checks = [
        row_counts(
            "transactions",
            raw=count_raw_records(paths.transactions_csv),
            bronze=bronze_transactions.count(),
            silver=transactions.count(),
        ),
        row_counts(
            "accounts",
            raw=count_raw_records(paths.accounts_csv),
            bronze=bronze("accounts").count(),
            silver=accounts.count(),
        ),
        row_counts(
            "laundering_patterns",
            bronze=bronze("laundering_patterns").count(),
            silver=patterns.count(),
        ),
        no_nulls("transactions", transactions, TRANSACTION_COLUMNS),
        no_nulls("accounts", accounts, ("bank_id", "account", "entity_id")),
        no_nulls("banks", banks, ("bank_id", "bank_name")),
        no_nulls("entities", entities, ("entity_id", "entity_name")),
        no_nulls(
            "laundering_patterns",
            patterns,
            ("attempt_id", "typology", "transaction_id", *TRANSACTION_COLUMNS[1:-1]),
        ),
        positive_amounts(transactions),
        unique_key("transactions", transactions, ("transaction_id",)),
        unique_key("accounts", accounts, ("bank_id", "account")),
        unique_key("banks", banks, ("bank_id",)),
        unique_key("entities", entities, ("entity_id",)),
        unique_key("pattern_transactions", pattern_transactions, ("transaction_id", "attempt_id")),
        transactions_reference_accounts(transactions, accounts),
        patterns_resolve(patterns, transactions),
        pattern_transactions_are_laundering(pattern_transactions, transactions),
        laundering_prevalence(transactions, documented.laundering_one_in if documented else None),
        documented_period(transactions, documented.days if documented else None),
        exact_duplicates(transactions),
        laundering_outside_patterns(transactions, pattern_transactions),
        transactions_in_several_attempts(pattern_transactions),
        account_numbers_across_banks(accounts),
        bank_id_paddings(bronze_transactions),
        accounts_without_transactions(transactions, accounts),
    ]
    for check in checks:
        log.info("[%s] %s: %s", check.status, check.name, check.message)
    return QualityReport(paths.dataset, checks)
