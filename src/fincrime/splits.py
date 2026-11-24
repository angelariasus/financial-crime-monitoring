"""The evaluation design shared by every detector: temporal splits and units of evaluation.

**Temporal split.** As in Altman et al. (2023), transactions are ordered by time and cut at two
timestamps into 60% train, 20% validation and 20% test (by number of transactions). The
cut-offs are computed from the data and saved to ``gold/splits.json``; detectors read them
with ``read_cutoffs`` and label rows with ``SplitCutoffs.split_column``. The timestamp clock has
minute resolution, so a cut-off is a minute and a split holds the rows before it. With
``boundary="day"`` the cut-offs are instead whole days, chosen like IBM's Multi-GNN reference
code does (the day pair whose shares are closest to 60/20/20, by the largest relative error).

**The tail.** The files run past the period the paper documents (HI-Small 18 days against 10,
HI-Medium 28 against 16). After the documented period normal activity has stopped and what is
left is mostly the later transactions of listed laundering attempts, most of them begun inside
it. ``tail_policy`` says what to do with those rows:

* ``separate`` (default): the cut-offs are computed on the documented period only; the rest is
  a fourth split, ``tail``, which is reported but never used to train or tune;
* ``test``: the cut-offs are computed on all rows, so the tail ends up in test (the literal
  reading of the paper's protocol);
* ``drop``: the same cut-offs as ``separate``, and the tail rows get no split at all.

``TAIL_DECISION`` gives the reason for the default, and ``splits.json`` quantifies all three.

**Units.** A detector flags transactions; it is scored on three units:

* *transaction*: the transfer, labelled by ``is_laundering``;
* *account*: an account (``account_key``) in a split is laundering if it sent or received at
  least one laundering transaction in that split, and flagged if a flagged transaction in the
  split touches it;
* *attempt*: a laundering attempt of the patterns file, present in a split if at least one of
  its transactions falls in it, and detected there if at least one of those is flagged. Every
  attempt is laundering, so this unit measures recall by typology.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, get_args

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from fincrime.datasets import DOCUMENTED, DatasetPaths
from fincrime.transforms import party_key

log = logging.getLogger(__name__)

TailPolicy = Literal["separate", "test", "drop"]
Boundary = Literal["timestamp", "day"]
TAIL_POLICIES: tuple[str, ...] = get_args(TailPolicy)
BOUNDARIES: tuple[str, ...] = get_args(Boundary)
DEFAULT_TAIL_POLICY: TailPolicy = "separate"
DEFAULT_BOUNDARY: Boundary = "timestamp"
FRACTIONS = (0.6, 0.2, 0.2)

TRAIN, VALIDATION, TEST, TAIL = "train", "validation", "test", "tail"
SPLITS = (TRAIN, VALIDATION, TEST)

# The clock's resolution: the exclusive end of the last split is one tick after its last row.
TICK = timedelta(minutes=1)

TAIL_DECISION = (
    "After the documented period normal activity stops: the rows left are a tiny share of the "
    "data, most of them laundering, all of that laundering listed in attempts (mostly attempts "
    "that began inside the period), and almost every account still transacting launders. In "
    "test, they would raise its prevalence and reward a detector for recognising how the "
    "simulation winds down rather than laundering. Dropping them would hide how those attempts "
    "end. So the 60/20/20 cut-offs are computed on the documented period, and the tail is a "
    "separate set: reported, never trained or tuned on, and added to test only to compare with "
    "results published on the whole file."
)


class SplitError(ValueError):
    """The data cannot be split as asked (too few distinct timestamps or days)."""


@dataclass(frozen=True)
class SplitCutoffs:
    """Where the splits of one dataset start and end; every end is exclusive.

    train is ``[start, validation_start)``, validation ``[validation_start, test_start)``, test
    ``[test_start, test_end)`` and, with the ``separate`` policy, tail ``[test_end, tail_end)``.
    """

    dataset: str
    tail_policy: str
    boundary: str
    fractions: tuple[float, float, float]
    start: datetime
    validation_start: datetime
    test_start: datetime
    test_end: datetime
    tail_end: datetime | None
    window_end: datetime | None

    def bounds(self) -> dict[str, tuple[datetime, datetime]]:
        bounds = {
            TRAIN: (self.start, self.validation_start),
            VALIDATION: (self.validation_start, self.test_start),
            TEST: (self.test_start, self.test_end),
        }
        if self.tail_end is not None:
            bounds[TAIL] = (self.test_end, self.tail_end)
        return bounds

    def split_of(self, timestamp: datetime) -> str | None:
        for name, (low, high) in self.bounds().items():
            if low <= timestamp < high:
                return name
        return None

    def split_column(self, timestamp: Column | str = "timestamp") -> Column:
        """The split of each row as a Spark column; null outside every split."""
        ts = F.col(timestamp) if isinstance(timestamp, str) else timestamp
        expression: Any = None
        for name, (low, high) in self.bounds().items():
            condition = (ts >= F.lit(low)) & (ts < F.lit(high))
            expression = (F if expression is None else expression).when(condition, F.lit(name))
        return expression

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        return {k: v.isoformat() if isinstance(v, datetime) else v for k, v in values.items()}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SplitCutoffs":
        def when(key: str) -> datetime | None:
            return datetime.fromisoformat(values[key]) if values.get(key) else None

        return cls(
            dataset=values["dataset"],
            tail_policy=values["tail_policy"],
            boundary=values["boundary"],
            fractions=tuple(values["fractions"]),
            start=when("start"),
            validation_start=when("validation_start"),
            test_start=when("test_start"),
            test_end=when("test_end"),
            tail_end=when("tail_end"),
            window_end=when("window_end"),
        )


@dataclass(frozen=True)
class MinuteCount:
    """Transactions at one timestamp: the input the cut-offs are computed from."""

    timestamp: datetime
    transactions: int
    laundering: int = 0
    typed: int = 0


# Cut-offs ------------------------------------------------------------------------------------


def _check_policy(tail_policy: str, boundary: str, fractions: Sequence[float]) -> None:
    if tail_policy not in TAIL_POLICIES:
        raise ValueError(f"tail policy {tail_policy!r} is not one of {TAIL_POLICIES}")
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary {boundary!r} is not one of {BOUNDARIES}")
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError(f"fractions must be three positive shares summing to 1, not {fractions}")


def _timestamp_cutoffs(
    counts: Sequence[MinuteCount], fractions: Sequence[float]
) -> tuple[datetime, datetime]:
    """The two timestamps whose rows-before are closest to the 60% and 80% marks."""
    total = sum(c.transactions for c in counts)
    targets = (fractions[0] * total, (fractions[0] + fractions[1]) * total)
    before, candidates = 0, []
    for count in counts:
        candidates.append((count.timestamp, before))
        before += count.transactions
    # The first timestamp cannot be a cut-off: the train split would be empty.
    candidates = candidates[1:]
    if len(candidates) < 2:
        raise SplitError("fewer than three distinct timestamps: nothing to split")
    first = min(candidates, key=lambda c: (abs(c[1] - targets[0]), c[0]))
    later = [c for c in candidates if c[0] > first[0]]
    if not later:
        raise SplitError("no timestamp left after the validation cut-off")
    second = min(later, key=lambda c: (abs(c[1] - targets[1]), c[0]))
    return first[0], second[0]


def _day_cutoffs(
    counts: Sequence[MinuteCount], fractions: Sequence[float]
) -> tuple[datetime, datetime]:
    """Midnights ``i < j`` whose day totals best match the fractions (smallest max error)."""
    first_day = counts[0].timestamp.date()
    days = (counts[-1].timestamp.date() - first_day).days + 1
    totals = [0] * days
    for count in counts:
        totals[(count.timestamp.date() - first_day).days] += count.transactions
    if days < 3:
        raise SplitError("fewer than three days: cannot split on day boundaries")
    grand = sum(totals)
    best: tuple[float, int, int] | None = None
    for i in range(1, days - 1):
        for j in range(i + 1, days):
            shares = (sum(totals[:i]) / grand, sum(totals[i:j]) / grand, sum(totals[j:]) / grand)
            error = max(abs(s - f) / f for s, f in zip(shares, fractions, strict=True))
            if best is None or error < best[0]:
                best = (error, i, j)
    assert best is not None
    midnight = datetime.combine(first_day, datetime.min.time())
    return midnight + timedelta(days=best[1]), midnight + timedelta(days=best[2])


def cutoffs_from_counts(
    counts: Sequence[MinuteCount],
    *,
    dataset: str,
    window_end: datetime | None,
    tail_policy: TailPolicy = DEFAULT_TAIL_POLICY,
    boundary: Boundary = DEFAULT_BOUNDARY,
    fractions: Sequence[float] = FRACTIONS,
) -> SplitCutoffs:
    """Cut-offs from transaction counts per timestamp (any order).

    ``window_end`` is the first instant after the documented period, or None if the dataset
    has none (then every policy is the same).
    """
    _check_policy(tail_policy, boundary, fractions)
    ordered = sorted(counts, key=lambda c: c.timestamp)
    if not ordered:
        raise SplitError("no transactions")
    last = ordered[-1].timestamp
    has_tail = window_end is not None and last >= window_end
    if has_tail and tail_policy != "test":
        population = [c for c in ordered if c.timestamp < window_end]
        test_end = window_end
        tail_end = last + TICK if tail_policy == "separate" else None
    else:
        population, test_end, tail_end = ordered, last + TICK, None
    choose = _timestamp_cutoffs if boundary == "timestamp" else _day_cutoffs
    validation_start, test_start = choose(population, fractions)
    return SplitCutoffs(
        dataset=dataset,
        tail_policy=tail_policy,
        boundary=boundary,
        fractions=tuple(fractions),
        start=ordered[0].timestamp,
        validation_start=validation_start,
        test_start=test_start,
        test_end=test_end,
        tail_end=tail_end,
        window_end=window_end,
    )


def tally(counts: Sequence[MinuteCount], cutoffs: SplitCutoffs) -> dict[str, dict[str, Any]]:
    """Transactions, laundering and prevalence of each split, from the per-timestamp counts."""
    totals = {name: [0, 0, 0] for name in cutoffs.bounds()}
    excluded = [0, 0, 0]
    for count in counts:
        name = cutoffs.split_of(count.timestamp)
        target = totals[name] if name else excluded
        target[0] += count.transactions
        target[1] += count.laundering
        target[2] += count.typed
    result = {name: _tally_entry(*values) for name, values in totals.items()}
    if any(excluded):
        result["excluded"] = _tally_entry(*excluded)
    return result


def _tally_entry(transactions: int, laundering: int, typed: int) -> dict[str, Any]:
    return {
        "transactions": transactions,
        "laundering": laundering,
        "typed": typed,
        "untyped": laundering - typed,
        "prevalence": laundering / transactions if transactions else None,
    }


# Spark side ----------------------------------------------------------------------------------


def window_end_of(dataset: str, first: datetime) -> datetime | None:
    documented = DOCUMENTED.get(dataset)
    if documented is None:
        return None
    return datetime.combine(documented.window_end(first.date()), datetime.min.time())


def minute_counts(transactions: DataFrame, pattern_transactions: DataFrame) -> list[MinuteCount]:
    """Counts per timestamp (a few tens of thousands of rows for the published datasets)."""
    typed = pattern_transactions.select("transaction_id").distinct().withColumn("_typed", F.lit(1))
    rows = (
        transactions.join(F.broadcast(typed), on="transaction_id", how="left")
        .groupBy("timestamp")
        .agg(
            F.count(F.lit(1)).alias("transactions"),
            F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
            F.sum(F.coalesce("_typed", F.lit(0))).alias("typed"),
        )
        .collect()
    )
    return [
        MinuteCount(r["timestamp"], int(r["transactions"]), int(r["laundering"]), int(r["typed"]))
        for r in rows
    ]


def with_split(transactions: DataFrame, cutoffs: SplitCutoffs) -> DataFrame:
    """Add ``split``; rows outside every split (the dropped tail) are removed."""
    return transactions.withColumn("split", cutoffs.split_column()).where(
        F.col("split").isNotNull()
    )


def _flag(flag: str | None) -> list[Column]:
    return [] if flag is None else [F.col(flag).cast("boolean").alias(flag)]


def transaction_labels(
    transactions: DataFrame, cutoffs: SplitCutoffs, flag: str | None = None
) -> DataFrame:
    """``split``, ``transaction_id``, ``is_laundering`` (and the ``flag`` column, if given)."""
    return with_split(transactions, cutoffs).select(
        "split", "transaction_id", "is_laundering", *_flag(flag)
    )


def account_labels(
    transactions: DataFrame, cutoffs: SplitCutoffs, flag: str | None = None
) -> DataFrame:
    """One row per (split, account): ``is_laundering`` and the transaction counts behind it.

    With ``flag`` (a boolean column of ``transactions``), the account is flagged when any
    transaction touching it in the split is.
    """
    rows = with_split(transactions, cutoffs)
    extra = [] if flag is None else [F.col(flag).cast("boolean").alias("_flag")]
    ends = rows.select(
        "split", party_key("sender").alias("account_key"), "is_laundering", *extra
    ).unionByName(
        rows.where(
            (F.col("sender_bank_id") != F.col("receiver_bank_id"))
            | (F.col("sender_account") != F.col("receiver_account"))
        ).select("split", party_key("receiver").alias("account_key"), "is_laundering", *extra)
    )
    aggregates = [
        F.max("is_laundering").alias("is_laundering"),
        F.count(F.lit(1)).alias("transactions"),
        F.sum(F.col("is_laundering").cast("long")).alias("laundering_transactions"),
    ]
    if flag is not None:
        aggregates.append(F.max("_flag").alias(flag))
    return ends.groupBy("split", "account_key").agg(*aggregates)


def attempt_labels(
    transactions: DataFrame,
    pattern_transactions: DataFrame,
    cutoffs: SplitCutoffs,
    flag: str | None = None,
) -> DataFrame:
    """One row per (split, attempt) present in the split: typology, transactions in the split
    and ``splits`` (how many splits the attempt reaches). With ``flag``, ``detected`` is true
    when at least one of its transactions in the split is flagged.
    """
    rows = with_split(transactions, cutoffs).join(
        pattern_transactions.select("transaction_id", "attempt_id", "typology"),
        on="transaction_id",
    )
    aggregates = [F.count(F.lit(1)).alias("transactions")]
    if flag is not None:
        aggregates.append(F.max(F.col(flag).cast("boolean")).alias("detected"))
    per_split = rows.groupBy("split", "attempt_id", "typology").agg(*aggregates)
    reach = per_split.groupBy("attempt_id").agg(F.count(F.lit(1)).alias("splits"))
    return per_split.join(reach, on="attempt_id")


def compute_cutoffs(
    spark: SparkSession,
    paths: DatasetPaths,
    *,
    tail_policy: TailPolicy = DEFAULT_TAIL_POLICY,
    boundary: Boundary = DEFAULT_BOUNDARY,
    fractions: Sequence[float] = FRACTIONS,
) -> tuple[SplitCutoffs, list[MinuteCount]]:
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    patterns = spark.read.parquet(str(paths.silver("pattern_transactions")))
    counts = minute_counts(transactions, patterns)
    first = min(c.timestamp for c in counts)
    cutoffs = cutoffs_from_counts(
        counts,
        dataset=paths.dataset,
        window_end=window_end_of(paths.dataset, first),
        tail_policy=tail_policy,
        boundary=boundary,
        fractions=fractions,
    )
    return cutoffs, counts


def summarize_splits(
    transactions: DataFrame, pattern_transactions: DataFrame, cutoffs: SplitCutoffs
) -> list[dict[str, Any]]:
    """Per split: span, volume, prevalence by unit, and the typology mix of its attempts."""
    rows = with_split(transactions, cutoffs)
    volume = {
        r["split"]: r.asDict()
        for r in rows.groupBy("split")
        .agg(
            F.min("timestamp").alias("first"),
            F.max("timestamp").alias("last"),
            F.count_distinct("transaction_date").alias("days"),
            F.count(F.lit(1)).alias("transactions"),
            F.sum(F.col("is_laundering").cast("long")).alias("laundering"),
            F.avg(F.dayofweek("transaction_date").isin(1, 7).cast("double")).alias("weekend_share"),
        )
        .collect()
    }
    accounts = {
        r["split"]: r.asDict()
        for r in account_labels(transactions, cutoffs)
        .groupBy("split")
        .agg(
            F.count(F.lit(1)).alias("accounts"),
            F.sum(F.col("is_laundering").cast("long")).alias("laundering_accounts"),
        )
        .collect()
    }
    attempt_rows = attempt_labels(transactions, pattern_transactions, cutoffs)
    typed = {
        r["split"]: int(r["typed"])
        for r in attempt_rows.groupBy("split").agg(F.sum("transactions").alias("typed")).collect()
    }
    mix: dict[str, dict[str, int]] = {}
    shared: dict[str, int] = {}
    for r in (
        attempt_rows.groupBy("split", "typology")
        .agg(
            F.count(F.lit(1)).alias("attempts"),
            F.sum((F.col("splits") > 1).cast("long")).alias("shared"),
        )
        .collect()
    ):
        mix.setdefault(r["split"], {})[r["typology"]] = int(r["attempts"])
        shared[r["split"]] = shared.get(r["split"], 0) + int(r["shared"])

    summary = []
    for name, (low, high) in cutoffs.bounds().items():
        v = volume.get(name, {})
        a = accounts.get(name, {})
        n, positives = int(v.get("transactions", 0)), int(v.get("laundering") or 0)
        n_accounts, bad_accounts = int(a.get("accounts", 0)), int(a.get("laundering_accounts") or 0)
        attempts_by_typology = dict(sorted(mix.get(name, {}).items()))
        summary.append(
            {
                "split": name,
                "from": low.isoformat(),
                "to_exclusive": high.isoformat(),
                "first_transaction": v.get("first"),
                "last_transaction": v.get("last"),
                "days": v.get("days", 0),
                "weekend_share": v.get("weekend_share"),
                "transactions": n,
                "share_of_transactions": None,
                "laundering": positives,
                "typed_laundering": typed.get(name, 0),
                "untyped_laundering": positives - typed.get(name, 0),
                "prevalence": positives / n if n else None,
                "accounts": n_accounts,
                "laundering_accounts": bad_accounts,
                "account_prevalence": bad_accounts / n_accounts if n_accounts else None,
                "attempts": sum(attempts_by_typology.values()),
                "attempts_also_in_another_split": shared.get(name, 0),
                "attempts_by_typology": attempts_by_typology,
            }
        )
    total = sum(s["transactions"] for s in summary)
    for s in summary:
        s["share_of_transactions"] = s["transactions"] / total if total else None
    return summary


def tail_options(counts: Sequence[MinuteCount], cutoffs: SplitCutoffs) -> list[dict[str, Any]]:
    """The three tail policies side by side, with the same boundary and fractions."""
    options = []
    for policy in TAIL_POLICIES:
        alternative = cutoffs_from_counts(
            counts,
            dataset=cutoffs.dataset,
            window_end=cutoffs.window_end,
            tail_policy=policy,  # type: ignore[arg-type]
            boundary=cutoffs.boundary,  # type: ignore[arg-type]
            fractions=cutoffs.fractions,
        )
        options.append(
            {
                "tail_policy": policy,
                "cutoffs": alternative.to_dict(),
                "splits": tally(counts, alternative),
            }
        )
    return options


def build_splits(
    spark: SparkSession,
    paths: DatasetPaths,
    *,
    tail_policy: TailPolicy = DEFAULT_TAIL_POLICY,
    boundary: Boundary = DEFAULT_BOUNDARY,
    fractions: Sequence[float] = FRACTIONS,
) -> dict[str, Any]:
    """Compute the cut-offs, their report and the alternatives; write ``splits.json``."""
    cutoffs, counts = compute_cutoffs(
        spark, paths, tail_policy=tail_policy, boundary=boundary, fractions=fractions
    )
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    patterns = spark.read.parquet(str(paths.silver("pattern_transactions")))
    other_boundary = "day" if boundary == "timestamp" else "timestamp"
    variant = cutoffs_from_counts(
        counts,
        dataset=paths.dataset,
        window_end=cutoffs.window_end,
        tail_policy=tail_policy,
        boundary=other_boundary,  # type: ignore[arg-type]
        fractions=fractions,
    )
    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": "temporal split by transaction count at two cut-offs (Altman et al. 2023)",
        "tail_policy_reason": TAIL_DECISION,
        "cutoffs": cutoffs.to_dict(),
        "splits": summarize_splits(transactions, patterns, cutoffs),
        "tail_options": tail_options(counts, cutoffs),
        "boundary_variant": {"cutoffs": variant.to_dict(), "splits": tally(counts, variant)},
    }
    write_splits(document, paths.splits_file)
    for s in document["splits"]:
        log.info(
            "%s %s: %s to %s, %d transactions, %d laundering (prevalence %.5f), %d attempts",
            paths.dataset,
            s["split"],
            s["from"],
            s["to_exclusive"],
            s["transactions"],
            s["laundering"],
            s["prevalence"] or 0,
            s["attempts"],
        )
    return document


def _default(value: Any) -> Any:
    if isinstance(value, datetime | date):
        return value.isoformat()
    raise TypeError(f"not serialisable: {type(value)}")


def write_splits(document: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, default=_default) + "\n", encoding="utf-8")


def read_cutoffs(paths: DatasetPaths) -> SplitCutoffs:
    """The cut-offs saved by ``fincrime splits`` for a dataset."""
    document = json.loads(paths.splits_file.read_text(encoding="utf-8"))
    return SplitCutoffs.from_dict(document["cutoffs"])
