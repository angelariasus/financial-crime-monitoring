"""Alert cases: rule alerts, model-flagged transactions and screening hits aggregated per account
and review day, with Spark.

Analysts investigate cases, not single alerts. ``fincrime cases --dataset <name>`` turns the
detectors' outputs into cases and writes, under ``gold/cases/``:

* ``cases/``: one row per case, partitioned by ``split``, with its triggers and every signal
  the combined score reads (no label);
* ``labels/``: what the evaluation needs, kept apart: per case whether it holds laundering
  (``cases``), the laundering transactions of each split with their US-dollar value and ends
  (``laundering``), which case holds which of them (``links``) and their attempts
  (``attempts``);
* ``summary.json``: counts by split and trigger, the review points and their hours, timings.

**The case.** A case is one account on one *review day* of a split, the daily batch of the rules
engine: the batch runs at the end of each day, or at the end of a split that ends inside a day
(``review_time``). The case holds the account's transactions of that day in that split, sent
and received (a self-transfer once). A transfer belongs to the cases of both its ends. The
choice is label-free and matches how alerts are produced: the account scenarios alert an
account at a daily evaluation point, and an analyst reviewing an account looks at its
activity of the period.

**Who is not a case.** The high-degree accounts of the rules engine's segment (at least
``segments.high_degree.min_counterparties`` distinct counterparties in train) are never the
subject of a case: one of their days holds thousands of transfers, so reviewing it would count
every laundering transfer among them as found. Their transfers belong to their counterparties'
cases.

**What opens a case** (``config/prioritisation.yaml``):

* a rule alert at the scenarios file's thresholds that names the account (account scenarios)
  or one of its transactions of the day (transaction scenarios);
* a transaction of the day scored by the LightGBM champion at or above the threshold of an
  operating point chosen on validation (``triggers.model_operating_point``);
* a sanctions screening hit on the account's holder, on the first day the account transacts in
  the split (a hit is reviewed once, not every day; its signal stays on every case).

**Signals** (label-free, all known at ``review_time``): per rule scenario the strength of the
account's strongest candidate of the day (the share of its tuning grid the candidate's score
passes, below-the-line candidates included), the number of alerts, of scenarios alerting and
the highest severity; the champion's scores of the day's transactions (highest, mean of the
top three, number flagged at the trigger threshold, and the top transactions for the reason
codes); the GNN challenger's and the stacked model's highest scores when they exist; the day's
activity (transactions, dollars, counterparties); the screening result of the holder. A
transaction's score uses only earlier rows, a candidate's ``alert_time`` is on the review day,
and the screening result does not depend on the transactions, so nothing after the review time
enters a case: a test changes every row after a cut-off and checks that no earlier case moves.
"""

import json
import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from fincrime import fx, graph, rules
from fincrime.datasets import DatasetPaths
from fincrime.queue_settings import Settings
from fincrime.rules_eval import grids
from fincrime.scenarios import RuleSet
from fincrime.splits import TAIL, TEST, VALIDATION, SplitCutoffs, read_cutoffs
from fincrime.transforms import account_key

log = logging.getLogger(__name__)

CASE_SPLITS = (VALIDATION, TEST, TAIL)
CASE_KEY = ["split", "account_key", "review_day"]
SEVERITY = {"low": 1, "medium": 2, "high": 3}
LABEL_TABLES = ("cases", "laundering", "links", "attempts")


class CaseError(RuntimeError):
    """The cases cannot be built (a missing input: splits, candidates, scores)."""


def rule_column(scenario_id: str) -> str:
    return f"rule_{scenario_id}"


# Inputs --------------------------------------------------------------------------------------


def prepare(transactions: DataFrame, rates: DataFrame) -> DataFrame:
    """The label-free rows of the cases: keys, US dollars, the split and the review day."""
    rows = transactions.select(*rules.INPUT_COLUMNS)
    rows = graph.with_party_keys(fx.with_amount_usd(rows, rates))
    return rows.select(
        "transaction_id",
        "timestamp",
        F.to_date("timestamp").alias("review_day"),
        "sender_key",
        "receiver_key",
        F.coalesce(F.col("amount_usd"), F.lit(0.0)).alias("amount_usd"),
    )


def with_split(rows: DataFrame, cutoffs: SplitCutoffs, splits: Sequence[str]) -> DataFrame:
    return rows.withColumn("split", cutoffs.split_column()).where(F.col("split").isin(*splits))


def review_time(cutoffs: SplitCutoffs) -> Column:
    """When the batch of a review day runs: the next midnight, or the split's end before it."""
    midnight = F.to_timestamp(F.date_add(F.col("review_day"), 1))
    expression: Any = None
    for name, (_, high) in cutoffs.bounds().items():
        end = F.least(midnight, F.lit(high))
        expression = (F if expression is None else expression).when(F.col("split") == name, end)
    return expression


def review_points(cutoffs: SplitCutoffs, splits: Sequence[str]) -> dict[str, list[dict]]:
    """The review days of each split, with their span and length in hours."""
    points: dict[str, list[dict]] = {}
    for p in rules.eval_points(cutoffs, [s for s in splits if s in cutoffs.bounds()]):
        points.setdefault(p.split, []).append(
            {
                "day": p.day.isoformat(),
                "from": p.new_from.isoformat(),
                "to": p.end.isoformat(),
                "hours": (p.end - p.new_from).total_seconds() / 3600,
            }
        )
    return points


def ends(rows: DataFrame, hubs: DataFrame) -> DataFrame:
    """Each transaction once per end that can be a case subject: ``account_key``,
    ``counterparty`` and ``direction`` (a self-transfer once, as sent)."""
    sent = rows.select(
        *rows.columns,
        F.col("sender_key").alias("account_key"),
        F.col("receiver_key").alias("counterparty"),
        F.lit("sent").alias("direction"),
    )
    received = rows.where(F.col("sender_key") != F.col("receiver_key")).select(
        *rows.columns,
        F.col("receiver_key").alias("account_key"),
        F.col("sender_key").alias("counterparty"),
        F.lit("received").alias("direction"),
    )
    both = sent.unionByName(received)
    return both.join(F.broadcast(hubs.select("account_key")), on="account_key", how="left_anti")


# Signals -------------------------------------------------------------------------------------


def activity(ends_scored: DataFrame, threshold: float, top: int) -> DataFrame:
    """Per case: the day's activity and the champion's scores of its transactions."""
    has_gnn = "score_gnn" in ends_scored.columns
    has_stack = "score_stack" in ends_scored.columns
    score = F.coalesce(F.col("score_model"), F.lit(0.0))
    entry = F.struct(
        score.alias("score"),
        F.col("transaction_id"),
        F.col("direction"),
        F.col("counterparty"),
        F.col("amount_usd"),
        F.col("timestamp"),
    )
    aggregates = [
        F.count(F.lit(1)).alias("transactions"),
        F.sum((F.col("direction") == "sent").cast("int")).alias("sent"),
        F.sum((F.col("direction") == "received").cast("int")).alias("received"),
        F.sum(F.when(F.col("direction") == "sent", F.col("amount_usd")).otherwise(0.0)).alias(
            "usd_sent"
        ),
        F.sum(F.when(F.col("direction") == "received", F.col("amount_usd")).otherwise(0.0)).alias(
            "usd_received"
        ),
        F.count_distinct("counterparty").alias("counterparties"),
        F.min("timestamp").alias("first_transaction"),
        F.max("timestamp").alias("last_transaction"),
        F.max(score).alias("model_max"),
        F.sum((score >= F.lit(threshold)).cast("int")).alias("model_flagged"),
        F.slice(F.sort_array(F.collect_list(entry), asc=False), 1, top).alias(
            "model_top_transactions"
        ),
    ]
    if has_gnn:
        aggregates.append(F.max("score_gnn").cast("double").alias("gnn_max"))
    if has_stack:
        aggregates.append(F.max("score_stack").cast("double").alias("stack_max"))
    per_case = ends_scored.groupBy(*CASE_KEY).agg(*aggregates)
    top_scores = F.transform("model_top_transactions", lambda x: x["score"])
    return per_case.withColumn(
        "model_top3_mean",
        F.aggregate(F.slice(top_scores, 1, 3), F.lit(0.0).cast("double"), lambda a, x: a + x)
        / F.least(F.size("model_top_transactions"), F.lit(3)),
    ).withColumn("model_max", F.col("model_max").cast("double"))


def candidate_strength(candidates: DataFrame, ruleset: RuleSet) -> DataFrame:
    """Each candidate's grid ``level``, ``strength`` (level over the grid size), whether it is
    an alert at the configured threshold and its severity rank."""
    grid_by_id = grids(ruleset)
    level: Any = None
    configured: Any = None
    size: Any = None
    severity: Any = None
    for scenario in ruleset.enabled:
        grid = grid_by_id[scenario.id]
        is_it = F.col("scenario_id") == scenario.id
        level = (F if level is None else level).when(is_it, grid.level(F.col("score")))
        configured = (F if configured is None else configured).when(
            is_it, F.lit(grid.level_of(grid.configured))
        )
        size = (F if size is None else size).when(is_it, F.lit(len(grid.values)))
        severity = (F if severity is None else severity).when(
            is_it, F.lit(SEVERITY[scenario.severity])
        )
    known = F.col("scenario_id").isin(*grid_by_id)
    return (
        candidates.where(known)
        .withColumn("level", level)
        .withColumn("strength", F.col("level") / size)
        .withColumn("alert", F.col("level") >= configured)
        .withColumn("severity_rank", severity)
        .where(F.col("level") > 0)
    )


def rule_signals(
    candidates: DataFrame, rows: DataFrame, hubs: DataFrame, ruleset: RuleSet
) -> DataFrame:
    """Per case: rule strengths by scenario, alerts, scenarios alerting, severity, and the
    strongest candidate of each scenario (``rule_hits``, for the reason codes)."""
    scored = candidate_strength(candidates, ruleset).withColumn(
        "review_day", F.to_date("alert_time")
    )
    on_accounts = scored.where(F.col("account_key").isNotNull())
    linked = scored.where(F.col("account_key").isNull()).drop("account_key")
    keys = rows.select("transaction_id", "sender_key", "receiver_key")
    on_transactions = (
        linked.join(keys, on="transaction_id")
        .withColumn(
            "account_key", F.explode(F.array_distinct(F.array("sender_key", "receiver_key")))
        )
        .drop("sender_key", "receiver_key")
    )
    columns = [
        "split",
        "account_key",
        "review_day",
        "scenario_id",
        "alert_id",
        "level",
        "strength",
        "alert",
        "severity_rank",
        "score",
        "window_start",
        "window_end",
        "metrics",
    ]
    subjects = (
        on_accounts.select(*columns)
        .unionByName(on_transactions.select(*columns))
        .join(F.broadcast(hubs.select("account_key")), on="account_key", how="left_anti")
    )
    hit = F.struct(
        F.col("scenario_id"),
        F.col("alert_id"),
        F.col("level"),
        F.col("strength"),
        F.col("score"),
        F.col("alert"),
        F.col("window_start"),
        F.col("window_end"),
        F.to_json("metrics").alias("metrics"),
    )
    per_scenario = subjects.groupBy(*CASE_KEY, "scenario_id").agg(
        F.max_by(hit, F.struct("level", "alert_id")).alias("hit"),
        F.max("strength").alias("strength"),
        F.sum(F.col("alert").cast("int")).alias("alerts"),
        F.max(F.when(F.col("alert"), F.col("severity_rank"))).alias("severity"),
    )
    ids = [s.id for s in ruleset.enabled]
    return per_scenario.groupBy(*CASE_KEY).agg(
        F.sum("alerts").cast("int").alias("rule_alerts"),
        F.sum((F.col("alerts") > 0).cast("int")).cast("int").alias("rule_scenarios"),
        F.max("severity").alias("rule_severity"),
        F.array_sort(F.collect_list("hit")).alias("rule_hits"),
        *(
            F.max(F.when(F.col("scenario_id") == s, F.col("strength"))).alias(rule_column(s))
            for s in ids
        ),
    )


def screening_signals(accounts: DataFrame, entities: DataFrame | None) -> DataFrame:
    """Per account: the holder's screening result (``gold/screening``), and its best hit."""
    rows = accounts.select(
        account_key(F.col("bank_id"), F.col("account")).alias("account_key"),
        "entity_id",
        F.col("screening_score").cast("double").alias("screening_score"),
        F.col("screening_alert").cast("boolean").alias("screening_alert"),
    )
    if entities is not None:
        hits = entities.select(
            "entity_id",
            F.col("hit_list").alias("screening_list"),
            F.col("hit_uid").cast("long").alias("screening_uid"),
            F.col("hit_matched_name").alias("screening_matched_name"),
        )
        rows = rows.join(hits, on="entity_id", how="left")
    return rows.drop("entity_id").withColumn("screening_screened", F.lit(True))


# Cases ---------------------------------------------------------------------------------------


def build_cases(
    rows: DataFrame,
    cutoffs: SplitCutoffs,
    *,
    candidates: DataFrame,
    scores: DataFrame,
    hubs: DataFrame,
    ruleset: RuleSet,
    model_threshold: float,
    top_transactions: int,
    screening: DataFrame | None = None,
    screening_trigger: bool = True,
    splits: Sequence[str] = CASE_SPLITS,
) -> DataFrame:
    """The case table from prepared rows (``prepare``), rule candidates, transaction scores
    (``transaction_id``, ``score_model`` and optionally ``score_gnn``, ``score_stack``), the
    high-degree accounts and the screening signals. Only triggered cases are kept."""
    rows = with_split(rows, cutoffs, splits)
    scored = ends(rows, hubs).join(scores, on="transaction_id", how="left")
    per_case = activity(scored, model_threshold, top_transactions)
    candidates = candidates.where(F.col("split").isin(*splits))
    per_rule = rule_signals(candidates, rows, hubs, ruleset)
    cases = per_case.join(per_rule, on=CASE_KEY, how="full_outer")
    ids = [s.id for s in ruleset.enabled]
    zero_ints = ["transactions", "sent", "received", "counterparties", "model_flagged"]
    zero_ints += ["rule_alerts", "rule_scenarios", "rule_severity"]
    cases = cases.fillna(0, subset=zero_ints).fillna(
        0.0, subset=["usd_sent", "usd_received", *(rule_column(s) for s in ids)]
    )
    if screening is not None:
        cases = cases.join(F.broadcast(screening), on="account_key", how="left")
    else:
        cases = (
            cases.withColumn("screening_score", F.lit(None).cast("double"))
            .withColumn("screening_alert", F.lit(None).cast("boolean"))
            .withColumn("screening_list", F.lit(None).cast("string"))
            .withColumn("screening_uid", F.lit(None).cast("long"))
            .withColumn("screening_matched_name", F.lit(None).cast("string"))
            .withColumn("screening_screened", F.lit(None).cast("boolean"))
        )
    cases = cases.fillna(False, subset=["screening_alert", "screening_screened"])
    first_day = (
        cases.where(F.col("transactions") > 0)
        .groupBy("split", "account_key")
        .agg(F.min("review_day").alias("_first_day"))
    )
    cases = cases.join(first_day, on=["split", "account_key"], how="left")
    trigger_screening = (
        F.col("screening_alert") & (F.col("review_day") == F.col("_first_day"))
        if screening_trigger
        else F.lit(False)
    )
    cases = (
        cases.withColumn("trigger_rules", F.col("rule_alerts") > 0)
        .withColumn("trigger_model", F.col("model_flagged") > 0)
        .withColumn("trigger_screening", F.coalesce(trigger_screening, F.lit(False)))
        .where(F.col("trigger_rules") | F.col("trigger_model") | F.col("trigger_screening"))
        .withColumn("review_time", review_time(cutoffs))
        .withColumn(
            "case_id",
            F.substring(
                F.sha2(
                    F.concat_ws(
                        "|", "split", "account_key", F.date_format("review_day", "yyyy-MM-dd")
                    ),
                    256,
                ),
                1,
                24,
            ),
        )
        .withColumn(
            "model_top_transactions",
            F.coalesce(F.col("model_top_transactions"), F.array().cast(_TOP_TYPE)),
        )
        .withColumn("rule_hits", F.coalesce(F.col("rule_hits"), F.array().cast(_HITS_TYPE)))
    )
    head = [
        "case_id",
        "split",
        "account_key",
        "review_day",
        "review_time",
        "trigger_rules",
        "trigger_model",
        "trigger_screening",
        "transactions",
        "sent",
        "received",
        "usd_sent",
        "usd_received",
        "counterparties",
        "first_transaction",
        "last_transaction",
        "rule_alerts",
        "rule_scenarios",
        "rule_severity",
        *(rule_column(s) for s in ids),
        "model_max",
        "model_top3_mean",
        "model_flagged",
    ]
    extra = [c for c in ("gnn_max", "stack_max") if c in cases.columns]
    tail = [
        "screening_screened",
        "screening_alert",
        "screening_score",
        "screening_list",
        "screening_uid",
        "screening_matched_name",
        "rule_hits",
        "model_top_transactions",
    ]
    return cases.select(*head, *extra, *tail)


_TOP_TYPE = (
    "array<struct<score:double,transaction_id:string,direction:string,counterparty:string,"
    "amount_usd:double,timestamp:timestamp>>"
)
_HITS_TYPE = (
    "array<struct<scenario_id:string,alert_id:string,level:int,strength:double,score:double,"
    "alert:boolean,window_start:timestamp,window_end:timestamp,metrics:string>>"
)


# Labels --------------------------------------------------------------------------------------


def case_labels(
    rows: DataFrame,
    labels: DataFrame,
    pattern_transactions: DataFrame,
    cutoffs: SplitCutoffs,
    cases: DataFrame,
    hubs: DataFrame,
    splits: Sequence[str] = CASE_SPLITS,
) -> dict[str, DataFrame]:
    """The evaluation tables: laundering transactions of each split, the cases that hold them
    and each case's label (it holds at least one laundering transaction of its day)."""
    hub_keys = hubs.select(F.col("account_key").alias("_hub")).withColumn("_is_hub", F.lit(True))
    typed = (
        pattern_transactions.select("transaction_id").distinct().withColumn("typed", F.lit(True))
    )
    bad = (
        with_split(rows, cutoffs, splits)
        .join(labels.where(F.col("is_laundering")).select("transaction_id"), on="transaction_id")
        .join(F.broadcast(typed), on="transaction_id", how="left")
        .fillna(False, subset=["typed"])
    )
    flagged_hub = (
        bad.join(F.broadcast(hub_keys), F.col("sender_key") == F.col("_hub"), how="left")
        .withColumnRenamed("_is_hub", "sender_hub")
        .drop("_hub")
        .join(F.broadcast(hub_keys), F.col("receiver_key") == F.col("_hub"), how="left")
        .withColumnRenamed("_is_hub", "receiver_hub")
        .drop("_hub")
        .fillna(False, subset=["sender_hub", "receiver_hub"])
    )
    laundering = flagged_hub.select(
        "split",
        "transaction_id",
        "review_day",
        "sender_key",
        "receiver_key",
        "amount_usd",
        "typed",
        (~(F.col("sender_hub") & F.col("receiver_hub"))).alias("reachable"),
    )
    keys = cases.select("case_id", *CASE_KEY)
    links = (
        ends(
            bad.select("split", "transaction_id", "review_day", "sender_key", "receiver_key"), hubs
        )
        .join(keys, on=CASE_KEY)
        .select("split", "case_id", "transaction_id")
        .distinct()
    )
    usd = laundering.select("transaction_id", "amount_usd")
    per_case = (
        links.join(usd, on="transaction_id")
        .groupBy("case_id")
        .agg(
            F.count(F.lit(1)).cast("int").alias("laundering_transactions"),
            F.sum("amount_usd").alias("laundering_usd"),
        )
    )
    labelled = (
        cases.select("case_id", "split")
        .join(per_case, on="case_id", how="left")
        .fillna(0, subset=["laundering_transactions"])
        .fillna(0.0, subset=["laundering_usd"])
        .withColumn("is_laundering", F.col("laundering_transactions") > 0)
    )
    attempts = laundering.select("split", "transaction_id").join(
        pattern_transactions.select("transaction_id", "attempt_id", "typology"), on="transaction_id"
    )
    return {
        "cases": labelled,
        "laundering": laundering,
        "links": links,
        "attempts": attempts,
    }


# The job -------------------------------------------------------------------------------------


def latest_run(path: Path, command: str) -> str:
    if not path.exists():
        raise CaseError(f"{path} not found; run: fincrime {command} --dataset ...")
    return json.loads(path.read_text(encoding="utf-8"))["run"]


def model_threshold(paths: DatasetPaths, run: str, point: str) -> float:
    """The champion's validation threshold at an operating point of ``metrics.json``."""
    document = json.loads((paths.model_run_dir(run) / "metrics.json").read_text(encoding="utf-8"))
    for p in document["operating_points"]["main"]:
        if p["name"] == point:
            return float(p["threshold"])
    names = [p["name"] for p in document["operating_points"]["main"]]
    raise CaseError(f"operating point {point!r} not in run {run}: {', '.join(names)}")


def score_frame(
    spark: SparkSession,
    paths: DatasetPaths,
    model_run: str,
    gnn_run: str | None,
    splits: Sequence[str],
) -> DataFrame:
    """``transaction_id``, ``score_model`` and, with a GNN run, ``score_gnn``, ``score_stack``."""

    def read(directory: Path, column: str, alias: str) -> DataFrame:
        files = [str(directory / f"{s}.parquet") for s in splits]
        missing = [f for f in files if not Path(f).exists()]
        if missing:
            raise CaseError(f"scores not found: {', '.join(missing)}")
        return spark.read.parquet(*files).select(
            "transaction_id", F.col(column).cast("double").alias(alias)
        )

    scores = read(paths.model_run_dir(model_run) / "scores", "score_main", "score_model")
    if gnn_run:
        gnn_dir = paths.gold_dir / "gnn" / gnn_run
        scores = scores.join(read(gnn_dir / "scores", "score_gnn", "score_gnn"), "transaction_id")
        if (gnn_dir / "stack" / "scores").exists():
            scores = scores.join(
                read(gnn_dir / "stack" / "scores", "score_stack", "score_stack"),
                "transaction_id",
            )
    return scores


def _clear(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)


def _counts(cases: DataFrame) -> dict[str, dict[str, Any]]:
    rows = (
        cases.groupBy("split", "trigger_rules", "trigger_model", "trigger_screening")
        .agg(
            F.count(F.lit(1)).alias("cases"),
            F.sum("transactions").alias("transactions"),
        )
        .collect()
    )
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        name = "+".join(
            t
            for t, on in (
                ("rules", r["trigger_rules"]),
                ("model", r["trigger_model"]),
                ("screening", r["trigger_screening"]),
            )
            if on
        )
        split = out.setdefault(r["split"], {"cases": 0, "by_triggers": {}})
        split["cases"] += int(r["cases"])
        split["by_triggers"][name] = int(r["cases"])
    return out


def run_cases(
    spark: SparkSession,
    paths: DatasetPaths,
    ruleset: RuleSet,
    settings: Settings,
    *,
    splits: Sequence[str] = CASE_SPLITS,
) -> dict[str, Any]:
    """Build ``gold/cases/`` (cases, labels and ``summary.json``) from gold and silver."""
    for needed, command in (
        (paths.splits_file, "splits"),
        (paths.profile_table("fx_rates"), "profile"),
        (paths.rule_candidates_dir, "rules"),
    ):
        if not needed.exists():
            raise CaseError(f"{needed} not found; run: fincrime {command} --dataset ...")
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        log.info("%s: %s in %.1f s", paths.dataset, name, timings[name])
        return time.perf_counter()

    cutoffs = read_cutoffs(paths)
    splits = [s for s in splits if s in cutoffs.bounds()]
    model_run = settings.model_run or latest_run(paths.latest_model_file, "train")
    gnn_latest = paths.gold_dir / "gnn" / "latest.json"
    gnn_run = settings.gnn_run or (
        latest_run(gnn_latest, "gnn-train") if settings.uses_gnn and gnn_latest.exists() else None
    )
    threshold = model_threshold(paths, model_run, settings.triggers.model_operating_point)

    transactions = spark.read.parquet(str(paths.silver("transactions")))
    rates = spark.read.parquet(str(paths.profile_table("fx_rates")))
    rows = prepare(transactions, rates).persist(StorageLevel.MEMORY_AND_DISK)
    minimum = ruleset.segments.high_degree.min_counterparties
    prepared = rules.prepare(transactions, rates)
    hubs = rules.high_degree_accounts(prepared, cutoffs, minimum).localCheckpoint()
    n_hubs = hubs.count()
    candidates = spark.read.parquet(str(paths.rule_candidates_dir))
    scores = score_frame(spark, paths, model_run, gnn_run, splits)
    screening = None
    screening_dir = paths.gold_dir / "screening"
    if (screening_dir / "accounts.parquet").exists():
        entities_file = screening_dir / "entities.parquet"
        screening = screening_signals(
            spark.read.parquet(str(screening_dir / "accounts.parquet")),
            spark.read.parquet(str(entities_file)) if entities_file.exists() else None,
        )
    step = lap("prepare", started)

    cases = build_cases(
        rows,
        cutoffs,
        candidates=candidates,
        scores=scores,
        hubs=hubs,
        ruleset=ruleset,
        model_threshold=threshold,
        top_transactions=settings.reasons.transactions_per_case,
        screening=screening,
        screening_trigger=settings.triggers.screening,
        splits=splits,
    )
    _clear(paths.cases_table("cases"))
    cases.write.partitionBy("split").parquet(str(paths.cases_table("cases")))
    step = lap("cases", step)

    written = spark.read.parquet(str(paths.cases_table("cases")))
    label_frames = case_labels(
        rows,
        transactions.select("transaction_id", "is_laundering"),
        spark.read.parquet(str(paths.silver("pattern_transactions"))),
        cutoffs,
        written,
        hubs,
        splits,
    )
    labels_dir = paths.cases_table("labels")
    _clear(labels_dir)
    for name, frame in label_frames.items():
        frame.write.partitionBy("split").parquet(str(labels_dir / name))
    step = lap("labels", step)

    volume = {
        r["split"]: int(r["n"])
        for r in with_split(rows, cutoffs, splits)
        .groupBy("split")
        .agg(F.count(F.lit(1)).alias("n"))
        .collect()
    }
    counts = _counts(written)
    rows.unpersist()
    timings["total"] = round(time.perf_counter() - started, 1)
    summary = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings_digest": settings.case_digest(),
        "model_run": model_run,
        "gnn_run": gnn_run,
        "model_operating_point": settings.triggers.model_operating_point,
        "model_threshold": threshold,
        "screening": screening is not None,
        "screening_trigger": settings.triggers.screening,
        "high_degree_accounts": n_hubs,
        "high_degree_min_counterparties": minimum,
        "scenarios": [s.id for s in ruleset.enabled],
        "review_points": review_points(cutoffs, splits),
        "splits": {
            s: {"transactions": volume.get(s, 0), **counts.get(s, {"cases": 0, "by_triggers": {}})}
            for s in splits
        },
        "timings_s": timings,
    }
    write_summary(summary, paths.cases_summary)
    return summary


def write_summary(summary: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
