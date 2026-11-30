"""The investigation graph's bulk files: CSV for ``neo4j-admin database import full``.

``fincrime graph-export`` reads the lake (silver tables, the rules' alerts, the case queue, the
champion's scores, the screening results) with pyarrow and writes, under
``<data dir>/neo4j/import/<dataset>/``, one CSV file per node and relationship type, the
transfers one file a day, and ``import.args``, the argument file the import reads
(``neo4j-admin database import full @/import/<dataset>/import.args <database>``). No Spark.

The graph:

* ``(:Account {key})``, ``(:Entity {entity_id})``, ``(:Bank {bank_id})``;
  ``(:Entity)-[:HOLDS]->(:Account)-[:HELD_AT]->(:Bank)``;
* ``(:Account)-[:TRANSFER]->(:Account)``, one relationship per transaction with its published
  fields, the dollar amount, its split, the champion's score (validation, test and tail), the
  transaction rules that alerted on it and, as ground truth of the simulator, its laundering
  label, attempt and typology;
* ``(:Alert)-[:RAISED_ON]->(:Account)``: every rule alert (an account alert on its account, a
  transaction alert on both ends of the transfer);
* ``(:Case)-[:CONCERNS]->(:Account)`` and ``(:Case)-[:INCLUDES]->(:Alert)``: the prioritised
  queue's cases with rank, priority, capacity flag and reason codes (as JSON), and their labels;
* ``(:Attempt)-[:INVOLVES]->(:Account)``: the laundering attempts of the patterns file.

Indexes and constraints are created after the import (``fincrime graph-index``): the record
storage of Neo4j Community does not take a schema file at import time.
"""

import json
import logging
import shutil
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths

log = logging.getLogger(__name__)

# The container path where docker-compose.yml mounts <data dir>/neo4j/import.
CONTAINER_IMPORT_DIR = "/import"
ARRAY_DELIMITER = ";"
_EPOCH = datetime(1970, 1, 1)
SPLITS = ("train", "validation", "test", "tail")

NODE_FILES = {
    "Account": "accounts.csv",
    "Entity": "entities.csv",
    "Bank": "banks.csv",
    "Attempt": "attempts.csv",
    "Case": "cases.csv",
    "Alert": "alerts.csv",
}
RELATIONSHIP_FILES = {
    "HOLDS": "holds.csv",
    "HELD_AT": "held_at.csv",
    "INVOLVES": "involves.csv",
    "CONCERNS": "concerns.csv",
    "INCLUDES": "includes.csv",
    "RAISED_ON": "raised_on.csv",
}
TRANSFER_HEADER = "transfers-header.csv"
TRANSFER_DIR = "transfers"
TRANSFER_COLUMNS = (
    ":START_ID(Account)",
    ":END_ID(Account)",
    "transaction_id",
    "minute:long",
    "amount_paid:double",
    "payment_currency",
    "amount_received:double",
    "receiving_currency",
    "payment_format",
    "amount_usd:double",
    "split",
    "score:float",
    "rule_alerts:string[]",
    "laundering:boolean",
    "attempt_id:long",
    "typology",
)


class GraphExportError(RuntimeError):
    """The lake lacks a table the graph is built from."""


def epoch_minutes(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Whole minutes since the epoch of a timestamp column (naive, read as UTC)."""
    ns = pc.cast(values, pa.timestamp("ns")).cast(pa.int64())
    return pc.divide(ns, 60_000_000_000)


def minute_of(moment: datetime) -> int:
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    return int((moment - _EPOCH).total_seconds()) // 60


def account_keys(banks: pa.Array | pa.ChunkedArray, accounts: pa.Array | pa.ChunkedArray):
    """``<bank id>:<account>`` (``transforms.account_key``) as a pyarrow column."""
    return pc.binary_join_element_wise(pc.cast(banks, pa.string()), accounts, ":")


def joined(values: Iterable[Sequence[str] | None]) -> list[str | None]:
    """Lists as ``;``-separated strings (a CSV array of neo4j-admin); None when empty."""
    return [ARRAY_DELIMITER.join(v) if v else None for v in values]


def write_csv(table: pa.Table, path: Path, *, header: bool = True) -> int:
    """Write ``table`` as CSV (every string quoted, nulls empty); the bytes written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcsv.write_csv(table, path, pcsv.WriteOptions(include_header=header))
    return path.stat().st_size


def _read(path: Path, columns: Sequence[str] | None = None) -> pa.Table:
    if not path.exists():
        raise GraphExportError(f"{path} not found")
    return pds.dataset(path, format="parquet", partitioning="hive").to_table(columns=columns)


def _cutoffs(paths: DatasetPaths) -> dict[str, tuple[int, int]]:
    if not paths.splits_file.exists():
        raise GraphExportError(f"{paths.splits_file} not found; run: fincrime splits")
    cut = json.loads(paths.splits_file.read_text(encoding="utf-8"))["cutoffs"]
    bounds = {
        "train": ("start", "validation_start"),
        "validation": ("validation_start", "test_start"),
        "test": ("test_start", "test_end"),
        "tail": ("test_end", "tail_end"),
    }
    out = {}
    for split, (low, high) in bounds.items():
        if cut.get(low) and cut.get(high):
            out[split] = (
                minute_of(datetime.fromisoformat(cut[low])),
                minute_of(datetime.fromisoformat(cut[high])),
            )
    return out


def split_of(minutes: np.ndarray, cutoffs: dict[str, tuple[int, int]]) -> np.ndarray:
    """The split of each epoch minute; empty outside every split."""
    out = np.full(len(minutes), "", dtype=object)
    for split, (low, high) in cutoffs.items():
        out[(minutes >= low) & (minutes < high)] = split
    return out


# Nodes and their small relationships -------------------------------------------------------


def account_nodes(paths: DatasetPaths) -> tuple[pa.Table, dict[str, Any]]:
    accounts = _read(paths.silver("accounts"))
    keys = account_keys(accounts["bank_id"], accounts["account"])
    hubs_path = paths.stream_side_dir / "hubs.parquet"
    hubs = pq.read_table(hubs_path).column("account_key") if hubs_path.exists() else pa.array([])
    high = pc.is_in(keys, value_set=pa.array(hubs.to_pylist(), pa.string()))
    score = pa.nulls(len(keys), pa.float64())
    alert = pa.nulls(len(keys), pa.bool_())
    screening_path = paths.gold_dir / "screening" / "accounts.parquet"
    if screening_path.exists():
        screened = pq.read_table(screening_path)
        screened_keys = account_keys(screened["bank_id"], screened["account"])
        at = pc.index_in(keys, value_set=screened_keys)
        score = pc.take(screened["screening_score"], at)
        alert = pc.take(screened["screening_alert"], at)
    table = pa.table(
        {
            "key:ID(Account)": keys,
            "bank_id:long": accounts["bank_id"],
            "account": accounts["account"],
            "entity_id": accounts["entity_id"],
            "high_degree:boolean": high,
            "screening_score:double": score,
            "screening_alert:boolean": alert,
        }
    )
    facts = {"high_degree": len(hubs), "screening": screening_path.exists()}
    return table, facts


def entity_nodes(paths: DatasetPaths) -> pa.Table:
    entities = _read(paths.silver("entities"))
    return pa.table(
        {
            "entity_id:ID(Entity)": entities["entity_id"],
            "name": entities["entity_name"],
            "type": entities["entity_type"],
        }
    )


def bank_nodes(paths: DatasetPaths) -> pa.Table:
    banks = _read(paths.silver("banks"))
    return pa.table(
        {
            ":ID(Bank)": pc.cast(banks["bank_id"], pa.string()),
            "bank_id:long": banks["bank_id"],
            "name": banks["bank_name"],
            "country": banks["bank_country"],
            "crypto:boolean": banks["is_crypto_bank"],
        }
    )


def holder_relationships(accounts: pa.Table) -> tuple[pa.Table, pa.Table]:
    keys = accounts["key:ID(Account)"]
    holds = pa.table(
        {
            ":START_ID(Entity)": accounts["entity_id"],
            ":END_ID(Account)": keys,
        }
    )
    held_at = pa.table(
        {
            ":START_ID(Account)": keys,
            ":END_ID(Bank)": pc.cast(accounts["bank_id:long"], pa.string()),
        }
    )
    return holds, held_at


def attempt_tables(paths: DatasetPaths) -> tuple[pa.Table, pa.Table]:
    """Attempt nodes (typology, size, first and last minute) and the accounts they involve."""
    rows = _read(paths.silver("laundering_patterns")).to_pandas()
    rows["minute"] = (rows["timestamp"] - _EPOCH).dt.total_seconds() // 60
    rows["sender"] = rows["sender_bank_id"].astype(str) + ":" + rows["sender_account"]
    rows["receiver"] = rows["receiver_bank_id"].astype(str) + ":" + rows["receiver_account"]
    grouped = rows.groupby("attempt_id").agg(
        typology=("typology", "first"),
        detail=("detail", "first"),
        transactions=("transaction_id", "count"),
        first_minute=("minute", "min"),
        last_minute=("minute", "max"),
    )
    grouped = grouped.reset_index().sort_values("attempt_id")
    attempts = pa.table(
        {
            ":ID(Attempt)": pa.array(grouped["attempt_id"].astype(str)),
            "attempt_id:long": pa.array(grouped["attempt_id"].astype("int64")),
            "typology": pa.array(grouped["typology"]),
            "detail": pa.array(grouped["detail"].fillna("").astype(str)),
            "transactions:long": pa.array(grouped["transactions"].astype("int64")),
            "first_minute:long": pa.array(grouped["first_minute"].astype("int64")),
            "last_minute:long": pa.array(grouped["last_minute"].astype("int64")),
        }
    )
    ends = (
        np.concatenate([rows["attempt_id"].to_numpy(), rows["attempt_id"].to_numpy()]),
        np.concatenate([rows["sender"].to_numpy(), rows["receiver"].to_numpy()]),
    )
    pairs = sorted(set(zip(ends[0].tolist(), ends[1].tolist(), strict=True)))
    involves = pa.table(
        {
            ":START_ID(Attempt)": pa.array([str(a) for a, _ in pairs]),
            ":END_ID(Account)": pa.array([k for _, k in pairs]),
        }
    )
    return attempts, involves


def _latest_run(path: Path) -> str | None:
    return json.loads(path.read_text(encoding="utf-8"))["run"] if path.exists() else None


def case_typologies(paths: DatasetPaths, case_ids: pa.ChunkedArray) -> pa.Array:
    """The typologies of the laundering attempts each case holds (labels; ``;``-joined)."""
    links = _read(paths.cases_dir / "labels" / "links", ["case_id", "transaction_id"])
    attempts = _read(paths.cases_dir / "labels" / "attempts", ["transaction_id", "typology"])
    at = pc.index_in(links["transaction_id"], value_set=attempts["transaction_id"])
    pairs = pa.table({"case_id": links["case_id"], "typology": pc.take(attempts["typology"], at)})
    pairs = pairs.filter(pc.is_valid(pairs["typology"]))
    grouped = pairs.group_by("case_id").aggregate([("typology", "distinct")])
    found = pc.index_in(case_ids, value_set=grouped["case_id"])
    values = [sorted(v) for v in grouped["typology_distinct"].to_pylist()]
    return pc.take(pa.array(joined(values), pa.string()), found)


def case_tables(
    paths: DatasetPaths, known_alerts: pa.Array | pa.ChunkedArray
) -> tuple[pa.Table, pa.Table, pa.Table, dict[str, Any]]:
    """Case nodes from the prioritised queue, with the case labels, and their relationships
    (``INCLUDES`` only to alerts in ``known_alerts``)."""
    run = _latest_run(paths.latest_prioritisation_file)
    if run is None:
        raise GraphExportError(f"{paths.latest_prioritisation_file} not found; run: prioritise")
    queue = _read(paths.prioritisation_run_dir(run) / "queue")
    cases = _read(paths.cases_table("cases"), ["case_id", "rule_hits"])
    labels = _read(paths.cases_dir / "labels" / "cases")
    cutoffs = _cutoffs(paths)

    at = pc.index_in(queue["case_id"], value_set=labels["case_id"])
    review_day = queue["review_day"]
    day_start = epoch_minutes(pc.cast(review_day, pa.timestamp("ns")))
    split_start = pa.array(
        [cutoffs[s][0] if s in cutoffs else None for s in queue["split"].to_pylist()], pa.int64()
    )
    window_start = pc.max_element_wise(day_start, split_start)
    typologies = case_typologies(paths, queue["case_id"])
    reasons = [json.dumps(r, separators=(",", ":")) for r in queue["reasons"].to_pylist()]
    nodes = pa.table(
        {
            "case_id:ID(Case)": queue["case_id"],
            "account_key": queue["account_key"],
            "split": queue["split"],
            "review_day:date": pc.strftime(pc.cast(review_day, pa.timestamp("s")), "%Y-%m-%d"),
            "window_start:long": window_start,
            "window_end:long": epoch_minutes(queue["review_time"]),
            "rank:long": queue["rank"],
            "priority:double": queue["priority"],
            "within_capacity:boolean": queue["within_capacity"],
            "minutes:double": queue["minutes"],
            "trigger_rules:boolean": queue["trigger_rules"],
            "trigger_model:boolean": queue["trigger_model"],
            "trigger_screening:boolean": queue["trigger_screening"],
            "transactions:long": queue["transactions"],
            "usd_sent:double": queue["usd_sent"],
            "usd_received:double": queue["usd_received"],
            "counterparties:long": queue["counterparties"],
            "rule_alerts:long": pc.cast(queue["rule_alerts"], pa.int64()),
            "model_max:double": queue["model_max"],
            "score_rules:double": queue["score_rules"],
            "score_model:double": queue["score_model"],
            "score_combined:double": queue["score_combined"],
            "explained:boolean": queue["explained"],
            "reasons": pa.array(reasons, pa.string()),
            "label_laundering:boolean": pc.take(labels["is_laundering"], at),
            "label_laundering_transactions:long": pc.cast(
                pc.take(labels["laundering_transactions"], at), pa.int64()
            ),
            "label_laundering_usd:double": pc.take(labels["laundering_usd"], at),
            "label_typologies:string[]": typologies,
        }
    )
    concerns = pa.table(
        {
            ":START_ID(Case)": queue["case_id"],
            ":END_ID(Account)": queue["account_key"],
        }
    )
    hits = cases["rule_hits"]
    flat = pc.list_flatten(hits)
    parent = pc.list_parent_indices(hits)
    alert_ids = pc.struct_field(flat, "alert_id")
    keep = pc.and_(
        pc.fill_null(pc.struct_field(flat, "alert"), False),
        pc.is_in(alert_ids, value_set=known_alerts),
    )
    case_ids = pc.take(cases["case_id"], pc.filter(parent, keep))
    pairs = pa.table({"c": case_ids, "a": pc.filter(alert_ids, keep)})
    pairs = pairs.group_by(["c", "a"]).aggregate([])
    includes = pa.table(
        {
            ":START_ID(Case)": pairs["c"],
            ":END_ID(Alert)": pairs["a"],
        }
    )
    return nodes, concerns, includes, {"prioritisation_run": run}


def alert_table(paths: DatasetPaths) -> pa.Table:
    alerts = _read(paths.alerts_dir)
    metrics = [
        json.dumps(dict(m) if m is not None else {}, separators=(",", ":"))
        for m in alerts["metrics"].to_pylist()
    ]
    return pa.table(
        {
            "alert_id:ID(Alert)": alerts["alert_id"],
            "scenario_id": alerts["scenario_id"],
            "unit": alerts["unit"],
            "severity": alerts["severity"],
            "split": alerts["split"],
            "account_key": alerts["account_key"],
            "transaction_id": alerts["transaction_id"],
            "alert_minute:long": epoch_minutes(alerts["alert_time"]),
            "window_start:long": epoch_minutes(alerts["window_start"]),
            "window_end:long": epoch_minutes(alerts["window_end"]),
            "score_parameter": alerts["score_parameter"],
            "score:double": alerts["score"],
            "metrics": pa.array(metrics, pa.string()),
            "transactions:long": pc.cast(alerts["transactions"], pa.int64()),
            "transaction_ids:string[]": pa.array(
                joined(alerts["transaction_ids"].to_pylist()), pa.string()
            ),
            "source": pa.array(["rules"] * alerts.num_rows),
        }
    )


# Transfers ---------------------------------------------------------------------------------


def _rates(paths: DatasetPaths) -> dict[tuple[str, date], float | None]:
    path = paths.stream_side_dir / "rates.parquet"
    if not path.exists():
        raise GraphExportError(f"{path} not found; run: fincrime stream-prepare")
    table = pq.read_table(path)
    return {
        (c, d): r
        for c, d, r in zip(
            table["currency"].to_pylist(),
            table["transaction_date"].to_pylist(),
            table["usd_per_unit"].to_pylist(),
            strict=True,
        )
    }


def _scores(paths: DatasetPaths) -> tuple[pa.Table, str | None]:
    run = _latest_run(paths.latest_model_file)
    if run is None:
        return pa.table({"transaction_id": pa.array([], pa.string())}), None
    directory = paths.model_run_dir(run) / "scores"
    table = pds.dataset(directory, format="parquet").to_table(
        columns=["transaction_id", "score_main"]
    )
    return table, run


def transfer_rows(
    day: pa.Table,
    cutoffs: dict[str, tuple[int, int]],
    rates: dict[tuple[str, date], float | None],
    scores: pa.Table,
    patterns: pa.Table,
    rule_alerts: pa.Table,
) -> pa.Table:
    """One CSV row per silver transaction of ``day`` (``TRANSFER_COLUMNS``)."""
    minutes = epoch_minutes(day["timestamp"])
    minute_values = minutes.to_numpy(zero_copy_only=False)
    days = pc.cast(day["timestamp"], pa.date32()).to_pylist()
    currencies = day["payment_currency"].to_pylist()
    rate = np.asarray(
        [
            np.nan if (r := rates.get((c, d))) is None else r
            for c, d in zip(currencies, days, strict=True)
        ],
        dtype=np.float64,
    )
    paid = pc.cast(day["amount_paid"], pa.float64()).to_numpy(zero_copy_only=False)
    usd = paid * rate
    ids = day["transaction_id"]
    at = pc.index_in(ids, value_set=scores["transaction_id"])
    score = (
        pc.take(pc.cast(scores["score_main"], pa.float32()), at)
        if scores.num_rows
        else pa.nulls(len(ids), pa.float32())
    )
    in_attempt = pc.index_in(ids, value_set=patterns["transaction_id"])
    alerts_at = pc.index_in(ids, value_set=rule_alerts["transaction_id"])
    return pa.table(
        {
            ":START_ID(Account)": account_keys(day["sender_bank_id"], day["sender_account"]),
            ":END_ID(Account)": account_keys(day["receiver_bank_id"], day["receiver_account"]),
            "transaction_id": ids,
            "minute:long": minutes,
            # The decimals as written in the source: the import parses them to doubles.
            "amount_paid:double": pc.cast(day["amount_paid"], pa.string()),
            "payment_currency": day["payment_currency"],
            "amount_received:double": pc.cast(day["amount_received"], pa.string()),
            "receiving_currency": day["receiving_currency"],
            "payment_format": day["payment_format"],
            "amount_usd:double": pa.array(usd, pa.float64(), mask=np.isnan(usd)),
            "split": pa.array(split_of(minute_values, cutoffs), pa.string()),
            "score:float": score,
            "rule_alerts:string[]": pc.take(rule_alerts["scenarios"], alerts_at),
            "laundering:boolean": day["is_laundering"],
            "attempt_id:long": pc.cast(pc.take(patterns["attempt_id"], in_attempt), pa.int64()),
            "typology": pc.take(patterns["typology"], in_attempt),
        }
    )


def _transaction_alerts(alerts: pa.Table) -> pa.Table:
    """Per transaction with transaction-unit alerts: the scenarios (``;``-joined) and ids."""
    unit = pc.equal(alerts["unit"], "transaction")
    rows = pa.table(
        {
            "transaction_id": pc.filter(alerts["transaction_id"], unit),
            "scenario_id": pc.filter(alerts["scenario_id"], unit),
            "alert_id": pc.filter(alerts["alert_id:ID(Alert)"], unit),
        }
    )
    grouped = rows.group_by("transaction_id").aggregate(
        [("scenario_id", "distinct"), ("alert_id", "list")]
    )
    scenarios = [sorted(v) for v in grouped["scenario_id_distinct"].to_pylist()]
    return pa.table(
        {
            "transaction_id": grouped["transaction_id"],
            "scenarios": pa.array(joined(scenarios), pa.string()),
            "alert_ids": grouped["alert_id_list"],
        }
    )


def _silver_days(paths: DatasetPaths) -> list[str]:
    root = paths.silver("transactions")
    if not root.exists():
        raise GraphExportError(f"{root} not found; run: fincrime ingest")
    days = sorted(p.name.split("=", 1)[1] for p in root.glob("transaction_date=*"))
    return days or [""]


def _day_table(paths: DatasetPaths, day: str) -> pa.Table:
    root = paths.silver("transactions")
    if day:
        table = pq.read_table(root / f"transaction_date={day}")
    else:
        table = pds.dataset(root, format="parquet").to_table()
    return table.sort_by([("timestamp", "ascending"), ("transaction_id", "ascending")])


# The export --------------------------------------------------------------------------------


def import_arguments(dataset: str, files: dict[str, Any], *, max_off_heap: str = "6G") -> str:
    """The argument file of ``neo4j-admin database import full`` (one option a line).

    The file options come first: ``--nodes`` and ``--relationships`` take any number of
    values, and the database name that follows the argument file would be read as one more
    file if they came last.
    """
    base = f"{CONTAINER_IMPORT_DIR}/{dataset}"
    lines = [f"--nodes={label}={base}/{name}" for label, name in NODE_FILES.items()]
    lines += [f"--relationships={kind}={base}/{name}" for kind, name in RELATIONSHIP_FILES.items()]
    parts = ",".join(f"{base}/{TRANSFER_DIR}/{p}" for p in files["transfer_parts"])
    lines.append(f"--relationships=TRANSFER={base}/{TRANSFER_HEADER},{parts}")
    lines += [
        "--id-type=string",
        f"--array-delimiter={ARRAY_DELIMITER}",
        f"--max-off-heap-memory={max_off_heap}",
        f"--report-file={base}/import.report",
        "--overwrite-destination=true",
    ]
    return "\n".join(lines) + "\n"


def export_graph(paths: DatasetPaths, out_dir: Path | None = None) -> dict[str, Any]:
    """Write the bulk files of the dataset's graph and ``gold/graph/export.json``."""
    out = out_dir or paths.graph_import_dir
    started = time.perf_counter()
    timings: dict[str, float] = {}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts: dict[str, int] = {}
    sizes: dict[str, int] = {}

    def emit(name: str, table: pa.Table, key: str) -> None:
        sizes[name] = write_csv(table, out / name)
        counts[key] = table.num_rows

    t = time.perf_counter()
    accounts, account_facts = account_nodes(paths)
    emit(NODE_FILES["Account"], accounts, "Account")
    emit(NODE_FILES["Entity"], entity_nodes(paths), "Entity")
    emit(NODE_FILES["Bank"], bank_nodes(paths), "Bank")
    holds, held_at = holder_relationships(accounts)
    emit(RELATIONSHIP_FILES["HOLDS"], holds, "HOLDS")
    emit(RELATIONSHIP_FILES["HELD_AT"], held_at, "HELD_AT")
    attempts, involves = attempt_tables(paths)
    emit(NODE_FILES["Attempt"], attempts, "Attempt")
    emit(RELATIONSHIP_FILES["INVOLVES"], involves, "INVOLVES")
    alerts = alert_table(paths)
    emit(NODE_FILES["Alert"], alerts, "Alert")
    cases, concerns, includes, case_facts = case_tables(paths, alerts["alert_id:ID(Alert)"])
    emit(NODE_FILES["Case"], cases, "Case")
    emit(RELATIONSHIP_FILES["CONCERNS"], concerns, "CONCERNS")
    emit(RELATIONSHIP_FILES["INCLUDES"], includes, "INCLUDES")
    timings["nodes_s"] = round(time.perf_counter() - t, 1)

    t = time.perf_counter()
    cutoffs = _cutoffs(paths)
    rates = _rates(paths)
    scores, model_run = _scores(paths)
    patterns = _read(paths.silver("pattern_transactions"))
    tx_alerts = _transaction_alerts(alerts)
    timings["lookups_s"] = round(time.perf_counter() - t, 1)

    t = time.perf_counter()
    header = pa.table({c: pa.array([], pa.string()) for c in TRANSFER_COLUMNS})
    write_csv(header, out / TRANSFER_HEADER)
    raised_start: list[pa.Array] = []
    raised_end: list[pa.Array] = []
    parts: list[str] = []
    transfers = laundering = scored = 0
    for day in _silver_days(paths):
        table = _day_table(paths, day)
        rows = transfer_rows(table, cutoffs, rates, scores, patterns, tx_alerts)
        name = f"{day or 'all'}.csv"
        sizes[f"{TRANSFER_DIR}/{name}"] = write_csv(rows, out / TRANSFER_DIR / name, header=False)
        parts.append(name)
        transfers += rows.num_rows
        laundering += pc.sum(pc.cast(rows["laundering:boolean"], pa.int64())).as_py() or 0
        scored += rows.num_rows - rows["score:float"].null_count
        # Transaction alerts are raised on both ends of their transfer.
        at = pc.index_in(tx_alerts["transaction_id"], value_set=rows["transaction_id"])
        found = pc.is_valid(at)
        if pc.any(found).as_py():
            ids = pc.filter(tx_alerts["alert_ids"], found)
            where = pc.filter(at, found)
            for end in (":START_ID(Account)", ":END_ID(Account)"):
                keys = pc.take(rows[end], where)
                raised_start.append(pc.list_flatten(ids))
                raised_end.append(pc.take(keys, pc.list_parent_indices(ids)))
        log.info("transfers of %s: %d rows", day or "all", rows.num_rows)
    timings["transfers_s"] = round(time.perf_counter() - t, 1)

    account_alerts = pc.equal(alerts["unit"], "account")
    raised_start.append(pc.filter(alerts["alert_id:ID(Alert)"], account_alerts))
    raised_end.append(pc.filter(alerts["account_key"], account_alerts))
    starts = pa.chunked_array(raised_start, pa.string()).combine_chunks()
    ends = pa.chunked_array(raised_end, pa.string()).combine_chunks()
    raised = pa.table({"a": starts, "k": ends}).group_by(["a", "k"]).aggregate([])
    emit(
        RELATIONSHIP_FILES["RAISED_ON"],
        pa.table(
            {
                ":START_ID(Alert)": raised["a"],
                ":END_ID(Account)": raised["k"],
            }
        ),
        "RAISED_ON",
    )
    counts["TRANSFER"] = transfers
    files = {"transfer_parts": parts}
    (out / "import.args").write_text(
        import_arguments(paths.dataset, files), encoding="utf-8", newline="\n"
    )
    timings["total_s"] = round(time.perf_counter() - started, 1)
    document = {
        "dataset": paths.dataset,
        "database": paths.graph_database,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "directory": str(out),
        "counts": counts,
        "transfers": {"laundering": laundering, "scored": scored, "days": len(parts)},
        "csv_bytes": sum(sizes.values()),
        "csv_files": len(sizes) + 1,
        "sources": {"model_run": model_run, **case_facts, **account_facts},
        "timings_s": timings,
    }
    paths.graph_dir.mkdir(parents=True, exist_ok=True)
    (paths.graph_dir / "export.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return document
