"""Batch against streaming: the same features and scores for every replayed transaction.

``fincrime stream-parity --dataset <name> --run <run>`` joins a streaming run's parts
(``gold/stream/runs/<run>/scores``) with the batch feature table (``gold/features``) and the
champion's batch scores (``gold/model/<run>/scores``) by transaction id, and writes
``parity.json`` into the run's directory:

* per feature: rows compared, exact matches (bit for bit in float32, NaN equal to NaN), values
  within ``RTOL`` and ``ATOL`` of each other, values beyond them, NaN on one side only, the
  largest absolute and relative difference;
* for the US-dollar window sums and ratios beyond the tolerance, both sides against the exact
  value: the window's transfers summed again from silver with ``math.fsum``, so that a
  difference is attributed to the side that rounded (up to ``EXACT_CHECKS`` cases);
* the scores: largest difference, and per operating point the transactions on different sides
  of its threshold;
* the alerts: the run's model alerts against the batch scores at the run's threshold, and its
  rule hits against the batch rules engine's transaction alerts (``gold/alerts``).

Transactions of the topic that the batch table lacks, or the reverse, are counted too: every
replayed transaction must be in both.
"""

import json
import math
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.stream_state import FeatureSpec

RTOL = 1e-5
ATOL = 1e-6
EXACT_CHECKS = 2000
CHUNK = 24
_EPOCH = datetime(1970, 1, 1)


class ParityError(RuntimeError):
    """The run or the batch tables cannot be compared."""


def compare(stream: np.ndarray, batch: np.ndarray) -> dict[str, Any]:
    """Agreement of two float32 columns aligned row by row."""
    s = np.asarray(stream, dtype=np.float32)
    b = np.asarray(batch, dtype=np.float32)
    s_nan, b_nan = np.isnan(s), np.isnan(b)
    both = s_nan & b_nan
    one = s_nan ^ b_nan
    exact = (s == b) | both
    valued = ~s_nan & ~b_nan
    diff = np.zeros(len(s), dtype=np.float64)
    diff[valued] = np.abs(s[valued].astype(np.float64) - b[valued].astype(np.float64))
    scale = np.abs(b.astype(np.float64))
    within = exact | (valued & (diff <= ATOL + RTOL * scale))
    rel = np.zeros(len(s))
    nonzero = valued & (scale > 0)
    rel[nonzero] = diff[nonzero] / scale[nonzero]
    return {
        "rows": len(s),
        "exact": int(exact.sum()),
        "within_tolerance": int(within.sum()),
        "beyond_tolerance": int((~within & ~one).sum()),
        "nan_one_side": int(one.sum()),
        "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
        "max_rel_diff": float(rel.max()) if len(rel) else 0.0,
        "_beyond": np.nonzero(~within)[0],
    }


def _stream_table(run_dir: Path, columns: list[str]) -> pa.Table:
    parts = sorted((run_dir / "scores").glob("part-*.parquet"))
    if not parts:
        raise ParityError(f"no scored parts in {run_dir / 'scores'}")
    return pa.concat_tables(pq.read_table(p, columns=columns) for p in parts)


def _batch_dataset(paths: DatasetPaths) -> pds.Dataset:
    return pds.dataset(paths.features_table, format="parquet", partitioning="hive")


def _window_of(name: str, windows: dict[str, int]) -> tuple[str, str, int] | None:
    """(end, quantity, minutes) of a history feature on US dollars, else None."""
    end, _, rest = name.partition("_")
    for quantity in ("out_usd", "in_usd", "pass_ratio"):
        for label, length in windows.items():
            if rest == f"{quantity}_{label}":
                return end, quantity, length
    return None


def exact_sums(
    paths: DatasetPaths, cases: list[tuple[str, int, str, int]]
) -> dict[tuple[str, int, int], tuple[float, float]]:
    """Exact (outgoing, incoming) US dollars of accounts over windows, from silver.

    ``cases`` holds ``(account key, minute, ..., window minutes)``; the result maps
    ``(account, minute, window)`` to the sums over the account's non-self transfers with
    ``minute - window <= u < minute``, each summed with ``math.fsum``.
    """
    if not cases:
        return {}
    accounts = {c[0] for c in cases}
    first = min(c[1] - c[3] for c in cases)
    last = max(c[1] for c in cases)
    low = _EPOCH + timedelta(minutes=first)
    high = _EPOCH + timedelta(minutes=last)
    rates = pq.read_table(paths.stream_side_dir / "rates.parquet").to_pylist()
    rate = {(r["currency"], r["transaction_date"]): r["usd_per_unit"] for r in rates}
    dataset = pds.dataset(paths.silver("transactions"), format="parquet", partitioning="hive")
    table = dataset.to_table(
        columns=[
            "timestamp",
            "sender_bank_id",
            "sender_account",
            "receiver_bank_id",
            "receiver_account",
            "amount_paid",
            "payment_currency",
        ],
        filter=(pc.field("timestamp") >= pa.scalar(low, pa.timestamp("ns")))
        & (pc.field("timestamp") < pa.scalar(high, pa.timestamp("ns"))),
    )
    sender = pc.binary_join_element_wise(
        pc.cast(table.column("sender_bank_id"), pa.string()), table.column("sender_account"), ":"
    )
    receiver = pc.binary_join_element_wise(
        pc.cast(table.column("receiver_bank_id"), pa.string()),
        table.column("receiver_account"),
        ":",
    )
    keys = pa.array(sorted(accounts))
    keep = pc.or_(pc.is_in(sender, keys), pc.is_in(receiver, keys))
    rows = pa.table(
        {
            "sender": sender,
            "receiver": receiver,
            "minute": pc.divide(pc.cast(table.column("timestamp"), pa.int64()), 60_000_000_000),
            "amount": pc.cast(table.column("amount_paid"), pa.string()),
            "currency": table.column("payment_currency"),
        }
    ).filter(keep)
    by_account: dict[str, list[tuple[int, bool, float]]] = defaultdict(list)
    for r in rows.to_pylist():
        if r["sender"] == r["receiver"]:
            continue
        day = (_EPOCH + timedelta(minutes=r["minute"])).date()
        usd_rate = rate.get((r["currency"], day))
        usd = 0.0 if usd_rate is None else float(r["amount"]) * usd_rate
        if r["sender"] in accounts:
            by_account[r["sender"]].append((r["minute"], True, usd))
        if r["receiver"] in accounts:
            by_account[r["receiver"]].append((r["minute"], False, usd))
    out = {}
    for account, minute, _, window in cases:
        events = by_account.get(account, [])
        sent = [u for m, o, u in events if o and minute - window <= m < minute]
        got = [u for m, o, u in events if not o and minute - window <= m < minute]
        out[(account, minute, window)] = (math.fsum(sent), math.fsum(got))
    return out


def run_parity(paths: DatasetPaths, run: str) -> dict[str, Any]:
    started = time.perf_counter()
    run_dir = paths.stream_run_dir(run)
    run_file = run_dir / "run.json"
    if not run_file.exists():
        raise ParityError(f"{run_file} not found; run: fincrime stream-score --run {run}")
    document = json.loads(run_file.read_text(encoding="utf-8"))
    spec = FeatureSpec.read(paths.features_file)
    names = list(spec.names)
    first_part = sorted((run_dir / "scores").glob("part-*.parquet"))
    if not first_part:
        raise ParityError(f"no scored parts in {run_dir / 'scores'}")
    has_features = names[0] in pq.read_schema(first_part[0]).names

    keys = _stream_table(run_dir, ["offset", "transaction_id", "minute", "sender", "receiver"])
    stream_ids = keys.column("transaction_id").to_pandas()
    duplicates = int(stream_ids.duplicated().sum())
    if duplicates:
        raise ParityError(f"{duplicates} transactions scored twice in run {run}")
    minutes = keys.column("minute").to_numpy()
    low = _EPOCH + timedelta(minutes=int(minutes.min()))
    high = _EPOCH + timedelta(minutes=int(minutes.max()) + 1)
    in_range = (pc.field("timestamp") >= pa.scalar(low, pa.timestamp("ns"))) & (
        pc.field("timestamp") < pa.scalar(high, pa.timestamp("ns"))
    )
    batch = _batch_dataset(paths)
    batch_ids = batch.to_table(columns=["transaction_id"], filter=in_range).column("transaction_id")
    index = pd.Index(batch_ids.to_pandas())
    position = index.get_indexer(stream_ids)
    missing_in_batch = int((position < 0).sum())
    missing_in_stream = len(index) - int((position >= 0).sum())
    if missing_in_batch:
        raise ParityError(f"{missing_in_batch} streamed transactions are not in the batch table")

    # Scores.
    model_run = document["champion"]["run"]
    score_dir = paths.model_run_dir(model_run) / "scores"
    tables = [
        pq.read_table(p, columns=["transaction_id", "score_main"])
        for p in sorted(score_dir.glob("*.parquet"))
    ]
    batch_scores = pa.concat_tables(tables)
    score_index = pd.Index(batch_scores.column("transaction_id").to_pandas())
    score_pos = score_index.get_indexer(stream_ids)
    if (score_pos < 0).any():
        raise ParityError(f"{int((score_pos < 0).sum())} streamed transactions have no batch score")
    b_score64 = batch_scores.column("score_main").to_numpy().astype(np.float64)[score_pos]
    s_score64 = _stream_table(run_dir, ["score"]).column("score").to_numpy().astype(np.float64)
    b_score, s_score = b_score64.astype(np.float32), s_score64.astype(np.float32)
    score_diff = np.abs(s_score.astype(np.float64) - b_score.astype(np.float64))
    metrics = json.loads((paths.model_run_dir(model_run) / "metrics.json").read_text("utf-8"))
    flips = {}
    for point in metrics["operating_points"]["main"]:
        threshold = point["threshold"]
        flips[point["name"]] = {
            "threshold": threshold,
            "batch_flagged": int((b_score >= threshold).sum()),
            "stream_flagged": int((s_score >= threshold).sum()),
            "different_side": int(((b_score >= threshold) != (s_score >= threshold)).sum()),
        }
    scores = {
        "rows": len(s_score),
        "exact": int((s_score == b_score).sum()),
        "exact_float64": int((s_score64 == b_score64).sum()),
        "max_abs_diff": float(score_diff.max()),
        "beyond_1e-6": int((score_diff > 1e-6).sum()),
        "operating_points": flips,
    }

    moved = np.argsort(-score_diff)[: int((score_diff > 1e-6).sum())][:20]
    moved_features: dict[int, list[dict[str, Any]]] = {int(i): [] for i in moved}
    features: dict[str, Any] = {}
    exact_cases: list[tuple[int, str]] = []
    if has_features:
        for k in range(0, len(names), CHUNK):
            chunk = names[k : k + CHUNK]
            s_table = _stream_table(run_dir, chunk)
            b_table = batch.to_table(columns=chunk, filter=in_range)
            for name in chunk:
                s = s_table.column(name).to_numpy(zero_copy_only=False)
                b = b_table.column(name).to_numpy(zero_copy_only=False).astype(np.float32)[position]
                result = compare(s, b)
                beyond = result.pop("_beyond")
                if len(beyond) and _window_of(name, spec.windows) is not None:
                    exact_cases += [(int(i), name) for i in beyond]
                differs = [
                    i
                    for i in moved_features
                    if not (s[i] == b[i] or (np.isnan(s[i]) and np.isnan(b[i])))
                ]
                for i in differs:
                    moved_features[i].append(
                        {"feature": name, "stream": float(s[i]), "batch": float(b[i])}
                    )
                    if _window_of(name, spec.windows) is not None and i not in beyond:
                        exact_cases.append((i, name))
                result["examples"] = [
                    {"row": int(i), "stream": float(s[i]), "batch": float(b[i])} for i in beyond[:5]
                ]
                result["_values"] = (s, b) if len(beyond) or differs else None
                features[name] = result

    # Who is exact where the US-dollar sums differ.
    checked = []
    if exact_cases:
        cases = exact_cases[:EXACT_CHECKS]
        senders = keys.column("sender").to_pylist()
        receivers = keys.column("receiver").to_pylist()
        wanted = []
        for row, name in cases:
            end, _, window = _window_of(name, spec.windows)
            account = senders[row] if end == "s" else receivers[row]
            wanted.append((account, int(minutes[row]), name, window))
        sums = exact_sums(paths, wanted)
        for (row, name), (account, minute, _, window) in zip(cases, wanted, strict=True):
            out_usd, in_usd = sums[(account, minute, window)]
            quantity = _window_of(name, spec.windows)[1]
            if quantity == "out_usd":
                truth = out_usd
            elif quantity == "in_usd":
                truth = in_usd
            else:
                truth = out_usd / in_usd if in_usd > 0 else float("nan")
            s, b = features[name]["_values"]
            exact32 = np.float32(truth)
            checked.append(
                {
                    "feature": name,
                    "row": row,
                    "stream_is_exact": bool(s[row] == exact32),
                    "batch_is_exact": bool(b[row] == exact32),
                    "stream_rel_error": float(abs(s[row] - truth) / abs(truth)) if truth else 0.0,
                    "batch_rel_error": float(abs(b[row] - truth) / abs(truth)) if truth else 0.0,
                }
            )
    for result in features.values():
        result.pop("_values", None)

    # The scores that moved, the features that moved them, and which side is exact there.
    exact_by_row = {(c["row"], c["feature"]): c for c in checked}
    scores["moved"] = [
        {
            "score_diff": float(score_diff[i]),
            "stream_score": float(s_score[i]),
            "batch_score": float(b_score[i]),
            "features": [
                {
                    **f,
                    "stream_is_exact": exact_by_row.get((i, f["feature"]), {}).get(
                        "stream_is_exact"
                    ),
                }
                for f in moved_features[i]
            ],
        }
        for i in moved_features
    ]
    for c in checked:
        c.pop("row")
    alerts = _alert_parity(paths, run_dir, document, stream_ids, b_score, low, high)
    beyond = {n: r["beyond_tolerance"] + r["nan_one_side"] for n, r in features.items()}
    mismatched = {n: v for n, v in beyond.items() if v}
    summary = {
        "transactions": len(stream_ids),
        "batch_transactions_in_range": len(index),
        "missing_in_stream": missing_in_stream,
        "features_compared": len(features),
        "features_all_exact": sum(r["exact"] == r["rows"] for r in features.values()),
        "features_with_values_beyond_tolerance": len(mismatched),
        "values_compared": int(sum(r["rows"] for r in features.values())),
        "values_exact": int(sum(r["exact"] for r in features.values())),
        "values_beyond_tolerance": int(sum(beyond.values())),
        "exact_sum_checks": len(checked),
        "exact_sum_checks_stream_exact": sum(c["stream_is_exact"] for c in checked),
        "exact_sum_checks_batch_exact": sum(c["batch_is_exact"] for c in checked),
        "score_max_abs_diff": scores["max_abs_diff"],
        "score_exact": scores["exact"],
        "decision_flips": {k: v["different_side"] for k, v in flips.items()},
    }
    result = {
        "dataset": paths.dataset,
        "run": run,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tolerance": {"rtol": RTOL, "atol": ATOL},
        "range": {"from": low.isoformat(), "to_exclusive": high.isoformat()},
        "summary": summary,
        "mismatched_features": mismatched,
        "features": features,
        "exact_sum_checks": checked,
        "scores": scores,
        "alerts": alerts,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (run_dir / "parity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _alert_parity(
    paths: DatasetPaths,
    run_dir: Path,
    document: dict[str, Any],
    stream_ids: pd.Series,
    batch_score: np.ndarray,
    low: datetime,
    high: datetime,
) -> dict[str, Any]:
    parts = sorted((run_dir / "alerts").glob("part-*.parquet"))
    alerts = (
        pa.concat_tables(pq.read_table(p) for p in parts).to_pandas()
        if parts
        else pd.DataFrame(columns=["transaction_id", "model", "rules"])
    )
    threshold = document["champion"]["threshold"]
    batch_model = set(stream_ids[batch_score >= threshold])
    stream_model = set(alerts.loc[alerts["model"].astype(bool), "transaction_id"])
    out: dict[str, Any] = {
        "model": {
            "operating_point": document["champion"]["operating_point"],
            "stream": len(stream_model),
            "batch": len(batch_model),
            "both": len(stream_model & batch_model),
        },
        "rules": {},
    }
    stream_rules: dict[str, set[str]] = defaultdict(set)
    for tid, rules in zip(alerts["transaction_id"], alerts["rules"], strict=True):
        for rule in list(rules):
            stream_rules[rule].add(tid)
    if paths.alerts_dir.exists():
        table = pds.dataset(paths.alerts_dir, format="parquet", partitioning="hive").to_table(
            columns=["transaction_id", "scenario_id", "alert_time"],
            filter=(pc.field("unit") == "transaction")
            & (pc.field("alert_time") >= pa.scalar(low, pa.timestamp("ns")))
            & (pc.field("alert_time") < pa.scalar(high, pa.timestamp("ns"))),
        )
        replayed = set(stream_ids)
        batch_rules: dict[str, set[str]] = defaultdict(set)
        for tid, scenario in zip(
            table.column("transaction_id").to_pylist(),
            table.column("scenario_id").to_pylist(),
            strict=True,
        ):
            if tid in replayed:
                batch_rules[scenario].add(tid)
        for scenario in sorted(set(batch_rules) | set(stream_rules)):
            s, b = stream_rules.get(scenario, set()), batch_rules.get(scenario, set())
            out["rules"][scenario] = {"stream": len(s), "batch": len(b), "both": len(s & b)}
    return out
