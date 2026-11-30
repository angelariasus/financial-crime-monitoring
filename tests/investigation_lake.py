"""A made-up lake for the investigation graph, the service, the bundle and the desk.

Everything is invented: banks 10, 20 and 30, accounts such as ``10:0000A0001``, a cycle of
three transfers and a fan-out of three on the test split, a high-degree account that pays and
is paid by everyone, a few rule alerts and cases. Only the layout of the tables follows the
lake (``fincrime.graph_export`` reads it with pyarrow; no Spark is needed).
"""

import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths

DAY0 = datetime(2030, 1, 1)
CUTOFFS = {
    "dataset": "HI-Small",
    "tail_policy": "separate",
    "boundary": "timestamp",
    "fractions": [0.6, 0.2, 0.2],
    "start": "2030-01-01T00:00:00",
    "validation_start": "2030-01-02T12:00:00",
    "test_start": "2030-01-03T12:00:00",
    "test_end": "2030-01-05T00:00:00",
    "tail_end": "2030-01-06T00:00:00",
    "window_end": "2030-01-05T00:00:00",
}
HUB = "30:0000C0001"


def key(bank: int, n: int) -> str:
    letter = {10: "A", 20: "B", 30: "C"}[bank]
    return f"{bank}:0000{letter}{n:04d}"


ACCOUNTS = [key(10, n) for n in range(1, 7)] + [key(20, n) for n in range(1, 5)] + [HUB]


def _tx(
    n: int,
    when: datetime,
    sender: str,
    receiver: str,
    amount: str,
    *,
    fmt="ACH",
    currency="US Dollar",
    laundering=False,
) -> dict:
    sb, sa = sender.split(":")
    rb, ra = receiver.split(":")
    return {
        "transaction_id": f"{n:024x}",
        "timestamp": when,
        "sender_bank_id": int(sb),
        "sender_account": sa,
        "receiver_bank_id": int(rb),
        "receiver_account": ra,
        "amount_paid": Decimal(amount),
        "payment_currency": currency,
        "amount_received": Decimal(amount),
        "receiving_currency": currency,
        "payment_format": fmt,
        "is_laundering": laundering,
        "transaction_date": when.date().isoformat(),
    }


def transactions() -> list[dict]:
    a = [key(10, n) for n in range(1, 7)]
    b = [key(20, n) for n in range(1, 5)]
    rows = []
    n = 1
    # Background activity every day, and the hub paying and being paid by everyone.
    for d in range(5):
        day = DAY0 + timedelta(days=d)
        for i, account in enumerate(a + b):
            other = (a + b)[(i + 1 + d) % len(a + b)]
            rows.append(_tx(n, day + timedelta(hours=9, minutes=i), account, other, "120.50"))
            n += 1
            rows.append(
                _tx(n, day + timedelta(hours=10, minutes=i), HUB, account, "75.00", fmt="Cheque")
            )
            n += 1
    test_day = DAY0 + timedelta(days=3)  # 2030-01-04, in the test split
    # A cycle a1 -> a2 -> a3 -> a1, in time order, and a self-transfer of a1.
    rows.append(_tx(n, test_day + timedelta(hours=13), a[0], a[1], "9000.00", laundering=True))
    rows.append(_tx(n + 1, test_day + timedelta(hours=14), a[1], a[2], "8900.00", laundering=True))
    rows.append(_tx(n + 2, test_day + timedelta(hours=15), a[2], a[0], "8800.00", laundering=True))
    rows.append(
        _tx(n + 3, test_day + timedelta(hours=16), a[0], a[0], "500.00", fmt="Reinvestment")
    )
    n += 4
    # A fan-out from a4 to b1, b2, b3, in euros.
    for j in range(3):
        rows.append(
            _tx(
                n,
                test_day + timedelta(hours=17, minutes=j),
                a[3],
                b[j],
                "3000.00",
                currency="Euro",
                laundering=True,
            )
        )
        n += 1
    # b1 and b2 pay each other (a transfer among the fan-out's counterparties).
    rows.append(_tx(n, test_day + timedelta(hours=18), b[0], b[1], "1000.00"))
    n += 1
    # The tail: one more transfer.
    rows.append(_tx(n, DAY0 + timedelta(days=4, hours=8), a[4], a[5], "250.00"))
    return rows


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


SILVER_SCHEMA = pa.schema(
    [
        ("transaction_id", pa.string()),
        ("timestamp", pa.timestamp("ns")),
        ("sender_bank_id", pa.int32()),
        ("sender_account", pa.string()),
        ("receiver_bank_id", pa.int32()),
        ("receiver_account", pa.string()),
        ("amount_paid", pa.decimal128(22, 6)),
        ("payment_currency", pa.string()),
        ("amount_received", pa.decimal128(22, 6)),
        ("receiving_currency", pa.string()),
        ("payment_format", pa.string()),
        ("is_laundering", pa.bool_()),
    ]
)


def split_of(moment: datetime) -> str | None:
    for name, low, high in (
        ("train", "start", "validation_start"),
        ("validation", "validation_start", "test_start"),
        ("test", "test_start", "test_end"),
        ("tail", "test_end", "tail_end"),
    ):
        if datetime.fromisoformat(CUTOFFS[low]) <= moment < datetime.fromisoformat(CUTOFFS[high]):
            return name
    return None


def made_up_lake(root: Path) -> DatasetPaths:
    """Write the made-up lake under ``root`` (a data directory); its paths."""
    paths = DatasetPaths(root, "HI-Small")
    rows = transactions()
    by_day: dict[str, list[dict]] = {}
    for r in rows:
        by_day.setdefault(r["transaction_date"], []).append(r)
    for day, day_rows in by_day.items():
        table = pa.Table.from_pylist(
            [{k: v for k, v in r.items() if k != "transaction_date"} for r in day_rows],
            schema=SILVER_SCHEMA,
        )
        _write(table, paths.silver("transactions") / f"transaction_date={day}" / "part-0.parquet")
    _write(
        pa.table(
            {
                "bank_id": pa.array([int(k.split(":")[0]) for k in ACCOUNTS], pa.int32()),
                "account": [k.split(":")[1] for k in ACCOUNTS],
                "entity_id": [f"E{i % 6:03d}" for i in range(len(ACCOUNTS))],
            }
        ),
        paths.silver("accounts") / "part-0.parquet",
    )
    _write(
        pa.table(
            {
                "bank_id": pa.array([10, 20, 30], pa.int32()),
                "bank_name": ["Made-up Bank #1", "Made-up Bank #2", "Made-up Crypto #3"],
                "bank_country": ["Atlantis", None, None],
                "is_crypto_bank": [False, False, True],
            }
        ),
        paths.silver("banks") / "part-0.parquet",
    )
    _write(
        pa.table(
            {
                "entity_id": [f"E{i:03d}" for i in range(6)],
                "entity_name": [f"Corporation #{i}" for i in range(6)],
                "entity_type": ["Corporation"] * 3 + ["Individual"] * 3,
            }
        ),
        paths.silver("entities") / "part-0.parquet",
    )
    laundering = [r for r in rows if r["is_laundering"]]
    attempt_of = {
        r["transaction_id"]: (1 if r["payment_currency"] == "US Dollar" else 2) for r in laundering
    }
    typology = {1: "CYCLE", 2: "FAN-OUT"}
    _write(
        pa.Table.from_pylist(
            [
                {
                    "attempt_id": attempt_of[r["transaction_id"]],
                    "typology": typology[attempt_of[r["transaction_id"]]],
                    "detail": "Max 3 hops"
                    if attempt_of[r["transaction_id"]] == 1
                    else "Max 3-degree Fan-Out",
                    "position": i,
                    **{k: v for k, v in r.items() if k != "transaction_date"},
                }
                for i, r in enumerate(laundering)
            ],
            schema=pa.schema(
                [
                    ("attempt_id", pa.int32()),
                    ("typology", pa.string()),
                    ("detail", pa.string()),
                    ("position", pa.int32()),
                    *SILVER_SCHEMA,
                ]
            ),
        ),
        paths.silver("laundering_patterns") / "part-0.parquet",
    )
    _write(
        pa.table(
            {
                "transaction_id": [r["transaction_id"] for r in laundering],
                "attempt_id": pa.array(
                    [attempt_of[r["transaction_id"]] for r in laundering], pa.int32()
                ),
                "typology": [typology[attempt_of[r["transaction_id"]]] for r in laundering],
            }
        ),
        paths.silver("pattern_transactions") / "part-0.parquet",
    )
    paths.splits_file.parent.mkdir(parents=True, exist_ok=True)
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS}), encoding="utf-8")
    # The streaming side tables the export reads: rates and the high-degree segment.
    days = [date(2030, 1, d) for d in range(1, 7)]
    _write(
        pa.table(
            {
                "currency": ["US Dollar"] * len(days) + ["Euro"] * len(days),
                "transaction_date": pa.array(days + days, pa.date32()),
                "usd_per_unit": [1.0] * len(days) + [1.1] * len(days),
            }
        ),
        paths.stream_side_dir / "rates.parquet",
    )
    _write(pa.table({"account_key": [HUB]}), paths.stream_side_dir / "hubs.parquet")
    # The champion's scores on validation, test and tail.
    scored = [r for r in rows if split_of(r["timestamp"]) in ("validation", "test", "tail")]
    run = "made-up-model"
    _write(
        pa.table(
            {
                "transaction_id": [r["transaction_id"] for r in scored],
                "split": [split_of(r["timestamp"]) for r in scored],
                "score_main": pa.array(
                    [0.97 if r["is_laundering"] else 0.0001 for r in scored], pa.float32()
                ),
            }
        ),
        paths.model_run_dir(run) / "scores" / "all.parquet",
    )
    (paths.model_run_dir(run) / "metrics.json").write_text(
        json.dumps(
            {
                "operating_points": {"main": [{"name": "budget_100", "threshold": 0.5}]},
                "results": {
                    "main": {
                        "test": {
                            "transactions": len(scored),
                            "laundering": 6,
                            "pr_auc": 0.9,
                            "roc_auc": 0.99,
                            "points": {
                                "best_f1": {
                                    "threshold": 0.5,
                                    "precision": 1.0,
                                    "recall": 1.0,
                                    "f1": 1.0,
                                }
                            },
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    paths.latest_model_file.write_text(json.dumps({"run": run}), encoding="utf-8")
    _alerts_and_cases(paths, rows)
    return paths


def _alerts_and_cases(paths: DatasetPaths, rows: list[dict]) -> None:
    a = [key(10, n) for n in range(1, 7)]
    b = [key(20, n) for n in range(1, 5)]
    test_day = DAY0 + timedelta(days=3)
    fan = [r["transaction_id"] for r in rows if r["payment_currency"] == "Euro"]
    cycle_first = next(r for r in rows if r["is_laundering"] and r["payment_currency"] != "Euro")
    alerts = pa.table(
        {
            "alert_id": ["al-fan", "al-tx", "al-old"],
            "unit": ["account", "transaction", "account"],
            "severity": ["medium", "low", "low"],
            "account_key": [a[3], None, b[3]],
            "transaction_id": [None, cycle_first["transaction_id"], None],
            "window_start": pa.array(
                [test_day, cycle_first["timestamp"], DAY0 + timedelta(days=1)], pa.timestamp("ns")
            ),
            "window_end": pa.array(
                [
                    test_day + timedelta(days=1),
                    cycle_first["timestamp"] + timedelta(minutes=1),
                    DAY0 + timedelta(days=2),
                ],
                pa.timestamp("ns"),
            ),
            "alert_time": pa.array(
                [
                    test_day + timedelta(hours=23),
                    cycle_first["timestamp"],
                    DAY0 + timedelta(days=1, hours=23),
                ],
                pa.timestamp("ns"),
            ),
            "score_parameter": ["min_counterparties", "min_amount_usd", "min_transfers"],
            "score": [3.0, 9000.0, 2.0],
            "metrics": pa.array(
                [[("counterparties", 3.0)], [("amount_usd", 9000.0)], [("transfers", 2.0)]],
                pa.map_(pa.string(), pa.float64()),
            ),
            "transactions": pa.array([3, 1, 2], pa.int32()),
            "transaction_ids": [fan, [cycle_first["transaction_id"]], []],
            "split": ["test", "test", "train"],
            "scenario_id": ["fan_out", "ach_cross_bank_large", "structuring"],
        }
    )
    _write(alerts, paths.alerts_dir / "part-0.parquet")
    review = pa.array([test_day.date()] * 3 + [date(2030, 1, 3)], pa.date32())
    review_time = pa.array(
        [test_day + timedelta(days=1)] * 3 + [datetime(2030, 1, 3, 12)], pa.timestamp("ns")
    )
    case_ids = ["case-a1", "case-a4", "case-b4", "case-val"]
    subjects = [a[0], a[3], b[3], a[1]]
    reasons_type = pa.list_(
        pa.struct(
            [
                ("kind", pa.string()),
                ("code", pa.string()),
                ("text", pa.string()),
                ("value", pa.float64()),
                ("contribution", pa.float64()),
                ("transaction_id", pa.string()),
            ]
        )
    )
    reasons = [
        [
            {
                "kind": "priority",
                "code": "model_max",
                "text": "highest LightGBM score (+3.0)",
                "value": None,
                "contribution": 3.0,
                "transaction_id": None,
            },
            {
                "kind": "model",
                "code": "score",
                "text": f"Transaction {cycle_first['transaction_id'][:12]} ($9,000 sent to"
                f" {a[1]}) scored 0.970",
                "value": 0.97,
                "contribution": None,
                "transaction_id": cycle_first["transaction_id"],
            },
        ],
        [
            {
                "kind": "rule",
                "code": "fan_out",
                "text": "Fan-out to many counterparties: 3",
                "value": 3.0,
                "contribution": None,
                "transaction_id": None,
            }
        ],
        [],
        [],
    ]
    queue = pa.table(
        {
            "case_id": case_ids,
            "split": ["test", "test", "test", "validation"],
            "account_key": subjects,
            "review_day": review,
            "review_time": review_time,
            "rank": pa.array([1, 2, 3, 1], pa.int64()),
            "priority": [0.99, 0.8, 0.2, 0.5],
            "within_capacity": [True, True, False, True],
            "minutes": [21.0, 22.5, 18.0, 16.5],
            "trigger_rules": [True, True, True, False],
            "trigger_model": [True, True, False, True],
            "trigger_screening": [False, False, False, False],
            "transactions": pa.array([5, 4, 2, 1], pa.int64()),
            "usd_sent": [9620.5, 10020.5, 120.5, 120.5],
            "usd_received": [8875.0, 75.0, 75.0, 75.0],
            "counterparties": pa.array([3, 4, 2, 1], pa.int64()),
            "rule_alerts": pa.array([1, 1, 0, 0], pa.int32()),
            "model_max": [0.97, 0.97, 0.0001, 0.0001],
            "screening_alert": [False] * 4,
            "score_rules": [0.6, 0.7, 0.1, 0.1],
            "score_model": [0.97, 0.97, 0.0001, 0.0001],
            "score_combined": [0.99, 0.8, 0.2, 0.5],
            "score_combined_gnn": [0.99, 0.8, 0.2, 0.5],
            "explained": [True, True, False, False],
            "reasons": pa.array(reasons, reasons_type),
            "reason_summary": ["", "", "", ""],
        }
    )
    run = "made-up-queue"
    _write(queue, paths.prioritisation_run_dir(run) / "queue" / "all.parquet")
    paths.latest_prioritisation_file.write_text(json.dumps({"run": run}), encoding="utf-8")
    (paths.prioritisation_run_dir(run) / "metrics.json").write_text(
        json.dumps(
            {
                "settings": {
                    "queue_strategy": "combined",
                    "capacity": {"cases_per_day": 2, "minutes": {"base": 15}},
                },
                "queue": {"test": {"cases": 3, "within_capacity": 2}},
                "operating_point": {
                    "combined": {
                        "test": {
                            "reviewed": 2,
                            "precision": 1.0,
                            "recall_transactions": 0.5,
                            "recall_attempts": 1.0,
                            "transactions_per_hour": 4.0,
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    hit_type = pa.list_(
        pa.struct(
            [
                ("scenario_id", pa.string()),
                ("alert_id", pa.string()),
                ("level", pa.int32()),
                ("strength", pa.float64()),
                ("score", pa.float64()),
                ("alert", pa.bool_()),
                ("window_start", pa.timestamp("ns")),
                ("window_end", pa.timestamp("ns")),
                ("metrics", pa.string()),
            ]
        )
    )
    hit = {
        "scenario_id": "fan_out",
        "alert_id": "al-fan",
        "level": 3,
        "strength": 1.0,
        "score": 3.0,
        "alert": True,
        "window_start": test_day,
        "window_end": test_day + timedelta(days=1),
        "metrics": "{}",
    }
    tx_hit = {**hit, "scenario_id": "ach_cross_bank_large", "alert_id": "al-tx"}
    missing = {**hit, "alert_id": "al-unknown"}
    below = {**hit, "alert_id": None, "alert": False}
    _write(
        pa.table(
            {
                "case_id": case_ids,
                "rule_hits": pa.array([[tx_hit, missing], [hit, below], [], []], hit_type),
            }
        ),
        paths.cases_table("cases") / "part-0.parquet",
    )
    labels = paths.cases_dir / "labels"
    _write(
        pa.table(
            {
                "case_id": case_ids,
                "laundering_transactions": pa.array([3, 3, 0, 0], pa.int32()),
                "laundering_usd": [26700.0, 9900.0, 0.0, 0.0],
                "is_laundering": [True, True, False, False],
                "split": ["test", "test", "test", "validation"],
            }
        ),
        labels / "cases" / "part-0.parquet",
    )
    laundering = [r for r in rows if r["is_laundering"]]
    cycle = [r["transaction_id"] for r in laundering if r["payment_currency"] != "Euro"]
    _write(
        pa.table(
            {
                "case_id": ["case-a1"] * 2 + ["case-a4"] * 3,
                "transaction_id": [cycle[0], cycle[2], *fan],
                "split": ["test"] * 5,
            }
        ),
        labels / "links" / "part-0.parquet",
    )
    _write(
        pa.table(
            {
                "transaction_id": [*cycle, *fan],
                "attempt_id": pa.array([1, 1, 1, 2, 2, 2], pa.int32()),
                "typology": ["CYCLE"] * 3 + ["FAN-OUT"] * 3,
                "split": ["test"] * 6,
            }
        ),
        labels / "attempts" / "part-0.parquet",
    )
