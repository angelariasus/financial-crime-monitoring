"""The shapes of the service's answers, shared by the Neo4j backend and the bundle backend."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fincrime.desk import graph_ops

Subgraph = Callable[..., dict[str, Any]]


def parse_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """A case node as the service returns it: reasons parsed, typologies as a list."""
    out = dict(case)
    reasons = out.get("reasons")
    if isinstance(reasons, str):
        out["reasons"] = json.loads(reasons)
    typologies = out.pop("label_typologies", None)
    if isinstance(typologies, str):
        typologies = [t for t in typologies.split(";") if t]
    out["typologies"] = list(typologies or [])
    out["window_start_time"] = graph_ops.minute_to_iso(out.get("window_start"))
    out["window_end_time"] = graph_ops.minute_to_iso(out.get("window_end"))
    return out


def parse_alert(alert: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(alert)
    for name in ("metrics", "reasons"):
        if isinstance(out.get(name), str):
            out[name] = json.loads(out[name])
    if isinstance(out.get("transaction_ids"), str):
        out["transaction_ids"] = [t for t in out["transaction_ids"].split(";") if t]
    out["time"] = graph_ops.minute_to_iso(out.get("alert_minute"))
    return out


def path_order(path: Sequence[Mapping[str, Any]]) -> tuple:
    return (len(path), [t["minute"] for t in path], [t["transaction_id"] for t in path])


def fan_result(
    case: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], subgraph: Subgraph
) -> dict:
    """Fan-in and fan-out counts, the counterparties and the graph of their sample."""
    counterparties = []
    for row in rows:
        out = dict(row)
        out["sample"] = [graph_ops.transfer_view(t) for t in row["sample"]]
        out["first_time"] = graph_ops.minute_to_iso(row["first_minute"])
        out["last_time"] = graph_ops.minute_to_iso(row["last_minute"])
        counterparties.append(out)
    transfers = [t for r in rows for t in r["sample"]]
    return {
        "case_id": case["case_id"],
        "subject": case["account_key"],
        "fan_in": sum(1 for r in rows if r["direction"] == "in"),
        "fan_out": sum(1 for r in rows if r["direction"] == "out"),
        "counterparties": counterparties,
        "subgraph": subgraph(transfers, [case["account_key"]]),
    }


def shared_result(
    key: str, rows: Sequence[Mapping[str, Any]], subgraph: Subgraph
) -> dict[str, Any]:
    accounts = [{k: v for k, v in r.items() if k != "transfers"} for r in rows]
    transfers = [t for r in rows for t in r["transfers"]]
    return {
        "account": key,
        "accounts": accounts,
        "subgraph": subgraph(transfers, [key, *(r["account"] for r in rows)]),
    }


def case_subgraph_result(row: Mapping[str, Any], subgraph: Subgraph) -> dict[str, Any]:
    alerts = [
        {"account": a["account"], **parse_alert(a["alert"])}
        for a in sorted(row["alerts"], key=lambda a: (a["account"], a["alert"]["alert_id"]))
    ]
    return {
        "case": parse_case(row["case"]),
        "subject": row["subject"],
        "alerts": alerts,
        "subgraph": subgraph(row["transfers"], [row["subject"]]),
    }
