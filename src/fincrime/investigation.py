"""What the investigation service reads: the graph in Neo4j and the monitoring results.

``GraphBackend`` answers the service's questions (the case queue, a case, an account, the
investigation queries) from the Neo4j graph with the queries of ``fincrime.cypher``, and shapes
the answers as ``fincrime.desk.bundle.BundleBackend`` does from the precomputed bundle: the
service and the desk's two modes return the same structures.

``build_summary`` collects the monitoring results the desk's summary page shows from the
lake's aggregates and the generated docs: the queue at capacity, the champion's test metrics,
the streaming scorer's parity and latency, the findings register and the model cards. Only
aggregates: no row of the data.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fincrime.datasets import DatasetPaths
from fincrime.desk import graph_ops
from fincrime.desk.shapes import (
    case_subgraph_result,
    fan_result,
    parse_alert,
    parse_case,
    path_order,
    shared_result,
)
from fincrime.graph_store import GraphStore

log = logging.getLogger(__name__)

SPLITS = ("validation", "test", "tail")
TRIGGERS = ("rules", "model", "screening")
DAY = graph_ops.MINUTES_PER_DAY


class GraphBackend:
    """The service's reads against the graph of one dataset."""

    mode = "live"

    def __init__(self, paths: DatasetPaths, store: GraphStore, docs_dir: Path) -> None:
        self.paths = paths
        self.dataset = paths.dataset
        self.store = store
        self.docs_dir = docs_dir
        self._summary: dict[str, Any] | None = None

    # Health and summary --------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self.store.ping()

    def summary(self) -> dict[str, Any]:
        if self._summary is None:
            self._summary = build_summary(self.paths, self.docs_dir)
        return self._summary

    # The queue -----------------------------------------------------------------------------

    def queue_days(self, split: str) -> list[dict[str, Any]]:
        return self.store.run("queue_days", {"split": split})

    def queue(
        self,
        split: str,
        *,
        day: str | None = None,
        capacity_only: bool = True,
        trigger: str | None = None,
        typology: str | None = None,
        min_priority: float = 0.0,
        offset: int = 0,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        rows = self.store.run(
            "queue",
            {
                "split": split,
                "day": day,
                "capacity_only": capacity_only,
                "trigger": trigger,
                "typology": typology,
                "min_priority": min_priority,
                "offset": offset,
                "limit": limit,
            },
        )
        return [parse_case(r["case"]) for r in rows]

    def case(self, case_id: str) -> dict[str, Any] | None:
        rows = self.store.run("case", {"case_id": case_id})
        if not rows:
            return None
        row = rows[0]
        transfers = sorted(
            (graph_ops.transfer_view(t) for t in row["transfers"] if t),
            key=lambda t: (t["minute"], t["transaction_id"]),
        )
        alerts = sorted(
            (parse_alert(a) for a in row["alerts"]),
            key=lambda a: (a.get("alert_minute") or 0, a["alert_id"]),
        )
        return {
            "case": parse_case(row["case"]),
            "account": row["account"],
            "transfers": transfers,
            "alerts": alerts,
        }

    # Accounts ------------------------------------------------------------------------------

    def account(self, key: str) -> dict[str, Any] | None:
        rows = self.store.run("account", {"key": key, "max_items": 200})
        if not rows:
            return None
        row = rows[0]
        activity = dict(row["activity"])
        for name in ("first_sent", "last_sent", "first_received", "last_received"):
            activity[f"{name}_time"] = graph_ops.minute_to_iso(activity.get(name))
        return {
            "account": row["account"],
            "entity": row["entity"],
            "bank": row["bank"],
            "cases": row["cases"],
            "alerts": [parse_alert(a) for a in row["alerts"]],
            "attempts": row["attempts"],
            "activity": activity,
        }

    def search_accounts(self, prefix: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.store.run("account_search", {"prefix": prefix, "limit": limit})
        return [r["account"] for r in rows]

    def _accounts(self, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        rows = self.store.run("accounts_of", {"keys": sorted(set(keys))})
        return {r["account"]["key"]: r["account"] for r in rows}

    def _subgraph(
        self, transfers: Sequence[Mapping[str, Any]], focus: Sequence[str], truncated=False
    ) -> dict[str, Any]:
        keys = {k for t in transfers for k in (t["source"], t["target"])} | set(focus)
        return graph_ops.subgraph(
            transfers, self._accounts(list(keys)), focus=focus, truncated=truncated
        )

    def default_window(self, key: str) -> tuple[int, int] | None:
        """The day of the account's latest transfer."""
        rows = self.store.execute(
            "MATCH (a:Account {key: $key})-[t:TRANSFER]-() RETURN max(t.minute) AS last",
            {"key": key},
        )
        last = rows[0]["last"] if rows else None
        if last is None:
            return None
        start = (last // DAY) * DAY
        return start, start + DAY

    # Investigation queries -----------------------------------------------------------------

    def neighbourhood(
        self,
        key: str,
        start: int,
        end: int,
        *,
        hops: int = 2,
        per_node: int = 25,
        max_edges: int = 400,
    ) -> dict[str, Any]:
        edges: dict[str, Mapping[str, Any]] = {}
        visited = {key}
        frontier = [key]
        for _ in range(hops):
            rows = self.store.run(
                "neighbourhood_hop",
                {
                    "frontier": frontier,
                    "origin": key,
                    "start": start,
                    "end": end,
                    "per_node": per_node,
                },
            )
            nxt = []
            for row in rows:
                t = row["transfer"]
                edges.setdefault(t["transaction_id"], t)
                for end_key in (t["source"], t["target"]):
                    if end_key not in visited:
                        visited.add(end_key)
                        nxt.append(end_key)
            frontier = nxt
            if not frontier or len(edges) >= max_edges:
                break
        transfers = list(edges.values())
        return self._subgraph(transfers[:max_edges], [key], truncated=len(transfers) > max_edges)

    def money_paths(
        self, source: str, target: str, start: int, end: int, *, hops: int = 4, limit: int = 25
    ) -> dict[str, Any]:
        rows = self.store.run(
            "money_paths",
            {"source": source, "target": target, "start": start, "end": end, "limit": limit},
            hops=hops,
        )
        paths = [r["path"] for r in rows]
        return self._paths(paths, [source, target], limit)

    def cycles(
        self,
        key: str,
        start: int,
        end: int,
        *,
        hops: int = 5,
        ordered: bool = True,
        limit: int = 25,
    ) -> dict[str, Any]:
        rows = self.store.run(
            "cycles",
            {"key": key, "start": start, "end": end, "ordered": ordered, "limit": limit},
            hops=hops,
        )
        return self._paths([r["path"] for r in rows], [key], limit)

    def _paths(self, paths: list[list[dict]], focus: Sequence[str], limit: int) -> dict[str, Any]:
        paths = sorted(paths, key=path_order)
        transfers = [t for p in paths for t in p]
        return {
            "paths": graph_ops.path_view(paths),
            "subgraph": self._subgraph(transfers, focus, truncated=len(paths) >= limit),
        }

    def fan(
        self, case_id: str, *, lookback_days: int = 1, max_transactions: int = 20
    ) -> dict[str, Any] | None:
        case = self._case_node(case_id)
        if case is None:
            return None
        rows = self.store.run(
            "fan",
            {
                "case_id": case_id,
                "lookback_days": lookback_days,
                "max_transactions": max_transactions,
            },
        )
        return fan_result(case, rows, self._subgraph)

    def shared_counterparties(
        self, key: str, start: int, end: int, *, limit: int = 20, max_shared: int = 10
    ) -> dict[str, Any]:
        rows = self.store.run(
            "shared_counterparties",
            {"key": key, "start": start, "end": end, "limit": limit, "max_shared": max_shared},
        )
        return shared_result(key, rows, self._subgraph)

    def case_subgraph(
        self, case_id: str, *, max_edges: int = 200, max_alerts: int = 100
    ) -> dict[str, Any] | None:
        rows = self.store.run(
            "case_subgraph",
            {"case_id": case_id, "max_edges": max_edges, "max_alerts": max_alerts},
        )
        if not rows:
            return None
        return case_subgraph_result(rows[0], self._subgraph)

    def _case_node(self, case_id: str) -> dict[str, Any] | None:
        rows = self.store.execute(
            "MATCH (c:Case {case_id: $id}) RETURN c {.case_id, .account_key, .window_start,"
            " .window_end, .split} AS case",
            {"id": case_id},
        )
        return rows[0]["case"] if rows else None

    def stream_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        return [parse_alert(r["alert"]) for r in self.store.run("stream_alerts", {"limit": limit})]


# The summary --------------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _latest(path: Path) -> str | None:
    document = _read_json(path)
    return document["run"] if document else None


def _round(value: Any, digits: int = 4) -> Any:
    return round(value, digits) if isinstance(value, float) else value


QUEUE_FIELDS = (
    "reviewed",
    "precision",
    "recall_transactions",
    "recall_usd",
    "recall_attempts",
    "recall_accounts",
    "hours",
    "analysts",
    "transactions_per_hour",
    "typology_recall",
)
POINT_FIELDS = ("threshold", "flagged_per_10k", "precision", "recall", "f1", "attempt_recall")


def queue_summary(paths: DatasetPaths) -> dict[str, Any] | None:
    run = _latest(paths.latest_prioritisation_file)
    if run is None:
        return None
    metrics = _read_json(paths.prioritisation_run_dir(run) / "metrics.json")
    strategy = metrics["settings"]["queue_strategy"]
    point = metrics["operating_point"]
    splits = {
        split: {k: _round(v) for k, v in values.items() if k in QUEUE_FIELDS}
        for split, values in point[strategy].items()
    }
    strategies = {
        name: {
            k: _round(point[name]["test"].get(k))
            for k in ("recall_transactions", "recall_attempts", "transactions_per_hour")
        }
        for name in point
        if "test" in point[name]
    }
    return {
        "run": run,
        "strategy": strategy,
        "cases_per_day": metrics["settings"]["capacity"]["cases_per_day"],
        "minutes": metrics["settings"]["capacity"]["minutes"],
        "cases": metrics.get("queue"),
        "splits": splits,
        "strategies": strategies,
    }


def model_summary(paths: DatasetPaths) -> dict[str, Any] | None:
    run = _latest(paths.latest_model_file)
    if run is None:
        return None
    metrics = _read_json(paths.model_run_dir(run) / "metrics.json")
    out: dict[str, Any] = {"run": run}
    for split in ("validation", "test"):
        values = metrics["results"]["main"].get(split)
        if not values:
            continue
        points = {
            name: {k: _round(p.get(k)) for k in POINT_FIELDS if k in p}
            for name, p in values["points"].items()
            if name in ("best_f1", "budget_10", "budget_100")
        }
        out[split] = {
            "transactions": values["transactions"],
            "laundering": values["laundering"],
            "pr_auc": _round(values["pr_auc"]),
            "roc_auc": _round(values["roc_auc"]),
            "points": points,
        }
    return out


def stream_summary(paths: DatasetPaths) -> dict[str, Any] | None:
    roles = _read_json(paths.stream_dir / "report.json")
    if not roles:
        return None
    out: dict[str, Any] = {}
    throughput = roles.get("throughput")
    if throughput:
        run_dir = paths.stream_run_dir(throughput)
        summary = _read_json(run_dir / "summary.json") or {}
        parity = (_read_json(run_dir / "parity.json") or {}).get("summary", {})
        out["throughput"] = {
            "run": throughput,
            "transactions": summary.get("transactions"),
            "transactions_per_second": _round(summary.get("transactions_per_second"), 1),
        }
        if parity:
            out["parity"] = {
                "values_compared": parity["values_compared"],
                "values_exact": parity["values_exact"],
                "features_all_exact": parity["features_all_exact"],
                "features_compared": parity["features_compared"],
                "score_max_abs_diff": parity["score_max_abs_diff"],
                "decision_flips": sum(parity["decision_flips"].values()),
            }
    latency = roles.get("latency")
    if latency:
        summary = _read_json(paths.stream_run_dir(latency) / "summary.json") or {}
        if "latency" in summary:
            percentiles = summary["latency"]["produced_to_decided"]["percentiles_ms"]
            out["latency_ms"] = {k: _round(v, 1) for k, v in percentiles.items()}
    return out


def findings(docs_dir: Path, dataset: str | None = None) -> list[dict[str, Any]]:
    """The findings register (``docs/validation_findings.yaml``) without the evidence tables."""
    import yaml

    path = docs_dir / "validation_findings.yaml"
    if not path.exists():
        return []
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    keys = ("id", "severity", "component", "title", "datasets", "recommendation", "status")
    rows = [{k: f.get(k) for k in keys} for f in document.get("findings", [])]
    if dataset:
        rows = [r for r in rows if not r["datasets"] or dataset in r["datasets"]]
    return rows


def model_cards(docs_dir: Path) -> dict[str, str]:
    directory = docs_dir / "model_cards"
    if not directory.exists():
        return {}
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.md"))}


def graph_summary(paths: DatasetPaths) -> dict[str, Any] | None:
    export = _read_json(paths.graph_dir / "export.json")
    if export is None:
        return None
    return {"counts": export["counts"], "database": export["database"]}


def build_summary(paths: DatasetPaths, docs_dir: Path) -> dict[str, Any]:
    """The monitoring results of one dataset, from aggregates only."""
    return {
        "dataset": paths.dataset,
        "queue": queue_summary(paths),
        "model": model_summary(paths),
        "streaming": stream_summary(paths),
        "graph": graph_summary(paths),
        "findings": findings(docs_dir, paths.dataset),
        "model_cards": model_cards(docs_dir),
    }
