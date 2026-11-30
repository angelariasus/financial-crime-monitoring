"""The desk's offline mode: the investigation service's answers from a precomputed bundle.

The bundle (``app/bundle/``, built by ``fincrime desk-bundle``) holds, per dataset, the
monitoring results as aggregates and a handful of example cases as a small graph: their
accounts (pseudonymised), transfers, alerts and attempts, in the shape the Neo4j graph stores
them. ``BundleBackend`` answers what ``fincrime.investigation.GraphBackend`` answers from
Neo4j, with ``fincrime.desk.graph_ops`` in place of the Cypher queries; the investigation
queries see only the bundle's transfers.

Standard library only: this module runs on Streamlit Community Cloud without the project.
"""

import json
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

from fincrime.desk import graph_ops
from fincrime.desk.shapes import (
    case_subgraph_result,
    fan_result,
    parse_alert,
    parse_case,
    path_order,
    shared_result,
)

MANIFEST = "manifest.json"
FORMAT_VERSION = 1


class BundleError(RuntimeError):
    """The bundle is missing or was written in another format."""


def read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST
    if not path.exists():
        raise BundleError(f"{path} not found; build it with: fincrime desk-bundle")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT_VERSION:
        raise BundleError(f"bundle format {manifest.get('format')}, expected {FORMAT_VERSION}")
    return manifest


def datasets(directory: Path) -> list[str]:
    manifest = read_manifest(directory)
    return list(manifest.get("order") or manifest["datasets"])


class BundleBackend:
    """One dataset of the bundle, behind the service's interface."""

    mode = "bundle"

    def __init__(self, directory: Path, dataset: str) -> None:
        self.directory = directory
        self.manifest = read_manifest(directory)
        if dataset not in self.manifest["datasets"]:
            raise BundleError(f"the bundle has no {dataset}")
        self.dataset = dataset
        name = self.manifest["datasets"][dataset]["file"]
        self.data = json.loads((directory / name).read_text(encoding="utf-8"))

    @cached_property
    def graph(self) -> graph_ops.Graph:
        return graph_ops.Graph(
            self.data["transfers"],
            {a["key"]: a for a in self.data["accounts"]},
            self.data["cases"],
            self.data["alerts"],
        )

    def health(self) -> dict[str, Any]:
        return {"bundle": str(self.directory), "format": self.manifest["format"]}

    def summary(self) -> dict[str, Any]:
        return self.data["summary"]

    # The queue -----------------------------------------------------------------------------

    def queue_days(self, split: str) -> list[dict[str, Any]]:
        return list(self.data["queue_days"].get(split, []))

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
        rows = []
        for case in self.data["cases"]:
            if case["split"] != split or (day and case["review_day"] != day):
                continue
            if capacity_only and not case.get("within_capacity"):
                continue
            if trigger and not case.get(f"trigger_{trigger}"):
                continue
            if typology and typology not in (case.get("label_typologies") or []):
                continue
            if (case.get("priority") or 0.0) < min_priority:
                continue
            rows.append(case)
        rows.sort(key=lambda c: (c["review_day"], c.get("rank") or 0))
        return [parse_case({**c, "reasons": None}) for c in rows[offset : offset + limit]]

    def _case_node(self, case_id: str) -> dict[str, Any] | None:
        return self.graph.case_index.get(case_id)

    def case(self, case_id: str) -> dict[str, Any] | None:
        case = self._case_node(case_id)
        if case is None:
            return None
        g = self.graph
        transfers = g.touching(case["account_key"], case["window_start"], case["window_end"])
        alert_ids = set(self.data["includes"].get(case_id, []))
        alerts = [a for a in self.data["alerts"] if a["alert_id"] in alert_ids]
        return {
            "case": parse_case(case),
            "account": self._account_node(case["account_key"]),
            "transfers": sorted(
                (graph_ops.transfer_view(t) for t in transfers),
                key=lambda t: (t["minute"], t["transaction_id"]),
            ),
            "alerts": sorted(
                (parse_alert(_without(a, "accounts")) for a in alerts),
                key=lambda a: (a.get("alert_minute") or 0, a["alert_id"]),
            ),
        }

    # Accounts ------------------------------------------------------------------------------

    def _account_node(self, key: str) -> dict[str, Any]:
        return dict(self.graph.accounts.get(key, {"key": key}))

    def account(self, key: str) -> dict[str, Any] | None:
        g = self.graph
        if key not in g.accounts:
            return None
        node = g.accounts[key]
        cases = sorted(g.cases_of.get(key, []), key=lambda c: c["review_day"], reverse=True)
        alerts = sorted(
            g.alerts_of.get(key, []), key=lambda a: a.get("alert_minute") or 0, reverse=True
        )
        attempts = [a for a in self.data["attempts"] if key in a.get("accounts", [])]
        activity = dict(self.data["activity"].get(key, {}))
        for name in ("first_sent", "last_sent", "first_received", "last_received"):
            activity[f"{name}_time"] = graph_ops.minute_to_iso(activity.get(name))
        case_keys = (
            "case_id",
            "split",
            "rank",
            "priority",
            "within_capacity",
            "label_laundering",
            "review_day",
        )
        alert_keys = (
            "alert_id",
            "scenario_id",
            "unit",
            "severity",
            "split",
            "alert_minute",
            "score",
            "source",
        )
        return {
            "account": dict(node),
            "entity": self.data["entities"].get(node.get("entity_id") or ""),
            "bank": self.data["banks"].get(str(node.get("bank_id"))),
            "cases": [{k: c.get(k) for k in case_keys} for c in cases[:200]],
            "alerts": [parse_alert({k: a.get(k) for k in alert_keys}) for a in alerts[:200]],
            "attempts": [_without(a, "accounts") for a in attempts],
            "activity": activity,
        }

    def search_accounts(self, prefix: str, limit: int = 20) -> list[dict[str, Any]]:
        prefix_upper = prefix.upper()
        keys = sorted(k for k in self.graph.accounts if k.upper().startswith(prefix_upper))
        out = []
        for key in keys[:limit]:
            node = self.graph.accounts[key]
            out.append(
                {
                    "key": key,
                    "bank_id": node.get("bank_id"),
                    "account": node.get("account"),
                    "high_degree": node.get("high_degree"),
                    "screening_alert": node.get("screening_alert"),
                    "cases": len(self.graph.cases_of.get(key, [])),
                }
            )
        return out

    def default_window(self, key: str) -> tuple[int, int] | None:
        minutes = [t["minute"] for t in self.graph.touching(key, -(2**62), 2**62)]
        if not minutes:
            return None
        start = (max(minutes) // graph_ops.MINUTES_PER_DAY) * graph_ops.MINUTES_PER_DAY
        return start, start + graph_ops.MINUTES_PER_DAY

    def _subgraph(
        self, transfers: Sequence[Mapping[str, Any]], focus: Sequence[str], truncated=False
    ) -> dict[str, Any]:
        return graph_ops.subgraph(transfers, self.graph.accounts, focus=focus, truncated=truncated)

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
        everything = graph_ops.neighbourhood(
            self.graph, key, start, end, hops=hops, per_node=per_node, max_edges=max_edges
        )
        return self._subgraph(everything[:max_edges], [key], truncated=len(everything) > max_edges)

    def _paths(self, paths: list, focus: Sequence[str], limit: int) -> dict[str, Any]:
        paths = sorted(paths, key=path_order)
        return {
            "paths": graph_ops.path_view(paths),
            "subgraph": self._subgraph(
                [t for p in paths for t in p], focus, truncated=len(paths) >= limit
            ),
        }

    def money_paths(
        self, source: str, target: str, start: int, end: int, *, hops: int = 4, limit: int = 25
    ) -> dict[str, Any]:
        found = graph_ops.money_paths(
            self.graph, source, target, start, end, hops=hops, limit=limit
        )
        return self._paths(found, [source, target], limit)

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
        found = graph_ops.cycles(
            self.graph, key, start, end, hops=hops, ordered=ordered, limit=limit
        )
        return self._paths(found, [key], limit)

    def fan(
        self, case_id: str, *, lookback_days: int = 1, max_transactions: int = 20
    ) -> dict[str, Any] | None:
        case = self._case_node(case_id)
        if case is None:
            return None
        rows = graph_ops.fan(
            self.graph, case, lookback_days=lookback_days, max_transactions=max_transactions
        )
        return fan_result(case, rows, self._subgraph)

    def shared_counterparties(
        self, key: str, start: int, end: int, *, limit: int = 20, max_shared: int = 10
    ) -> dict[str, Any]:
        rows = graph_ops.shared_counterparties(
            self.graph, key, start, end, limit=limit, max_shared=max_shared
        )
        return shared_result(key, rows, self._subgraph)

    def case_subgraph(
        self, case_id: str, *, max_edges: int = 200, max_alerts: int = 100
    ) -> dict[str, Any] | None:
        case = self._case_node(case_id)
        if case is None:
            return None
        row = graph_ops.case_subgraph(self.graph, case, max_edges=max_edges, max_alerts=max_alerts)
        return case_subgraph_result(row, self._subgraph)

    def stream_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        return []


def _without(record: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in keys}
