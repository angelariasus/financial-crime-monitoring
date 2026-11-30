"""The investigation queries over a small in-memory graph, as the Cypher files compute them.

The bundle the desk reads offline holds a few cases and their transfers, not a database: these
functions answer the same questions as ``fincrime/cypher/*.cypher`` over those transfers, with
the same rules (time windows, high-degree accounts not passed through, money paths in time
order, the same caps), so that the desk shows the same results in both modes. A test runs both
on one made-up graph and compares them.

A transfer is a dict with at least ``transaction_id``, ``source``, ``target``, ``minute`` and
``amount_usd``; an account a dict with ``key`` and ``high_degree``; a case a dict with
``case_id``, ``account_key``, ``window_start`` and ``window_end``; an alert a dict with
``alert_id``, ``alert_minute`` and ``accounts`` (the keys it is raised on).
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

_EPOCH = datetime(1970, 1, 1)
MINUTES_PER_DAY = 1440


def minute_to_iso(minute: int | None) -> str | None:
    """An epoch minute as ``YYYY-MM-DDTHH:MM`` (the data's clock, read as UTC)."""
    if minute is None:
        return None
    return (_EPOCH + timedelta(minutes=int(minute))).strftime("%Y-%m-%dT%H:%M")


def iso_to_minute(text: str) -> int:
    """``YYYY-MM-DD[THH:MM]`` as an epoch minute."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    return int((moment - _EPOCH).total_seconds()) // 60


def _usd_desc(transfer: Mapping[str, Any]) -> tuple:
    # Cypher sorts null as the largest value: first in a descending order.
    usd = transfer.get("amount_usd")
    return (0 if usd is None else 1, -(usd or 0.0), transfer["transaction_id"])


@dataclass
class Graph:
    """Transfers with their accounts, cases and alerts, indexed by account."""

    transfers: Sequence[Mapping[str, Any]]
    accounts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    cases: Sequence[Mapping[str, Any]] = ()
    alerts: Sequence[Mapping[str, Any]] = ()

    def __post_init__(self) -> None:
        self.outgoing: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        self.incoming: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for t in self.transfers:
            self.outgoing[t["source"]].append(t)
            self.incoming[t["target"]].append(t)
        self.cases_of: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for c in self.cases:
            self.cases_of[c["account_key"]].append(c)
        self.alerts_of: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for a in self.alerts:
            for key in a.get("accounts") or ():
                self.alerts_of[key].append(a)
        self.case_index = {c["case_id"]: c for c in self.cases}

    def high_degree(self, key: str) -> bool:
        return bool(self.accounts.get(key, {}).get("high_degree"))

    def touching(self, key: str, start: int, end: int) -> list[Mapping[str, Any]]:
        """The transfers of ``key`` within ``[start, end)``, each once (self-transfers too)."""
        seen: dict[str, Mapping[str, Any]] = {}
        for t in (*self.outgoing.get(key, ()), *self.incoming.get(key, ())):
            if start <= t["minute"] < end:
                seen.setdefault(t["transaction_id"], t)
        return list(seen.values())

    def alerted(self, key: str, start: int, end: int) -> bool:
        """A case whose window overlaps ``[start, end)`` or an alert in it."""
        if any(c["window_end"] > start and c["window_start"] < end for c in self.cases_of[key]):
            return True
        return any(start <= a["alert_minute"] < end for a in self.alerts_of[key])


# The queries --------------------------------------------------------------------------------


def neighbourhood(
    g: Graph,
    key: str,
    start: int,
    end: int,
    *,
    hops: int = 2,
    per_node: int = 25,
    max_edges: int = 400,
) -> list[Mapping[str, Any]]:
    """The transfers within ``hops`` of ``key`` (``neighbourhood_hop.cypher``, hop by hop),
    stopping after the hop that reaches ``max_edges``."""
    edges: dict[str, Mapping[str, Any]] = {}
    visited = {key}
    frontier = [key]
    for _ in range(hops):
        found: dict[str, Mapping[str, Any]] = {}
        for node in frontier:
            if g.high_degree(node) and node != key:
                continue
            for t in sorted(g.touching(node, start, end), key=_usd_desc)[:per_node]:
                found.setdefault(t["transaction_id"], t)
        nxt = []
        for t in found.values():
            edges.setdefault(t["transaction_id"], t)
            for end_key in (t["source"], t["target"]):
                if end_key not in visited:
                    visited.add(end_key)
                    nxt.append(end_key)
        frontier = nxt
        if not frontier or len(edges) >= max_edges:
            break
    # The hop that reaches ``max_edges`` is kept whole: callers cut it and flag the cut.
    return list(edges.values())


def _chains(
    g: Graph,
    origin: str,
    target: str,
    start: int,
    end: int,
    *,
    min_length: int,
    max_length: int,
    ordered: bool,
    limit: int,
) -> list[list[Mapping[str, Any]]]:
    """Trails (no transfer twice) from ``origin`` that end at ``target``."""
    out: list[list[Mapping[str, Any]]] = []

    def walk(node: str, path: list[Mapping[str, Any]], used: set[str]) -> None:
        if len(out) >= limit or len(path) >= max_length:
            return
        for t in sorted(g.outgoing.get(node, ()), key=lambda r: (r["minute"], r["transaction_id"])):
            if not start <= t["minute"] < end or t["transaction_id"] in used:
                continue
            if ordered and path and t["minute"] < path[-1]["minute"]:
                continue
            nxt = t["target"]
            if g.high_degree(nxt) and nxt != target:
                continue
            chain = [*path, t]
            if nxt == target and len(chain) >= min_length:
                out.append(chain)
                if len(out) >= limit:
                    return
            walk(nxt, chain, used | {t["transaction_id"]})

    walk(origin, [], set())
    return out


def money_paths(
    g: Graph, source: str, target: str, start: int, end: int, *, hops: int = 4, limit: int = 25
) -> list[list[Mapping[str, Any]]]:
    """Chains of transfers from ``source`` to ``target`` in time order (``money_paths``)."""
    return _chains(
        g,
        source,
        target,
        start,
        end,
        min_length=1,
        max_length=hops,
        ordered=True,
        limit=limit,
    )


def cycles(
    g: Graph,
    key: str,
    start: int,
    end: int,
    *,
    hops: int = 5,
    ordered: bool = True,
    limit: int = 25,
) -> list[list[Mapping[str, Any]]]:
    """Chains of 2 or more transfers that leave ``key`` and come back to it (``cycles``)."""
    return _chains(
        g, key, key, start, end, min_length=2, max_length=hops, ordered=ordered, limit=limit
    )


def fan(
    g: Graph, case: Mapping[str, Any], *, lookback_days: int = 1, max_transactions: int = 20
) -> list[dict[str, Any]]:
    """The subject's counterparties around a case, by direction (``fan.cypher``)."""
    subject = case["account_key"]
    end = case["window_end"]
    start = end - lookback_days * MINUTES_PER_DAY
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for t in g.touching(subject, start, end):
        if t["source"] == t["target"]:
            continue
        direction = "out" if t["source"] == subject else "in"
        other = t["target"] if direction == "out" else t["source"]
        groups[(direction, other)].append(t)
    rows = []
    for (direction, other), ts in groups.items():
        ts = sorted(ts, key=lambda r: (r["minute"], r["transaction_id"]))
        rows.append(
            {
                "direction": direction,
                "counterparty": other,
                "high_degree": g.high_degree(other),
                "transfers": len(ts),
                "usd": sum(t["amount_usd"] or 0.0 for t in ts),
                "first_minute": ts[0]["minute"],
                "last_minute": ts[-1]["minute"],
                "sample": ts[:max_transactions],
            }
        )
    return sorted(rows, key=lambda r: (r["direction"], -r["usd"], r["counterparty"]))


def shared_counterparties(
    g: Graph, key: str, start: int, end: int, *, limit: int = 20, max_shared: int = 10
) -> list[dict[str, Any]]:
    """Alerted accounts that share non-high-degree counterparties with ``key``."""
    pairs: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(dict)
    for t1 in g.touching(key, start, end):
        cp = t1["target"] if t1["source"] == key else t1["source"]
        if cp == key or g.high_degree(cp):
            continue
        for t2 in g.touching(cp, start, end):
            b = t2["target"] if t2["source"] == cp else t2["source"]
            if b in (key, cp) or not g.alerted(b, start, end):
                continue
            first, second = pairs[b].setdefault(cp, ({}, {}))
            first[t1["transaction_id"]] = t1
            second[t2["transaction_id"]] = t2
    rows = []
    for b, by_cp in pairs.items():
        shared = sorted(by_cp)
        transfers = []
        for cp in shared[:max_shared]:
            first, second = by_cp[cp]
            transfers += [*first.values(), *second.values()]
        rows.append(
            {
                "account": b,
                "shared_counterparties": len(shared),
                "counterparties": shared[:max_shared],
                "transfers": transfers,
            }
        )
    rows.sort(key=lambda r: (-r["shared_counterparties"], r["account"]))
    return rows[:limit]


def case_subgraph(
    g: Graph, case: Mapping[str, Any], *, max_edges: int = 200, max_alerts: int = 100
) -> dict[str, Any]:
    """The subject's transfers in the case window, those among its counterparties and the
    alerts on all of them (``case_subgraph.cypher``)."""
    subject = case["account_key"]
    start, end = case["window_start"], case["window_end"]
    own = g.touching(subject, start, end)
    counterparties = {t["target"] if t["source"] == subject else t["source"] for t in own}
    if any(t["source"] == t["target"] == subject for t in own):
        counterparties.add(subject)
    among: dict[str, Mapping[str, Any]] = {}
    for x in counterparties:
        if x == subject or g.high_degree(x):
            continue
        for t in g.outgoing.get(x, ()):
            y = t["target"]
            if y in counterparties and y != subject and start <= t["minute"] < end:
                among[t["transaction_id"]] = t
    among_list = sorted(among.values(), key=lambda r: (r["minute"], r["transaction_id"]))
    alerts = []
    for x in counterparties | {subject}:
        for a in g.alerts_of.get(x, ()):
            if start <= a["alert_minute"] < end:
                alerts.append((a, x))
    alerts.sort(key=lambda p: (p[0]["alert_minute"], p[0]["alert_id"]))
    return {
        "case": {k: v for k, v in case.items() if k != "reasons"},
        "subject": subject,
        "transfers": [*own, *among_list[:max_edges]],
        "alerts": [{"alert": _alert_summary(a), "account": x} for a, x in alerts[:max_alerts]],
    }


def _alert_summary(alert: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("alert_id", "scenario_id", "unit", "severity", "score", "source")
    return {k: alert.get(k) for k in keys}


# Views --------------------------------------------------------------------------------------


def transfer_view(t: Mapping[str, Any]) -> dict[str, Any]:
    """A transfer as the service returns it: its fields and its time as text."""
    out = dict(t)
    out["time"] = minute_to_iso(t.get("minute"))
    if isinstance(out.get("rule_alerts"), str):
        out["rule_alerts"] = [r for r in out["rule_alerts"].split(";") if r]
    return out


def subgraph(
    transfers: Iterable[Mapping[str, Any]],
    accounts: Mapping[str, Mapping[str, Any]],
    *,
    focus: Sequence[str] = (),
    truncated: bool = False,
) -> dict[str, Any]:
    """Nodes (accounts) and edges (transfers) of a set of transfers, for the graph view."""
    edges: dict[str, dict[str, Any]] = {}
    for t in transfers:
        edges.setdefault(t["transaction_id"], transfer_view(t))
    keys = sorted({k for e in edges.values() for k in (e["source"], e["target"])} | set(focus))
    nodes = []
    for key in keys:
        info = dict(accounts.get(key, {}))
        info["key"] = key
        info["focus"] = key in focus
        nodes.append(info)
    ordered = sorted(edges.values(), key=lambda e: (e["minute"], e["transaction_id"]))
    return {"nodes": nodes, "edges": ordered, "truncated": truncated}


def path_view(paths: Sequence[Sequence[Mapping[str, Any]]]) -> list[list[dict[str, Any]]]:
    return [[transfer_view(t) for t in path] for path in paths]
