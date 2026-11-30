"""The investigation queries over an in-memory graph (the desk's offline mode), by hand."""

from fincrime.desk import graph_ops
from fincrime.desk.graph_ops import Graph


def t(tid, source, target, minute, usd=100.0):
    return {
        "transaction_id": tid,
        "source": source,
        "target": target,
        "minute": minute,
        "amount_usd": usd,
    }


# A -> B -> C -> A is a cycle in time order; A -> C -> A a shorter one; H is a hub that pays
# everyone and would connect anything to anything.
TRANSFERS = [
    t("t1", "A", "B", 10, 900.0),
    t("t2", "B", "C", 20, 800.0),
    t("t3", "C", "A", 30, 700.0),
    t("t4", "A", "C", 40, 50.0),
    t("t5", "C", "A", 50, 40.0),
    t("t6", "B", "C", 5, 10.0),  # before t1: no money path A -> B -> C through it
    t("h1", "H", "A", 15),
    t("h2", "H", "D", 16),
    t("h3", "D", "E", 17),
    t("x1", "A", "A", 60, 1.0),  # a self-transfer
]
ACCOUNTS = {k: {"key": k, "high_degree": k == "H"} for k in "ABCDEH"}
CASES = [{"case_id": "c-d", "account_key": "D", "window_start": 0, "window_end": 100}]
ALERTS = [{"alert_id": "a-e", "alert_minute": 17, "accounts": ["E"], "scenario_id": "fan_in"}]


def graph():
    return Graph(TRANSFERS, ACCOUNTS, CASES, ALERTS)


def ids(transfers):
    return sorted(x["transaction_id"] for x in transfers)


def test_neighbourhood_stops_at_high_degree_accounts():
    g = graph()
    assert ids(graph_ops.neighbourhood(g, "A", 0, 100, hops=1)) == [
        "h1",
        "t1",
        "t3",
        "t4",
        "t5",
        "x1",
    ]
    # Two hops reach B and C's transfers but not, through the hub H, D and E.
    two = ids(graph_ops.neighbourhood(g, "A", 0, 100, hops=2))
    assert "t2" in two and "t6" in two and "h2" not in two and "h3" not in two
    # From the hub itself, its own transfers are expanded.
    assert ids(graph_ops.neighbourhood(g, "H", 0, 100, hops=1)) == ["h1", "h2"]
    # The time window and the per-node cap (largest first).
    assert ids(graph_ops.neighbourhood(g, "A", 0, 35, hops=1)) == ["h1", "t1", "t3"]
    assert ids(graph_ops.neighbourhood(g, "A", 0, 100, hops=1, per_node=2)) == ["t1", "t3"]


def test_money_paths_follow_time_order():
    paths = graph_ops.money_paths(graph(), "A", "C", 0, 100, hops=3)
    chains = sorted(tuple(x["transaction_id"] for x in p) for p in paths)
    # t1 then t2 (t6 is earlier than t1); t4 directly; and the chains that pass C and come back.
    assert ("t1", "t2") in chains and ("t4",) in chains
    assert ("t1", "t6") not in chains
    assert all(len(c) <= 3 for c in chains)
    assert graph_ops.money_paths(graph(), "A", "C", 0, 100, hops=1) == [[TRANSFERS[3]]]


def test_cycles_come_back_in_time_order_or_not():
    ordered = graph_ops.cycles(graph(), "A", 0, 100, hops=3, ordered=True)
    chains = {tuple(x["transaction_id"] for x in p) for p in ordered}
    assert ("t1", "t2", "t3") in chains and ("t4", "t5") in chains
    assert ("t1", "t6", "t3") not in chains
    # The self-transfer is a cycle of one transfer: not counted (two at least).
    assert all(len(c) >= 2 for c in chains)
    unordered = graph_ops.cycles(graph(), "A", 0, 100, hops=3, ordered=False)
    assert ("t1", "t6", "t3") in {tuple(x["transaction_id"] for x in p) for p in unordered}


def test_fan_groups_the_case_subjects_counterparties():
    g = graph()
    rows = graph_ops.fan(g, CASES[0], lookback_days=1)
    assert [(r["direction"], r["counterparty"], r["transfers"]) for r in rows] == [
        ("in", "H", 1),
        ("out", "E", 1),
    ]
    assert rows[0]["high_degree"] is True


def test_shared_counterparties_skip_hubs_and_need_an_alert():
    g = graph()
    # D and A share only the hub H: nothing.
    assert graph_ops.shared_counterparties(g, "A", 0, 100) == []
    # From the hub, D is a regular counterparty and E, alerted, is on its other side.
    rows = graph_ops.shared_counterparties(g, "H", 0, 100)
    assert [r["account"] for r in rows] == ["E"]
    assert rows[0]["counterparties"] == ["D"] and ids(rows[0]["transfers"]) == ["h2", "h3"]


def test_case_subgraph_holds_the_window_the_counterparties_and_their_alerts():
    g = graph()
    result = graph_ops.case_subgraph(g, CASES[0])
    assert result["subject"] == "D"
    assert ids(result["transfers"]) == ["h2", "h3"]
    assert [a["alert"]["alert_id"] for a in result["alerts"]] == ["a-e"]


def test_views_add_times_and_nodes():
    view = graph_ops.subgraph([TRANSFERS[0], TRANSFERS[0]], ACCOUNTS, focus=["A"])
    assert [n["key"] for n in view["nodes"]] == ["A", "B"]
    assert view["nodes"][0]["focus"] is True and len(view["edges"]) == 1
    assert graph_ops.minute_to_iso(graph_ops.iso_to_minute("2030-01-04T13:05")) == (
        "2030-01-04T13:05"
    )
    assert graph_ops.transfer_view(
        {"minute": 0, "rule_alerts": "a;b", "transaction_id": "x", "source": "A", "target": "B"}
    )["rule_alerts"] == ["a", "b"]
