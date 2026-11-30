"""The investigation graph in a live Neo4j: the driver loader, the schema, the Cypher queries
against their in-memory counterparts (the desk's offline mode) and the streaming upsert.

Skipped unless ``FINCRIME_NEO4J_TEST_URI`` points to a throwaway server (the compose service
``neo4j-test``): the tests delete everything in it.
"""

import os
import socket

import pytest

from fincrime.desk import graph_ops
from fincrime.desk.shapes import path_order
from fincrime.graph_export import NODE_FILES, TRANSFER_DIR, TRANSFER_HEADER, export_graph
from fincrime.graph_store import Connection, GraphStore, read_csv

from .investigation_lake import HUB, key, made_up_lake


def _server() -> str | None:
    uri = os.environ.get("FINCRIME_NEO4J_TEST_URI")
    if not uri:
        return None
    host, _, port = uri.split("://")[-1].rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=2):
            return uri
    except OSError:
        return None


pytestmark = pytest.mark.skipif(
    _server() is None, reason="no test Neo4j ($FINCRIME_NEO4J_TEST_URI)"
)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    paths = made_up_lake(tmp_path_factory.mktemp("neo4j") / "data")
    document = export_graph(paths)
    store = GraphStore(
        Connection(
            uri=_server(),
            password=os.environ.get("FINCRIME_NEO4J_TEST_PASSWORD", "fincrime-test"),
        )
    )
    existing = store.execute("MATCH (n) RETURN count(n) AS n")[0]["n"]
    if existing > 10_000:
        pytest.fail("the test server holds a graph of its own: refusing to clear it")
    store.clear()
    loaded = store.load_export(paths.graph_import_dir)
    store.apply_schema()
    yield paths, document, store, loaded, _memory_graph(paths)
    store.clear()
    store.close()


def _memory_graph(paths) -> graph_ops.Graph:
    out = paths.graph_import_dir
    transfers = []
    for part in sorted((out / TRANSFER_DIR).glob("*.csv")):
        for row in read_csv(part, header=out / TRANSFER_HEADER):
            row["source"], row["target"] = row.pop("__start"), row.pop("__end")
            transfers.append(row)
    accounts = {r["key"]: r for r in read_csv(out / NODE_FILES["Account"])}
    cases = read_csv(out / NODE_FILES["Case"])
    alerts = {r["alert_id"]: {**r, "accounts": []} for r in read_csv(out / NODE_FILES["Alert"])}
    for row in read_csv(out / "raised_on.csv"):
        alerts[row["__start"]]["accounts"].append(row["__end"])
    return graph_ops.Graph(transfers, accounts, cases, list(alerts.values()))


def _backend(paths, store):
    from pathlib import Path

    from fincrime.investigation import GraphBackend

    return GraphBackend(paths, store, Path("docs"))


def _ids(transfers):
    return sorted(t["transaction_id"] for t in transfers)


def test_the_driver_loader_loads_what_the_export_wrote(loaded):
    _, document, store, counts, _ = loaded
    graph = store.counts()
    for label in ("Account", "Case", "Alert", "Attempt", "Bank", "Entity"):
        assert graph["node"][label] == document["counts"][label] == counts[label]
    assert graph["relationship"]["TRANSFER"] == document["counts"]["TRANSFER"]
    store.apply_schema()  # idempotent
    names = {i["name"] for i in store.execute("SHOW INDEXES YIELD name RETURN name")}
    assert {"account_key", "case_id", "transfer_id"} <= names


def test_the_queue_and_a_case_from_the_graph(loaded):
    paths, _, store, _, memory = loaded
    backend = _backend(paths, store)
    queue = backend.queue("test", capacity_only=False)
    assert [c["case_id"] for c in queue] == ["case-a1", "case-a4", "case-b4"]
    assert [c["case_id"] for c in backend.queue("test", typology="CYCLE")] == ["case-a1"]
    assert backend.queue_days("test")[0]["within_capacity"] == 2
    case = backend.case("case-a1")
    node = memory.case_index["case-a1"]
    expected = memory.touching(node["account_key"], node["window_start"], node["window_end"])
    assert _ids(case["transfers"]) == _ids(expected)
    assert [a["alert_id"] for a in case["alerts"]] == ["al-tx"]
    assert case["case"]["typologies"] == ["CYCLE"]
    account = backend.account(key(10, 1))
    assert account["activity"]["sent"] == sum(
        1 for t in memory.transfers if t["source"] == key(10, 1)
    )
    assert [a["key"] for a in backend.search_accounts("10:0000A00")][:1] == [key(10, 1)]


@pytest.mark.parametrize("hops", [1, 2, 3])
@pytest.mark.parametrize("account", [key(10, 1), key(10, 4), HUB])
def test_neighbourhood_cypher_equals_memory(loaded, hops, account):
    paths, _, store, _, memory = loaded
    backend = _backend(paths, store)
    low, high = 0, 2**40
    live = backend.neighbourhood(account, low, high, hops=hops, per_node=5)
    offline = graph_ops.neighbourhood(memory, account, low, high, hops=hops, per_node=5)
    assert _ids(live["edges"]) == _ids(offline)


def test_paths_cycles_fan_shared_and_subgraph_cypher_equal_memory(loaded):
    paths, _, store, _, memory = loaded
    backend = _backend(paths, store)
    low, high = 0, 2**40
    for source, target in ((key(10, 1), key(10, 3)), (key(10, 4), key(20, 2)), (HUB, key(10, 1))):
        live = backend.money_paths(source, target, low, high, hops=3, limit=500)
        offline = graph_ops.money_paths(memory, source, target, low, high, hops=3, limit=500)
        assert [_chain(p) for p in live["paths"]] == [
            _chain(p) for p in sorted(offline, key=path_order)
        ]
    for ordered in (True, False):
        live = backend.cycles(key(10, 1), low, high, hops=4, ordered=ordered, limit=500)
        offline = graph_ops.cycles(
            memory, key(10, 1), low, high, hops=4, ordered=ordered, limit=500
        )
        assert [_chain(p) for p in live["paths"]] == [
            _chain(p) for p in sorted(offline, key=path_order)
        ]
        assert live["paths"]
    for case_id in ("case-a1", "case-a4", "case-b4", "case-val"):
        node = memory.case_index[case_id]
        fan = backend.fan(case_id, lookback_days=2)
        rows = graph_ops.fan(memory, node, lookback_days=2)
        assert [
            (r["direction"], r["counterparty"], r["transfers"]) for r in fan["counterparties"]
        ] == [(r["direction"], r["counterparty"], r["transfers"]) for r in rows]
        sub = backend.case_subgraph(case_id)
        expected = graph_ops.case_subgraph(memory, node)
        assert _ids(sub["subgraph"]["edges"]) == _ids(expected["transfers"])
        assert sorted(a["alert_id"] for a in sub["alerts"]) == sorted(
            a["alert"]["alert_id"] for a in expected["alerts"]
        )
    for account in (key(10, 1), key(10, 4), key(20, 1)):
        live = backend.shared_counterparties(account, low, high)
        offline = graph_ops.shared_counterparties(memory, account, low, high)
        assert [(r["account"], r["counterparties"]) for r in live["accounts"]] == [
            (r["account"], r["counterparties"]) for r in offline
        ]


def _chain(path):
    return tuple(t["transaction_id"] for t in path)


def test_streaming_alerts_are_upserted_into_the_graph(loaded):
    paths, _, store, _, memory = loaded
    transfer = next(t for t in memory.transfers if t["source"] == key(10, 4))
    alert = {
        "alert_id": transfer["transaction_id"],
        "transaction_id": transfer["transaction_id"],
        "event_minute": transfer["minute"],
        "sender": transfer["source"],
        "receiver": transfer["target"],
        "amount_usd": transfer["amount_usd"],
        "score": 0.91,
        "reasons": [{"kind": "model", "code": "budget_100"}, {"kind": "rule", "code": "fan_out"}],
    }
    assert store.upsert_stream_alerts([alert, alert], "test") == 2
    assert store.upsert_stream_alerts([alert], "test") == 1  # MERGE: still one node
    backend = _backend(paths, store)
    streamed = backend.stream_alerts()
    assert len(streamed) == 1 and sorted(streamed[0]["accounts"]) == sorted(
        [transfer["source"], transfer["target"]]
    )
    assert streamed[0]["rules"] == ["fan_out"] and streamed[0]["model"] is True
    rows = store.execute(
        "MATCH ()-[t:TRANSFER {transaction_id: $id}]->() RETURN t.stream_score AS s",
        {"id": transfer["transaction_id"]},
    )
    assert rows == [{"s": 0.91}]


def test_the_index_record_keeps_the_timings_of_the_run_that_created_the_schema(loaded):
    from fincrime.graph_store import write_index_record

    paths, _, store, _, _ = loaded
    store.execute("DROP INDEX case_queue IF EXISTS", write=True)
    first = write_index_record(paths, store)
    assert first["schema"]["created"] is True
    again = write_index_record(paths, store)
    assert again["schema"]["online_s"] == first["schema"]["online_s"]
    assert "reapplied_s" in again["schema"]
    assert again["counts"]["node"]["Account"] == first["counts"]["node"]["Account"]
