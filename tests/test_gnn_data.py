"""Inputs of the GNN on made-up rows: neighbourhoods use only earlier transactions, nothing up
to a cut-off moves when later rows change, no label is read, and the units match Spark's."""

import ast
import inspect
import json
import os
import shutil
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime import gnn_data
from fincrime.datasets import DatasetPaths
from fincrime.gnn_data import TemporalSampler, build_graph

from .test_features import CUT, CUTOFFS, altered, made_up_rows

SILVER_COLUMNS = (
    "transaction_id",
    "timestamp",
    "sender_bank_id",
    "sender_account",
    "receiver_bank_id",
    "receiver_account",
    "amount_paid",
    "payment_currency",
    "amount_received",
    "receiving_currency",
    "payment_format",
    "is_laundering",
    "transaction_date",
)
SILVER_TYPES = (
    pa.string(),
    pa.timestamp("us"),
    pa.int32(),
    pa.string(),
    pa.int32(),
    pa.string(),
    pa.decimal128(22, 6),
    pa.string(),
    pa.decimal128(22, 6),
    pa.string(),
    pa.string(),
    pa.bool_(),
    pa.date32(),
)


def silver_table(rows: list[tuple], labelled: bool = True) -> pa.Table:
    """Made-up silver rows (``conftest.silver_row`` tuples) as an Arrow table."""
    columns = {
        name: pa.array([r[i] for r in rows], type)
        for i, (name, type) in enumerate(zip(SILVER_COLUMNS, SILVER_TYPES, strict=True))
    }
    if not labelled:
        del columns["is_laundering"]
    return pa.table(columns)


def made_up_rates(first: date = date(2030, 1, 1), days: int = 14) -> pa.Table:
    """A dollar and a euro at 1.1 dollars, every day."""
    dates = [first + timedelta(days=i) for i in range(days)]
    return pa.table(
        {
            "currency": ["US Dollar"] * days + ["Euro"] * days,
            "transaction_date": pa.array(dates + dates, pa.date32()),
            "usd_per_unit": [1.0] * days + [1.1] * days,
        }
    )


def write_lake(root, rows, *, labelled=True, patterns=None) -> DatasetPaths:
    """Silver transactions, gold dollar rates and the cut-offs of ``test_features``."""
    paths = DatasetPaths(root, "HI-Small")
    for table, location in (
        (silver_table(rows, labelled), paths.silver("transactions")),
        (made_up_rates(), paths.profile_table("fx_rates")),
    ):
        shutil.rmtree(location, ignore_errors=True)
        location.mkdir(parents=True)
        pq.write_table(table, location / "part-0.parquet")
    if patterns is not None:
        location = paths.silver("pattern_transactions")
        location.mkdir(parents=True, exist_ok=True)
        pq.write_table(patterns, location / "part-0.parquet")
    paths.splits_file.parent.mkdir(parents=True, exist_ok=True)
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    return paths


@pytest.fixture(scope="module")
def graphs(tmp_path_factory):
    """The graph of the made-up rows, and of the rows changed after CUT, read without labels."""
    rows = made_up_rows()
    first = write_lake(tmp_path_factory.mktemp("original") / "data", rows)
    second = write_lake(tmp_path_factory.mktemp("altered") / "data", altered(rows), labelled=False)
    return (
        gnn_data.load_graph(first),
        gnn_data.load_graph(second),
    )


def _minute(when) -> int:
    return gnn_data._minute_of(when)


def test_graph_is_in_time_order_with_nodes_numbered_as_they_appear(graphs):
    graph, _ = graphs
    assert len(graph) == len(made_up_rows())
    assert (np.diff(graph.minute) >= 0).all()
    seen, expected = {}, []
    for s, d in zip(graph.src, graph.dst, strict=True):
        for node in (s, d):
            if node not in seen:
                seen[node] = len(seen)
            expected.append(seen[node])
    assert list(np.ravel(np.c_[graph.src, graph.dst])) == expected
    assert graph.n_nodes == len(seen)


def test_amounts_are_priced_in_dollars(graphs):
    graph, _ = graphs
    rows = {r[0]: r for r in made_up_rows()}
    for i in range(0, len(graph), 37):
        row = rows[graph.ids[i].as_py()]
        rate = 1.1 if row[7] == "Euro" else 1.0
        assert graph.log_usd[i] == pytest.approx(
            np.log1p(float(row[6]) * rate) / gnn_data.LOG_USD_SCALE, rel=1e-6
        )


def test_every_edge_gets_the_split_of_its_minute(graphs):
    graph, _ = graphs
    codes = graph.split_codes(CUTOFFS)
    names = {v: k for k, v in gnn_data.SPLIT_CODES.items()}
    for i in range(len(graph)):
        when = CUTOFFS.start + timedelta(minutes=int(graph.minute[i] - _minute(CUTOFFS.start)))
        assert names.get(int(codes[i])) == CUTOFFS.split_of(when)


def test_neighbourhoods_hold_only_strictly_earlier_edges_in_the_window(graphs):
    graph, _ = graphs
    sampler = TemporalSampler(graph, fanout=((4, 4), (3, 3)), window_min=1_440)
    seeds = np.arange(len(graph))
    sub = sampler.sample(seeds)
    seed_of_edge = sub.node_seed[sub.edge_index[0]]
    assert (seed_of_edge == sub.node_seed[sub.edge_index[1]]).all()  # disjoint subgraphs
    seed_minute = graph.minute[seeds[seed_of_edge]]
    neighbours = np.arange(sub.edge_index.shape[1]) >= len(seeds)
    assert (graph.minute[sub.edge_id[neighbours]] < seed_minute[neighbours]).all()
    assert (graph.minute[sub.edge_id[neighbours]] >= seed_minute[neighbours] - 1_440).all()
    assert (sub.edge_age[neighbours] >= 1).all() and (sub.edge_age[: len(seeds)] == 0).all()
    assert (sub.edge_id[: len(seeds)] == seeds).all()
    # The two transfers of the same minute between P0 and P1 do not see each other.
    amounts = np.log1p(np.array([51.25, 61.25])) / gnn_data.LOG_USD_SCALE
    same = np.flatnonzero(np.isclose(graph.log_usd[:, None], amounts[None, :], rtol=1e-6).any(1))
    assert len(same) == 2
    for s in same:
        mine = sub.edge_id[seed_of_edge == s]
        assert set(mine) == {s}


def test_each_node_keeps_its_most_recent_edges(graphs):
    graph, _ = graphs
    sampler = TemporalSampler(graph, fanout=((3, 2),), window_min=10_000)
    for s in range(0, len(graph), 11):
        sub = sampler.sample(np.array([s]))
        got = set(sub.edge_id[1:])
        t = graph.minute[s]
        expected = set()
        for node in {graph.src[s], graph.dst[s]}:
            for k, ends in ((3, graph.src), (2, graph.dst)):
                mine = np.flatnonzero(
                    (ends == node) & (graph.minute < t) & (graph.minute >= t - 10_000)
                )
                expected |= set(mine[::-1][:k])  # edges are in time order
        assert got == expected


def test_ego_flags_and_ports(graphs):
    graph, _ = graphs
    sub = TemporalSampler(graph).sample(np.arange(len(graph)))
    assert (sub.ego[sub.root_src, 0] == 1).all() and (sub.ego[sub.root_dst, 1] == 1).all()
    assert sub.ego[:, 0].sum() == len(sub.seeds)
    # Parallel edges share a port, distinct counterparties get distinct ones.
    frame = pd.DataFrame({"src": sub.edge_index[0], "dst": sub.edge_index[1], "port": sub.in_port})
    assert (frame.groupby(["dst", "src"])["port"].nunique() == 1).all()
    per_receiver = frame.drop_duplicates(["dst", "src"]).groupby("dst")["port"]
    assert (per_receiver.nunique() == per_receiver.size()).all()
    assert (per_receiver.max() == per_receiver.size() - 1).all()


def test_ports_follow_the_first_transfer():
    #          edge: 0  1  2  3  4
    src = np.array([5, 6, 5, 7, 6])
    dst = np.array([1, 1, 1, 1, 2])
    minute = np.array([30, 10, 5, 20, 1])
    in_port, out_port = gnn_data._ports(src, dst, minute)
    assert list(in_port) == [0, 1, 0, 2, 0]  # at 1: 5 first (minute 5), then 6, then 7
    assert list(out_port) == [0, 1, 0, 0, 0]  # at 6: 1 (minute 10) after 2 (minute 1)


def test_inputs_up_to_a_cut_ignore_every_later_row(graphs):
    original, changed = graphs
    cut = _minute(CUT)
    before = np.flatnonzero(original.minute <= cut)
    assert len(before) > 300
    # Edges and nodes up to the cut have the same numbers in both graphs.
    assert original.ids.slice(0, len(before)).equals(changed.ids.slice(0, len(before)))
    for name in ("minute", "src", "dst", "log_usd", "fmt", "paid", "received", "cross_bank"):
        assert np.array_equal(getattr(original, name)[before], getattr(changed, name)[before])
    a = TemporalSampler(original).sample(before)
    b = TemporalSampler(changed).sample(before)
    for name in ("edge_index", "edge_id", "edge_age", "in_port", "out_port", "ego", "root_src"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    # The later rows did change: the comparison is not vacuous.
    n = len(before)
    assert not original.ids.slice(n).equals(changed.ids.slice(n))
    assert not np.array_equal(original.log_usd[n : n + 50], changed.log_usd[n : n + 50])


def test_the_graph_is_built_without_a_label_column(graphs):
    _, changed = graphs  # read from a silver table with no is_laundering column
    assert len(changed) > 0
    assert "is_laundering" not in gnn_data.INPUT_COLUMNS


INPUT_CODE = (
    gnn_data.read_transactions,
    gnn_data.read_usd_rates,
    gnn_data.build_graph,
    gnn_data._rate_lookup,
    gnn_data._codes,
    gnn_data._node_numbers,
    gnn_data.load_graph,
    gnn_data.TemporalSampler,
    gnn_data._ports,
    gnn_data._port,
)


@pytest.mark.parametrize("code", INPUT_CODE, ids=lambda c: c.__name__)
def test_input_code_names_no_label(code):
    tree = ast.parse(inspect.getsource(code).strip())
    used = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    } | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    used |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    forbidden = {"is_laundering", "pattern_transactions", "laundering_patterns", "typology"}
    assert not {u for u in used if any(f in u for f in forbidden)} - _docstrings(tree)


def _docstrings(tree) -> set[str]:
    return {
        node.body[0].value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.ClassDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }


def test_unknown_currencies_and_formats_get_their_own_code():
    rows = made_up_rows()[:5]
    table = silver_table(rows)
    table = table.set_column(
        table.column_names.index("payment_currency"),
        "payment_currency",
        pa.array(["Doubloon"] + [r[7] for r in rows[1:]]),
    )
    graph = build_graph(table, made_up_rates())
    first = int(np.flatnonzero(graph.ids.to_numpy(zero_copy_only=False) == rows[0][0])[0])
    assert graph.paid[first] == len(gnn_data.CURRENCIES)
    assert graph.log_usd[first] == 0.0  # no rate: no dollar amount


def test_a_saved_graph_reads_back_the_same(graphs, tmp_path):
    graph, _ = graphs
    graph.save(tmp_path / "graph.npz")
    again = gnn_data.Graph.load(tmp_path / "graph.npz")
    assert again.ids.equals(graph.ids) and again.n_nodes == graph.n_nodes
    for name in ("minute", "src", "dst", "log_usd", "fmt", "paid", "received", "cross_bank"):
        assert np.array_equal(getattr(again, name), getattr(graph, name))


@pytest.fixture
def spark_session(request):
    """The shared SparkSession, or a skip where there is no Java (the gnn image has none)."""
    if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
        pytest.skip("Spark needs Java")
    return request.getfixturevalue("spark")


def test_unit_frames_match_the_units_of_splits(spark_session, tmp_path):
    """The pandas units equal ``fincrime.splits``' Spark units on the made-up rows."""
    spark = spark_session
    from fincrime.splits import account_labels, attempt_labels

    from .conftest import PATTERN_TRANSACTIONS_SCHEMA, SILVER_TRANSACTIONS_SCHEMA

    rows = made_up_rows()
    ids = [r[0] for r in rows]
    patterns = pa.table(
        {
            "transaction_id": ids[5:40:3] + ids[300:320:4],
            "attempt_id": [i // 3 for i in range(12)] + [100 + i for i in range(5)],
            "typology": ["FAN-OUT"] * 12 + ["CYCLE"] * 5,
        }
    )
    paths = write_lake(tmp_path / "data", rows, patterns=patterns)
    graph = gnn_data.load_graph(paths)
    codes = graph.split_codes(CUTOFFS)
    label_of = {r[0]: r[11] for r in rows}
    labels = np.array([label_of[i] for i in graph.ids.to_pylist()], dtype=np.int8)
    score = np.random.default_rng(0).random(len(graph)).astype(np.float32)
    accounts, attempts = gnn_data.unit_frames(graph, codes, labels, {"score": score}, patterns)

    frame = spark.createDataFrame(rows, SILVER_TRANSACTIONS_SCHEMA)
    by_id = dict(zip(graph.ids.to_pylist(), score.tolist(), strict=True))
    flagged = spark.createDataFrame(
        [(i, by_id[i] >= 0.6) for i in ids], "transaction_id string, flag boolean"
    )
    frame = frame.join(flagged, "transaction_id")
    expected = account_labels(frame, CUTOFFS, flag="flag").toPandas()
    got = accounts.assign(flag=accounts["score"] >= 0.6)
    for split in ("train", "validation", "test", "tail"):
        e = expected[expected["split"] == split]
        g = got[got["split"] == split]
        assert len(e) == len(g)
        assert e["is_laundering"].sum() == g["is_laundering"].sum()
        assert e["flag"].sum() == g["flag"].sum()
    pattern_frame = spark.createDataFrame(patterns.to_pylist(), PATTERN_TRANSACTIONS_SCHEMA)
    expected = attempt_labels(frame, pattern_frame, CUTOFFS, flag="flag").toPandas()
    got = attempts.assign(detected=attempts["score"] >= 0.6)
    for split in ("train", "validation", "test", "tail"):
        e = expected[expected["split"] == split]
        g = got[got["split"] == split]
        assert len(e) == len(g)
        assert e["detected"].sum() == g["detected"].sum()
        assert sorted(e["typology"]) == sorted(g["typology"])
