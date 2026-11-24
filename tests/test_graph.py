import pytest
from pyspark.sql import functions as F

from fincrime import graph
from fincrime.transforms import account_key, party_key


def test_account_key_is_the_unpadded_bank_and_the_account(spark):
    df = spark.createDataFrame(
        [(70, "10000A010"), (4322, "10000A010"), (70, "10000A010")], "bank_id int, account string"
    )
    keys = [
        r.k for r in df.select(account_key(F.col("bank_id"), F.col("account")).alias("k")).collect()
    ]
    # The same account number at two banks is two accounts; the same pair is one.
    assert keys == ["70:10000A010", "4322:10000A010", "70:10000A010"]


def test_party_keys_of_a_transaction(silver_transactions):
    row = (
        silver_transactions(
            dict(transaction_id="t", sender=(70, "10000A010"), receiver=(4322, "10000A010"))
        )
        .select(party_key("sender").alias("s"), party_key("receiver").alias("r"))
        .first()
    )
    assert (row.s, row.r) == ("70:10000A010", "4322:10000A010")


@pytest.fixture
def star(silver_transactions):
    """A sends to B twice and to C once, C sends to A, and B pays itself (a loop)."""
    a, b, c = (1, "A"), (1, "B"), (2, "C")
    return graph.with_party_keys(
        silver_transactions(
            dict(transaction_id="t1", sender=a, receiver=b, laundering=True),
            dict(transaction_id="t2", sender=a, receiver=b),
            dict(transaction_id="t3", sender=a, receiver=c),
            dict(transaction_id="t4", sender=c, receiver=a),
            dict(transaction_id="t5", sender=b, receiver=b),
        )
    )


def test_degrees_count_distinct_counterparties_without_loops(star):
    activity = {r.account_key: r for r in graph.account_activity(star).collect()}
    a, b, c = activity["1:A"], activity["1:B"], activity["2:C"]
    assert (a.out_degree, a.in_degree, a.sent, a.received) == (2, 1, 3, 1)
    assert (b.out_degree, b.in_degree, b.sent, b.received, b.self_transfers) == (0, 1, 0, 2, 1)
    assert (c.out_degree, c.in_degree) == (1, 1)
    # A sent and B received the laundering transfer; C touched none.
    assert [a.is_laundering_account, b.is_laundering_account, c.is_laundering_account] == [
        True,
        True,
        False,
    ]


def test_undirected_edges_merge_both_directions(star):
    edges = sorted(tuple(r) for r in graph.undirected_edges(star).collect())
    assert edges == [("1:A", "1:B"), ("1:A", "2:C")]


def components_of(spark, nodes, edges):
    node_df = spark.createDataFrame([(n,) for n in nodes], "account_key string")
    edge_df = spark.createDataFrame(edges, "a string, b string")
    result = graph.weakly_connected_components(node_df, edge_df).collect()
    groups: dict[int, set[str]] = {}
    for row in result:
        groups.setdefault(row.component, set()).add(row.account_key)
    return sorted((sorted(g) for g in groups.values()), key=len, reverse=True)


def test_components_of_a_long_path_a_cycle_and_an_isolated_node(spark):
    # A path whose node names are shuffled relative to their hash order, so that convergence
    # needs several rounds, plus a three-node cycle and a node with no edges.
    path = [f"p{(i * 7) % 30:02d}" for i in range(30)]
    edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
    edges += [("c1", "c2"), ("c2", "c3"), ("c3", "c1")]
    nodes = [*path, "c1", "c2", "c3", "lonely"]
    assert components_of(spark, nodes, edges) == [sorted(path), ["c1", "c2", "c3"], ["lonely"]]


def test_components_ignore_direction_and_duplicate_edges(spark):
    edges = [("x", "y"), ("y", "x"), ("z", "y"), ("x", "y")]
    assert components_of(spark, ["x", "y", "z"], edges) == [["x", "y", "z"]]
