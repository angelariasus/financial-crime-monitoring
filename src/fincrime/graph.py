"""The transaction graph: accounts as nodes, transfers as directed edges.

A node is an account, identified by ``transforms.account_key`` (bank id and account number).
Self-transfers (sender = receiver) are loops: they are counted apart and left out of degrees
and components, because they connect an account to no one.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from fincrime.transforms import party_key

# Weakly connected components converge in a few rounds on these graphs; this is a safety net.
MAX_COMPONENT_ROUNDS = 50


class GraphError(RuntimeError):
    """A graph computation could not complete (hash collision, no convergence)."""


def with_party_keys(transactions: DataFrame) -> DataFrame:
    """Add ``sender_key`` and ``receiver_key`` (``account_key`` of each end)."""
    return transactions.withColumn("sender_key", party_key("sender")).withColumn(
        "receiver_key", party_key("receiver")
    )


def account_activity(transactions: DataFrame) -> DataFrame:
    """One row per account that sends or receives, from transactions with party keys.

    ``out_degree`` and ``in_degree`` count distinct counterparties (self excluded); ``sent``
    and ``received`` count transfers to and from other accounts; ``self_transfers`` the loops;
    ``laundering_sent`` and ``laundering_received`` the laundering transfers at each end
    (loops included).
    """
    is_self = F.col("sender_key") == F.col("receiver_key")
    laundering = F.col("is_laundering").cast("long")
    sent = transactions.groupBy(F.col("sender_key").alias("account_key")).agg(
        F.count_distinct(F.when(~is_self, F.col("receiver_key"))).alias("out_degree"),
        F.sum((~is_self).cast("long")).alias("sent"),
        F.sum(is_self.cast("long")).alias("self_transfers"),
        F.sum(laundering).alias("laundering_sent"),
    )
    received = transactions.groupBy(F.col("receiver_key").alias("account_key")).agg(
        F.count_distinct(F.when(~is_self, F.col("sender_key"))).alias("in_degree"),
        F.sum((~is_self).cast("long")).alias("received"),
        F.sum(laundering).alias("laundering_received"),
    )
    counts = ("out_degree", "sent", "self_transfers", "laundering_sent")
    counts += ("in_degree", "received", "laundering_received")
    return (
        sent.join(received, on="account_key", how="full")
        .fillna(0, subset=list(counts))
        .withColumn(
            "is_laundering_account",
            (F.col("laundering_sent") + F.col("laundering_received")) > 0,
        )
    )


def undirected_edges(transactions: DataFrame) -> DataFrame:
    """Distinct pairs of accounts that transacted, either way: ``(a, b)`` with ``a < b``."""
    a, b = F.col("sender_key"), F.col("receiver_key")
    return (
        transactions.where(a != b)
        .select(F.least(a, b).alias("a"), F.greatest(a, b).alias("b"))
        .distinct()
    )


def _large_star(edges: DataFrame) -> DataFrame:
    """Link every node to the smallest node of its neighbourhood, for neighbours above it."""
    both = edges.unionByName(edges.select(F.col("v").alias("u"), F.col("u").alias("v")))
    smallest = both.groupBy("u").agg(F.least(F.min("v"), F.col("u")).alias("m"))
    return (
        both.join(smallest, on="u")
        .where(F.col("v") > F.col("u"))
        .select(F.col("v").alias("u"), F.col("m").alias("v"))
        .distinct()
    )


def _small_star(edges: DataFrame) -> DataFrame:
    """Link a node and its smaller neighbours to the smallest of them."""
    down = edges.select(F.greatest("u", "v").alias("u"), F.least("u", "v").alias("v")).distinct()
    smallest = down.groupBy("u").agg(F.min("v").alias("m"))
    linked = down.join(smallest, on="u").select(F.col("v").alias("u"), F.col("m").alias("v"))
    return (
        linked.unionByName(smallest.select("u", F.col("m").alias("v")))
        .where(F.col("u") != F.col("v"))
        .distinct()
    )


def weakly_connected_components(nodes: DataFrame, edges: DataFrame) -> DataFrame:
    """Component of every node, ignoring edge direction.

    ``nodes`` has ``account_key``; ``edges`` has ``a`` and ``b`` (account keys). Returns
    ``account_key`` and ``component`` (a long, the same for every node of a component).

    The algorithm is the alternating large-star / small-star of Kiveris et al., "Connected
    Components in MapReduce and Beyond" (SoCC 2014): it rewires edges towards the smallest node
    id of each component until every component is a star around that node, in O(log^2 n)
    rounds, where label propagation would need as many rounds as the graph's diameter. Nodes
    are numbered by a 64-bit hash of their key; a collision is detected and raises.
    """
    ids = nodes.select("account_key").distinct().withColumn("id", F.xxhash64("account_key"))
    ids = ids.localCheckpoint()
    if ids.select("id").distinct().count() != ids.count():
        raise GraphError("two account keys hash to the same node id")
    edge_ids = (
        edges.join(ids.withColumnRenamed("account_key", "a"), on="a")
        .select(F.col("id").alias("u"), "b")
        .join(ids.withColumnRenamed("account_key", "b"), on="b")
        .select("u", F.col("id").alias("v"))
        .where(F.col("u") != F.col("v"))
        .distinct()
        .localCheckpoint()
    )
    current = edge_ids
    for _ in range(MAX_COMPONENT_ROUNDS):
        rewired = _small_star(_large_star(current)).localCheckpoint()
        unchanged = (
            rewired.count() == current.count()
            and rewired.join(current, on=["u", "v"], how="left_anti").isEmpty()
        )
        current = rewired
        if unchanged:
            break
    else:
        raise GraphError(f"components did not converge in {MAX_COMPONENT_ROUNDS} rounds")
    # Converged: every edge links a node to its component's smallest id; that id is the root.
    roots = current.groupBy("u").agg(F.min("v").alias("component"))
    return ids.join(roots, ids["id"] == roots["u"], how="left").select(
        "account_key", F.coalesce("component", "id").alias("component")
    )
