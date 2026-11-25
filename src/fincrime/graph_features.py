"""Graph features of accounts on snapshot graphs of past transactions, with igraph.

A transaction of day ``d`` is described by its sender's and receiver's place in the graph of
the transfers of the ``lookback_days`` days before ``d``: from midnight of ``d - lookback_days``
to midnight of ``d``, excluded. Every transfer of the snapshot is earlier than every
transaction it describes, so no snapshot feature can see a later row; the transfers of day
``d`` itself before the transaction are left to the history features (``fincrime.history``).
One snapshot per day is what makes this tractable: 18 graphs on HI-Small and 28 on HI-Medium
instead of one per transaction.

Nodes are accounts, edges the distinct (sender, receiver) pairs of the snapshot; self-transfers
are left out, as in ``fincrime.graph``. A trailing window rather than the whole past keeps the
snapshots alike in size from the eighth day on, so a degree means the same in train and test.

Per account and snapshot (``METRICS``):

* ``g_out_deg``, ``g_in_deg``: distinct receivers and senders;
* ``g_pagerank``: PageRank (directed, damping 0.85) times the number of nodes, so that 1 is
  the average account whatever the snapshot's size;
* ``g_core``: k-core number of the undirected simple graph;
* ``g_wcc_size``: nodes in the account's weakly connected component;
* ``g_nbr_in_deg``: mean in-degree of the accounts it pays (do its payees gather funds?);
* ``g_nbr_out_deg``: mean out-degree of the accounts that pay it (do its payers scatter?);
* ``g_mutual``: counterparties it both pays and is paid by.
"""

import igraph as ig
import numpy as np

METRICS = (
    "g_out_deg",
    "g_in_deg",
    "g_pagerank",
    "g_core",
    "g_wcc_size",
    "g_nbr_in_deg",
    "g_nbr_out_deg",
    "g_mutual",
)
DAMPING = 0.85


def snapshot_metrics(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The accounts of a snapshot and their ``METRICS``.

    ``src`` and ``dst`` are the integer ids of the ends of its transfers (repeats and
    self-transfers allowed; they are removed). Returns the sorted node ids and one float32
    array per metric, aligned with them.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    nodes, inverse = np.unique(np.concatenate([src, dst]), return_inverse=True)
    n = len(nodes)
    if n == 0:
        return nodes, {m: np.zeros(0, dtype=np.float32) for m in METRICS}
    u, v = inverse[: len(src)], inverse[len(src) :]
    pairs = np.unique(u * n + v)
    u, v = pairs // n, pairs % n
    out_deg = np.bincount(u, minlength=n).astype(np.float64)
    in_deg = np.bincount(v, minlength=n).astype(np.float64)

    g = ig.Graph(n=n, edges=np.column_stack([u, v]), directed=True)
    pagerank = np.asarray(g.pagerank(directed=True, damping=DAMPING)) * n
    core = np.asarray(g.as_undirected(mode="collapse").coreness(), dtype=np.float64)
    membership = np.asarray(g.connected_components(mode="weak").membership)
    wcc_size = np.bincount(membership)[membership].astype(np.float64)

    reverse = np.isin(pairs, v * n + u)
    mutual = np.bincount(u, weights=reverse, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        nbr_in = np.bincount(u, weights=in_deg[v], minlength=n) / out_deg
        nbr_out = np.bincount(v, weights=out_deg[u], minlength=n) / in_deg
    values = {
        "g_out_deg": out_deg,
        "g_in_deg": in_deg,
        "g_pagerank": pagerank,
        "g_core": core,
        "g_wcc_size": wcc_size,
        "g_nbr_in_deg": np.where(out_deg > 0, nbr_in, np.nan),
        "g_nbr_out_deg": np.where(in_deg > 0, nbr_out, np.nan),
        "g_mutual": mutual,
    }
    return nodes, {m: values[m].astype(np.float32) for m in METRICS}


def snapshot_edges(
    day: np.ndarray, src: np.ndarray, dst: np.ndarray, snapshot_day: int, lookback_days: int
) -> tuple[np.ndarray, np.ndarray]:
    """The transfers of the snapshot of ``snapshot_day``: days ``[snapshot_day - lookback_days,
    snapshot_day)``, as day numbers."""
    mask = (day >= snapshot_day - lookback_days) & (day < snapshot_day)
    return src[mask], dst[mask]
