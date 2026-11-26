"""Inputs of the graph neural network challenger, with numpy and pyarrow (no Spark, no torch).

The model (``fincrime.gnn_model``) classifies transactions, the edges of the account graph.
This module builds what it reads:

* ``build_graph``: one edge per transaction of the silver table, ordered by time, with its two
  accounts as integer nodes and the fields the edge features come from (US-dollar amount,
  payment format, both currencies, cross-bank, hour). It reads the transactions through
  ``INPUT_COLUMNS``, which leave out the label, and never reads the patterns file;
* ``TemporalSampler``: the neighbourhood of a transaction at minute ``t`` is made of
  transactions **strictly before** ``t`` and at most ``window_min`` minutes old: rows of the
  same minute do not see each other (the tie rule of ``fincrime.features``). Each node keeps its
  most recent ``fanout`` incoming and outgoing transactions per hop (two hops by default), one
  disjoint subgraph per transaction, as PyTorch Geometric's ``LinkNeighborLoader`` does with
  the temporal ``last`` strategy and ``disjoint=True``, but with a strict inequality and without
  its compiled sampling extension;
* ``unit_frames``: the account and attempt scores of ``fincrime.splits``' units, from the scores
  of every transaction, as ``fincrime.model.unit_scores`` computes them with Spark.

**Monitoring, not transduction.** In Altman et al. (2023) the validation graph holds the train
and validation transactions and the test graph all of them, so a test transaction's
neighbourhood includes test transactions that happen after it. A monitoring system scores a
transaction when it arrives: here every neighbourhood is in the transaction's past, whatever
the split, and the past of a test transaction includes earlier test transactions (their fields,
never their labels).

**Fixed encodings.** Currencies and payment formats are coded from fixed lists, and amounts and
ages are scaled by constants, so that no input of a transaction depends on later rows (a test
changes every row after a cut-off and checks that earlier scores do not move).
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.scenarios import PAYMENT_FORMATS
from fincrime.splits import SplitCutoffs

# The transaction fields the inputs are built from; the label is not one of them.
INPUT_COLUMNS = (
    "transaction_id",
    "timestamp",
    "sender_bank_id",
    "sender_account",
    "receiver_bank_id",
    "receiver_account",
    "amount_paid",
    "payment_currency",
    "receiving_currency",
    "payment_format",
)
SIDES = ("sender", "receiver")
# Read dictionary-encoded: a handful of distinct values each.
DICTIONARY_COLUMNS = ("payment_currency", "receiving_currency", "payment_format")
# The fifteen currencies of AMLworld; anything else gets the code after the last.
CURRENCIES = (
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
)
FORMATS = PAYMENT_FORMATS
WINDOW_MIN = 7 * 1_440
# Most recent transactions kept per node, direction and hop: (outgoing, incoming) per hop.
FANOUT = ((20, 20), (10, 10))
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2, "tail": 3}
# Scale of the log of a US-dollar amount: log1p of the largest AMLworld amounts is about 28.
LOG_USD_SCALE = 10.0


class GraphError(RuntimeError):
    """The graph cannot be built (no transactions, an unpriced currency table)."""


def _codes(values: pa.ChunkedArray | pa.Array, vocabulary: Sequence[str]) -> np.ndarray:
    """Index of each value in ``vocabulary``; ``len(vocabulary)`` for anything else (or null).

    Dictionary-encoded chunks are mapped through their dictionary, without decoding them.
    """
    vocab = pa.array(list(vocabulary), pa.string())
    unknown = len(vocabulary)
    chunks = values.chunks if isinstance(values, pa.ChunkedArray) else [values]
    out = [np.empty(0, np.int8)]
    for chunk in chunks:
        if pa.types.is_dictionary(chunk.type):
            mapping = pc.fill_null(pc.index_in(chunk.dictionary, value_set=vocab), unknown)
            mapping = np.append(mapping.to_numpy(zero_copy_only=False), unknown)
            index = pc.fill_null(chunk.indices, len(chunk.dictionary))
            codes = mapping[index.to_numpy(zero_copy_only=False)]
        else:
            codes = pc.fill_null(pc.index_in(chunk, value_set=vocab), unknown)
            codes = codes.to_numpy(zero_copy_only=False)
        out.append(codes.astype(np.int8))
    return np.concatenate(out)


def _node_numbers(table: pa.Table, order: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Sender and receiver nodes of the rows taken in ``order``, numbered as they first appear.

    An account is its (bank id, account number) pair, as ``fincrime.transforms.account_key``
    defines it; the numbers are encoded as integers rather than joined into strings, which
    keeps the larger datasets in memory.
    """
    accounts = pa.concat_arrays(
        [table[f"{side}_account"].combine_chunks().cast(pa.string()) for side in SIDES]
    )
    number = pc.dictionary_encode(accounts).indices.to_numpy(zero_copy_only=False)
    del accounts
    n = table.num_rows
    keys = np.empty(2 * n, dtype=np.int64)
    for offset, side in enumerate(SIDES):
        bank = table[f"{side}_bank_id"].to_numpy().astype(np.int64)
        keys[offset::2] = ((bank << 32) | number[offset * n : (offset + 1) * n])[order]
    del number
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    del keys
    rank = np.empty(len(first), dtype=np.int32)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first), dtype=np.int32)
    nodes = rank[inverse.ravel()]
    return nodes[0::2].copy(), nodes[1::2].copy(), len(first)


@dataclass
class Graph:
    """Every transaction as a directed edge sender -> receiver, ordered by (minute, id).

    Nodes are numbered in the order they first appear, and edges in time order, so the
    numbering of the rows before any minute does not depend on the rows after it.
    """

    ids: pa.Array  # transaction_id
    minute: np.ndarray  # int64, minutes since the epoch
    src: np.ndarray  # int32 sender node
    dst: np.ndarray  # int32 receiver node
    log_usd: np.ndarray  # float32, log1p(US dollars paid) / LOG_USD_SCALE
    fmt: np.ndarray  # int8 code in FORMATS
    paid: np.ndarray  # int8 code in CURRENCIES
    received: np.ndarray  # int8 code in CURRENCIES
    cross_bank: np.ndarray  # bool
    n_nodes: int

    def __len__(self) -> int:
        return len(self.minute)

    @property
    def hour(self) -> np.ndarray:
        return ((self.minute % 1_440) // 60).astype(np.int8)

    def split_codes(self, cutoffs: SplitCutoffs) -> np.ndarray:
        """``SPLIT_CODES`` of every edge from its minute; -1 outside every split."""
        out = np.full(len(self), -1, dtype=np.int8)
        for name, (low, high) in cutoffs.bounds().items():
            lo, hi = _minute_of(low), _minute_of(high)
            out[(self.minute >= lo) & (self.minute < hi)] = SPLIT_CODES[name]
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "ids"}
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, **arrays)
        pq.write_table(pa.table({"transaction_id": self.ids}), path.with_suffix(".ids.parquet"))
        partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Graph":
        with np.load(path) as data:
            arrays: dict[str, Any] = {k: data[k] for k in data.files}
        arrays["n_nodes"] = int(arrays["n_nodes"])
        ids = pq.read_table(path.with_suffix(".ids.parquet"))["transaction_id"].combine_chunks()
        return cls(ids=ids, **arrays)


def _minute_of(when: datetime) -> int:
    return int((when - datetime(1970, 1, 1)).total_seconds() // 60)


def read_transactions(paths: DatasetPaths) -> pa.Table:
    """The silver transactions' ``INPUT_COLUMNS`` (the label is never read); the few-valued
    text columns stay dictionary-encoded."""
    form = pds.ParquetFileFormat(
        read_options=pds.ParquetReadOptions(dictionary_columns=set(DICTIONARY_COLUMNS))
    )
    dataset = pds.dataset(paths.silver("transactions"), format=form, partitioning="hive")
    return dataset.to_table(columns=list(INPUT_COLUMNS))


def read_usd_rates(paths: DatasetPaths) -> pa.Table:
    """The gold US-dollar rates of ``fincrime.fx`` (currency, transaction_date, usd_per_unit)."""
    location = paths.profile_table("fx_rates")
    if not location.exists():
        raise GraphError(f"{location} not found; run: fincrime profile --dataset ...")
    return pq.read_table(location, columns=["currency", "transaction_date", "usd_per_unit"])


def build_graph(transactions: pa.Table, rates: pa.Table) -> Graph:
    """The graph of ``transactions`` (``INPUT_COLUMNS``), priced at ``rates``."""
    missing = set(INPUT_COLUMNS) - set(transactions.column_names)
    if missing:
        raise GraphError(f"transactions lack {sorted(missing)}")
    if transactions.num_rows == 0:
        raise GraphError("no transactions")
    table = transactions.select(list(INPUT_COLUMNS))
    stamp = pc.cast(table["timestamp"], pa.timestamp("ns"))
    minute = pc.cast(stamp, pa.int64()).to_numpy(zero_copy_only=False) // 60_000_000_000
    order = pc.sort_indices(
        pa.table({"minute": minute, "id": table["transaction_id"]}),
        sort_keys=[("minute", "ascending"), ("id", "ascending")],
    ).to_numpy()
    minute = minute[order]
    src, dst, n_nodes = _node_numbers(table, order)
    paid = _codes(table["payment_currency"], CURRENCIES)[order]
    usd = pc.cast(table["amount_paid"], pa.float64()).to_numpy(zero_copy_only=False)[order]
    usd = usd * _rate_lookup(rates, paid, minute // 1_440)
    sender_bank = table["sender_bank_id"].to_numpy()
    return Graph(
        ids=table["transaction_id"].take(pa.array(order)).combine_chunks(),
        minute=minute.astype(np.int64),
        src=src,
        dst=dst,
        log_usd=(np.log1p(np.nan_to_num(usd, nan=0.0)) / LOG_USD_SCALE).astype(np.float32),
        fmt=_codes(table["payment_format"], FORMATS)[order],
        paid=paid,
        received=_codes(table["receiving_currency"], CURRENCIES)[order],
        cross_bank=(sender_bank != table["receiver_bank_id"].to_numpy())[order],
        n_nodes=n_nodes,
    )


def _rate_lookup(rates: pa.Table, codes: np.ndarray, day: np.ndarray) -> np.ndarray:
    """US dollars per unit of currency ``codes`` on ``day`` (days since the epoch); NaN where
    the table has no rate."""
    r_code = _codes(rates["currency"], CURRENCIES).astype(np.int64)
    r_day = pc.cast(rates["transaction_date"], pa.int32()).to_numpy(zero_copy_only=False)
    r_value = pc.fill_null(pc.cast(rates["usd_per_unit"], pa.float64()), np.nan)
    r_value = r_value.to_numpy(zero_copy_only=False)
    first = int(min(day.min(), r_day.min()))
    width = int(max(day.max(), r_day.max())) - first + 1
    grid = np.full((len(CURRENCIES) + 1, width), np.nan)
    grid[r_code, r_day - first] = r_value
    return grid[codes.astype(np.int64), day - first]


def load_graph(paths: DatasetPaths, cache: Path | None = None) -> Graph:
    """The dataset's graph, built from silver and the gold rates, or read from ``cache``."""
    if cache is not None and cache.exists():
        return Graph.load(cache)
    graph = build_graph(read_transactions(paths), read_usd_rates(paths))
    if cache is not None:
        graph.save(cache)
    return graph


# Sampling ------------------------------------------------------------------------------------


@dataclass
class Subgraphs:
    """The disjoint neighbourhoods of a batch of seed transactions.

    Edges ``0 .. len(seeds) - 1`` are the seeds themselves; ``edge_index`` holds local node
    numbers (sender row 0, receiver row 1), ``edge_id`` the edges of the ``Graph``.
    """

    seeds: np.ndarray  # int64 seed edges
    edge_index: np.ndarray  # int64 (2, E)
    edge_id: np.ndarray  # int64 (E,)
    edge_age: np.ndarray  # int64 (E,), minutes before the seed's minute (0 for the seed)
    in_port: np.ndarray  # int64 (E,): rank of the sender among the receiver's senders
    out_port: np.ndarray  # int64 (E,): rank of the receiver among the sender's receivers
    node_seed: np.ndarray  # int64 (N,), the seed each local node belongs to
    ego: np.ndarray  # int8 (N, 2): the node is the seed's sender / receiver
    root_src: np.ndarray  # int64 (B,), local node of each seed's sender
    root_dst: np.ndarray  # int64 (B,)

    @property
    def n_nodes(self) -> int:
        return len(self.node_seed)


class TemporalSampler:
    """Neighbourhoods made of earlier transactions only (see the module docstring)."""

    def __init__(
        self,
        graph: Graph,
        fanout: Sequence[Sequence[int]] = FANOUT,
        window_min: int = WINDOW_MIN,
    ):
        self.graph = graph
        self.fanout = tuple((int(o), int(i)) for o, i in fanout)
        self.window_min = int(window_min)
        self._base = int(graph.minute.min()) - self.window_min - 1
        rel = (graph.minute - self._base).astype(np.int64)
        if rel.max() >= 2**31:
            raise GraphError("the data span too many minutes")
        self._rel = rel
        # Edges by (node, minute, edge): every node's transactions as one sorted run.
        self._out = np.argsort(graph.src, kind="stable")
        self._in = np.argsort(graph.dst, kind="stable")
        self._out_key = (graph.src[self._out].astype(np.int64) << 32) | rel[self._out]
        self._in_key = (graph.dst[self._in].astype(np.int64) << 32) | rel[self._in]

    def _last(
        self, nodes: np.ndarray, t_rel: np.ndarray, k: int, outgoing: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """The (query row, edge) pairs of each node's ``k`` most recent edges in
        ``[t - window, t)``, most recent first."""
        if k <= 0 or len(nodes) == 0:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        keys, order = (self._out_key, self._out) if outgoing else (self._in_key, self._in)
        node = nodes.astype(np.int64) << 32
        hi = np.searchsorted(keys, node | t_rel, side="left")
        lo = np.searchsorted(keys, node | np.maximum(t_rel - self.window_min, 0), side="left")
        positions = hi[:, None] - 1 - np.arange(k)[None, :]
        valid = positions >= lo[:, None]
        rows = np.broadcast_to(np.arange(len(nodes))[:, None], positions.shape)[valid]
        return rows.astype(np.int64), order[positions[valid]].astype(np.int64)

    def sample(self, seeds: np.ndarray) -> Subgraphs:
        g = self.graph
        seeds = np.asarray(seeds, dtype=np.int64)
        b = len(seeds)
        t_rel = self._rel[seeds]
        u, v = g.src[seeds].astype(np.int64), g.dst[seeds].astype(np.int64)
        n_total = np.int64(g.n_nodes)

        # Frontier: (seed, node) pairs to expand; visited: every pair already reached.
        frontier_seed = np.r_[np.arange(b), np.arange(b)]
        frontier_node = np.r_[u, v]
        visited = np.unique(frontier_seed * n_total + frontier_node)
        frontier = visited
        edge_keys = [np.arange(b, dtype=np.int64) * len(g) + seeds]
        for k_out, k_in in self.fanout:
            f_seed, f_node = frontier // n_total, frontier % n_total
            hop_seed, hop_edge, hop_other = [], [], []
            for k, outgoing in ((k_out, True), (k_in, False)):
                rows, edges = self._last(f_node, t_rel[f_seed], k, outgoing)
                hop_seed.append(f_seed[rows])
                hop_edge.append(edges)
                hop_other.append((g.dst if outgoing else g.src)[edges].astype(np.int64))
            s, e, o = np.concatenate(hop_seed), np.concatenate(hop_edge), np.concatenate(hop_other)
            edge_keys.append(s * len(g) + e)
            reached = np.unique(s * n_total + o)
            frontier = np.setdiff1d(reached, visited, assume_unique=True)
            visited = np.union1d(visited, reached)

        # Every sampled edge once per seed; the seeds come first.
        keys = np.concatenate(edge_keys)
        _, first = np.unique(keys, return_index=True)
        first.sort()
        keys = keys[first]
        edge_seed, edge_id = keys // len(g), keys % len(g)
        node_keys = np.r_[
            edge_seed * n_total + g.src[edge_id], edge_seed * n_total + g.dst[edge_id]
        ]
        local_keys, inverse = np.unique(node_keys, return_inverse=True)
        inverse = inverse.reshape(2, -1)
        node_seed, node = local_keys // n_total, local_keys % n_total
        ego = np.stack([node == u[node_seed], node == v[node_seed]], axis=1).astype(np.int8)
        age = (t_rel[edge_seed] - self._rel[edge_id]).astype(np.int64)
        in_port, out_port = _ports(inverse[0], inverse[1], self._rel[edge_id])
        return Subgraphs(
            seeds=seeds,
            edge_index=inverse.astype(np.int64),
            edge_id=edge_id.astype(np.int64),
            edge_age=age,
            in_port=in_port,
            out_port=out_port,
            node_seed=node_seed.astype(np.int64),
            ego=ego,
            root_src=inverse[0, :b].astype(np.int64),
            root_dst=inverse[1, :b].astype(np.int64),
        )


def _ports(src: np.ndarray, dst: np.ndarray, minute: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Port numbers (Egressy et al. 2024): at each node, its counterparties are numbered in the
    order of their first transaction with it in the subgraph (ties by local number); parallel
    edges share a port. Returns the receiver's port of each edge's sender (``in_port``) and the
    sender's port of its receiver (``out_port``)."""
    return _port(dst, src, minute), _port(src, dst, minute)


def _port(at: np.ndarray, other: np.ndarray, minute: np.ndarray) -> np.ndarray:
    if len(at) == 0:
        return np.empty(0, np.int64)
    order = np.lexsort((minute, other, at))
    a, o, m = at[order], other[order], minute[order]
    new_pair = np.r_[True, (a[1:] != a[:-1]) | (o[1:] != o[:-1])]
    pair_of = np.cumsum(new_pair) - 1
    starts = np.flatnonzero(new_pair)
    pair_at, pair_other, pair_first = a[starts], o[starts], m[starts]
    pair_order = np.lexsort((pair_other, pair_first, pair_at))
    ranked_at = pair_at[pair_order]
    block_start = np.r_[0, np.flatnonzero(ranked_at[1:] != ranked_at[:-1]) + 1]
    block = np.repeat(block_start, np.diff(np.r_[block_start, len(ranked_at)]))
    rank = np.empty(len(pair_order), np.int64)
    rank[pair_order] = np.arange(len(pair_order)) - block
    out = np.empty(len(at), np.int64)
    out[order] = rank[pair_of]
    return out


# Units ---------------------------------------------------------------------------------------


def unit_frames(
    graph: Graph,
    split_codes: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    patterns: pa.Table,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accounts and attempts with the highest score of their transactions in each split.

    ``scores`` maps a column name to one score per edge (NaN where not scored), ``labels`` is
    the laundering flag of every edge and ``patterns`` the ``pattern_transactions`` table. The
    frames are those ``fincrime.model.unit_metrics`` reads: an account (sender, or receiver of
    a transfer that is not to itself) is laundering if one of its transactions in the split is,
    and an attempt is present in a split if one of its transactions is.
    """
    names = {code: name for name, code in SPLIT_CODES.items()}
    in_split = split_codes >= 0
    self_transfer = graph.src == graph.dst
    ends = pd.DataFrame(
        {
            "split": np.r_[split_codes, split_codes[~self_transfer]],
            "node": np.r_[graph.src, graph.dst[~self_transfer]],
            "is_laundering": np.r_[labels, labels[~self_transfer]].astype(bool),
            **{c: np.r_[s, s[~self_transfer]] for c, s in scores.items()},
        }
    )
    ends = ends[ends["split"] >= 0]
    accounts = (
        ends.groupby(["split", "node"], sort=False)
        .agg({"is_laundering": "max", **{c: "max" for c in scores}})
        .reset_index()
        .drop(columns="node")
    )
    accounts["split"] = accounts["split"].map(names)

    edge = pc.index_in(patterns["transaction_id"], value_set=graph.ids).to_numpy(
        zero_copy_only=False
    )
    known = ~pd.isna(edge)
    edge = edge[known].astype(np.int64)
    rows = pd.DataFrame(
        {
            "split": split_codes[edge],
            "attempt_id": patterns["attempt_id"].to_numpy(zero_copy_only=False)[known],
            "typology": patterns["typology"].to_numpy(zero_copy_only=False)[known],
            **{c: s[edge] for c, s in scores.items()},
        }
    )
    rows = rows[in_split[edge]]
    attempts = (
        rows.groupby(["split", "attempt_id", "typology"], sort=False)
        .agg({c: "max" for c in scores})
        .reset_index()
        .drop(columns="attempt_id")
    )
    attempts["split"] = attempts["split"].map(names)
    return accounts, attempts
