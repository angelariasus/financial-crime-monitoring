"""The graph neural network challenger: transaction classification with PyTorch Geometric.

``fincrime gnn-train --dataset <name>`` builds the transaction graph (``fincrime.gnn_data``),
and trains a two-layer PNA (or GIN) on the train split's labels, in the spirit of the
Multi-GNN of Egressy et al. (2024) that Altman et al. (2023) benchmark on AMLworld:

* **edge classification**: a transaction's score comes from its own edge embedding and the
  embeddings of its two accounts after message passing (the readout of both papers);
* **edge updates**: after each layer, every edge embedding is updated from its two endpoints;
* **reverse message passing**: a separate convolution aggregates each node's incoming and its
  outgoing edges;
* **ego IDs**: the seed transaction's sender and receiver carry a flag, so that a message that
  comes back to them (a cycle, a scatter-gather) is recognisable;
* **port numbers**: every edge carries its rank among the sender's receivers and among the
  receiver's senders in the subgraph, so parallel edges can be told from distinct
  counterparties.

Node features are constant apart from the ego flags (as in the papers, account ids are never
features); edge features are the transaction's own fields (``EDGE_FEATURES``), its age relative
to the seed's minute and its ports.

**Training.** Each epoch draws every laundering train transaction and ``negative_rate`` of the
licit ones afresh; the loss weights laundering ``pos_weight`` times (Altman et al. tune this
weight between 6 and 8). After every epoch the model is scored on a fixed early-stopping set
(every laundering validation transaction and ``validation_negative_rate`` of the others), and
training stops after ``patience`` epochs without a gain in its average precision. The model
of the best epoch is then scored on all of validation, where every operating point of
``fincrime.model`` is fixed, and only then on test and the tail, once.

**Resuming.** The run's state (model, optimiser, epoch, history) is saved after every epoch
under ``data/models/<dataset>/gnn/<run>/``, and the scores of each split as soon as they
exist: the same command, run again, carries on where an interrupted run stopped.
"""

import hashlib
import json
import logging
import math
import os
import shutil
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn

from fincrime import gnn_data, metrics
from fincrime import model as lgbm
from fincrime.datasets import DatasetPaths
from fincrime.gnn_data import (
    CURRENCIES,
    FANOUT,
    FORMATS,
    SPLIT_CODES,
    WINDOW_MIN,
    Graph,
    Subgraphs,
    TemporalSampler,
)
from fincrime.splits import TAIL, TEST, TRAIN, VALIDATION, read_cutoffs

log = logging.getLogger(__name__)
# PyTorch Geometric falls back on PyTorch's own scatter when its optional compiled extension is
# missing, and says so on every call; the image does not install that extension.
warnings.filterwarnings("ignore", message=r".*can be accelerated via the 'torch-scatter'")
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.* is deprecated")

GNN = "gnn"
STACK = "stack"
EXPERIMENT = lgbm.EXPERIMENT
EDGE_FEATURES = (
    "log_amount_usd",
    "age",
    "hour_sin",
    "hour_cos",
    "cross_bank",
    "cross_currency",
    "self_transfer",
    "in_port",
    "out_port",
    "is_seed",
)
NODE_FEATURES = ("constant", "ego_sender", "ego_receiver")
# Ports are scaled by log1p(port) / LOG_PORT_SCALE (a node keeps at most a few dozen edges).
LOG_PORT_SCALE = 4.0
# Minority-class F1 (%) reported by Egressy et al. (2024), arXiv:2306.11586v3, Table 2 (mean of
# five runs); the AMLworld paper's own rows are ``fincrime.model.PAPER_F1``.
MULTI_GNN_F1 = {
    "HI-Small": {"Multi-GIN+EU": 64.79, "Multi-PNA": 64.59, "Multi-PNA+EU": 68.16},
    "HI-Medium": {"Multi-GIN+EU": 58.92, "Multi-PNA": 65.67, "Multi-PNA+EU": 66.48},
}
PAPER_GNN_F1 = {
    "HI-Small": {"GIN": 28.70, "GIN+EU": 47.73, "PNA": 56.77},
    "HI-Medium": {"GIN": 42.30, "GIN+EU": 49.26, "PNA": 59.71},
}


class GNNError(RuntimeError):
    """The GNN cannot be trained (no labels in a split, a run with other settings)."""


@dataclass
class GNNConfig:
    """What a run does; every field is logged to MLflow and fixes the run's checkpoints."""

    arch: str = "pna"
    hidden: int = 64
    layers: int = 2
    fanout: tuple[tuple[int, int], ...] = FANOUT
    window_min: int = WINDOW_MIN
    batch_size: int = 2048
    lr: float = 5e-4
    dropout: float = 0.1
    pos_weight: float = 7.0
    negative_rate: float = 0.25
    validation_negative_rate: float = 0.25
    max_epochs: int = 40
    patience: int = 6
    seed: int = 42
    workers: int = 6

    def key(self) -> str:
        """A digest of everything that changes what training computes."""
        values = {k: v for k, v in asdict(self).items() if k != "workers"}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "GNNConfig":
        values = dict(values)
        values["fanout"] = tuple(tuple(f) for f in values["fanout"])
        return cls(**values)


# Inputs as tensors ---------------------------------------------------------------------------


def edge_inputs(graph: Graph, sub: Subgraphs, window_min: int) -> dict[str, np.ndarray]:
    """The edge and node features of a batch of subgraphs (``EDGE_FEATURES``)."""
    e = sub.edge_id
    angle = 2 * np.pi * graph.hour[e].astype(np.float32) / 24
    continuous = np.stack(
        [
            graph.log_usd[e],
            np.log1p(sub.edge_age) / np.log1p(window_min),
            np.sin(angle),
            np.cos(angle),
            graph.cross_bank[e],
            graph.paid[e] != graph.received[e],
            graph.src[e] == graph.dst[e],
            np.log1p(sub.in_port) / LOG_PORT_SCALE,
            np.log1p(sub.out_port) / LOG_PORT_SCALE,
            np.arange(len(e)) < len(sub.seeds),
        ],
        axis=1,
    ).astype(np.float32)
    nodes = np.concatenate([np.ones((sub.n_nodes, 1), np.float32), sub.ego], axis=1)
    return {
        "x": nodes.astype(np.float32),
        "edge_index": sub.edge_index,
        "continuous": continuous,
        "fmt": graph.fmt[e].astype(np.int64),
        "paid": graph.paid[e].astype(np.int64),
        "received": graph.received[e].astype(np.int64),
        "root_src": sub.root_src,
        "root_dst": sub.root_dst,
    }


class BatchSource(torch.utils.data.Dataset):
    """Batches of seed edges as tensors, sampled in the loader's worker processes."""

    def __init__(
        self,
        sampler: TemporalSampler,
        seeds: np.ndarray,
        batch_size: int,
        targets: np.ndarray | None = None,
    ):
        self.sampler = sampler
        self.seeds = np.asarray(seeds, dtype=np.int64)
        self.batch_size = batch_size
        self.targets = targets

    def __len__(self) -> int:
        return math.ceil(len(self.seeds) / self.batch_size)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        seeds = self.seeds[i * self.batch_size : (i + 1) * self.batch_size]
        sub = self.sampler.sample(seeds)
        arrays = edge_inputs(self.sampler.graph, sub, self.sampler.window_min)
        batch = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}
        if self.targets is not None:
            batch["y"] = torch.from_numpy(self.targets[seeds].astype(np.float32))
        return batch


def loader(source: BatchSource, workers: int) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        source,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=4 if workers else None,
    )


# The model -----------------------------------------------------------------------------------


def _conv(config: GNNConfig, degree: torch.Tensor | None) -> nn.Module:
    from torch_geometric.nn import GINEConv, PNAConv

    h = config.hidden
    if config.arch == "gin":
        mlp = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        return GINEConv(mlp, edge_dim=h)
    if config.arch == "pna":
        return PNAConv(
            h,
            h,
            aggregators=["mean", "min", "max", "std"],
            scalers=["identity", "amplification", "attenuation"],
            deg=degree,
            edge_dim=h,
            towers=1,
            pre_layers=1,
            post_layers=1,
            divide_input=False,
        )
    raise GNNError(f"unknown architecture {config.arch!r}; expected gin or pna")


class EdgeClassifier(nn.Module):
    """Message passing over the subgraphs of ``fincrime.gnn_data``, scored at the seed edges."""

    def __init__(
        self,
        config: GNNConfig,
        in_degree: torch.Tensor | None = None,
        out_degree: torch.Tensor | None = None,
    ):
        super().__init__()
        h = config.hidden
        self.node_in = nn.Linear(len(NODE_FEATURES), h)
        self.edge_in = nn.Linear(len(EDGE_FEATURES), h)
        self.fmt = nn.Embedding(len(FORMATS) + 1, h)
        self.paid = nn.Embedding(len(CURRENCIES) + 1, h)
        self.received = nn.Embedding(len(CURRENCIES) + 1, h)
        self.incoming = nn.ModuleList(_conv(config, in_degree) for _ in range(config.layers))
        self.outgoing = nn.ModuleList(_conv(config, out_degree) for _ in range(config.layers))
        self.combine = nn.ModuleList(nn.Linear(2 * h, h) for _ in range(config.layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(h) for _ in range(config.layers))
        self.edge_update = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, h))
            for _ in range(config.layers)
        )
        self.dropout = nn.Dropout(config.dropout)
        self.readout = nn.Sequential(
            nn.Linear(3 * h, h),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, h // 2),
            nn.ReLU(),
            nn.Linear(h // 2, 1),
        )

    def embed(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """The readout's input of every seed: its sender, its receiver and its own edge."""
        x = self.node_in(batch["x"])
        e = (
            self.edge_in(batch["continuous"])
            + self.fmt(batch["fmt"])
            + self.paid(batch["paid"])
            + self.received(batch["received"])
        )
        index = batch["edge_index"]
        reverse = index.flip(0)
        src, dst = index
        for incoming, outgoing, combine, norm, update in zip(
            self.incoming, self.outgoing, self.combine, self.norms, self.edge_update, strict=True
        ):
            # Each node aggregates its incoming edges and, separately, its outgoing ones.
            merged = torch.cat([incoming(x, index, e), outgoing(x, reverse, e)], dim=1)
            x = x + self.dropout(torch.relu(norm(combine(merged))))
            e = e + self.dropout(update(torch.cat([x[src], x[dst], e], dim=1)))
        seeds = len(batch["root_src"])
        return torch.cat([x[batch["root_src"]], x[batch["root_dst"]], e[:seeds]], dim=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.readout(self.embed(batch)).squeeze(-1)


def degree_histograms(
    sampler: TemporalSampler, seeds: np.ndarray, batch_size: int, batches: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """In- and out-degree histograms of the nodes of a few sampled batches (PNA's scalers)."""
    counts_in, counts_out = [], []
    for i in range(min(batches, math.ceil(len(seeds) / batch_size))):
        sub = sampler.sample(seeds[i * batch_size : (i + 1) * batch_size])
        counts_in.append(np.bincount(sub.edge_index[1], minlength=sub.n_nodes))
        counts_out.append(np.bincount(sub.edge_index[0], minlength=sub.n_nodes))
    out = []
    for counts in (counts_in, counts_out):
        values = np.concatenate(counts)
        out.append(torch.from_numpy(np.bincount(values).astype(np.int64)))
    return out[0], out[1]


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(
    net: EdgeClassifier,
    sampler: TemporalSampler,
    seeds: np.ndarray,
    config: GNNConfig,
    device: torch.device,
    workers: int | None = None,
) -> np.ndarray:
    """The logit of every seed edge, in the order given."""
    net.eval()
    out = []
    source = BatchSource(sampler, seeds, config.batch_size)
    for batch in loader(source, config.workers if workers is None else workers):
        out.append(net(to_device(batch, device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, np.float32)


# Training ------------------------------------------------------------------------------------


def device_of() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def epoch_seeds(
    candidates: np.ndarray, y: np.ndarray, negative_rate: float, seed: int, epoch: int
) -> np.ndarray:
    """Every laundering candidate and ``negative_rate`` of the others, in a random order; a
    new draw each epoch."""
    rng = np.random.default_rng([seed, 10, epoch])
    keep = (y[candidates] == 1) | (rng.random(len(candidates)) < negative_rate)
    return rng.permutation(candidates[keep])


def stop_set(validation: np.ndarray, y: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """The early-stopping edges: every laundering validation edge and ``rate`` of the rest."""
    rng = np.random.default_rng([seed, 3])
    return validation[(y[validation] == 1) | (rng.random(len(validation)) < rate)]


@dataclass
class TrainState:
    epoch: int = 0
    best_ap: float = -1.0
    best_epoch: int = -1
    stale: int = 0
    done: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)


def _save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(obj, partial)
    os.replace(partial, path)


def fit(
    graph: Graph,
    y: np.ndarray,
    train_seeds: np.ndarray,
    stop: np.ndarray,
    config: GNNConfig,
    directory: Path,
    device: torch.device,
) -> tuple[EdgeClassifier, TrainState]:
    """Train on ``train_seeds`` (their labels only), stopping early on ``stop``; resumable from
    ``directory``. Returns the model of the best epoch and the training state."""
    directory.mkdir(parents=True, exist_ok=True)
    stored = directory / "config.json"
    if stored.exists():
        previous = json.loads(stored.read_text(encoding="utf-8"))
        if GNNConfig.from_dict(previous).key() != config.key():
            raise GNNError(f"{directory} holds a run with other settings; use another run name")
    else:
        stored.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    if y[train_seeds].sum() == 0 or y[stop].sum() == 0:
        raise GNNError("no laundering among the training seeds or the early-stopping set")

    sampler = TemporalSampler(graph, config.fanout, config.window_min)
    checkpoint_path, best_path = directory / "checkpoint.pt", directory / "best.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        degrees = checkpoint["degrees"]
        state = TrainState(**checkpoint["state"])
        log.info("resuming %s after epoch %d", directory, state.epoch)
    else:
        torch.manual_seed(config.seed)
        first = epoch_seeds(train_seeds, y, config.negative_rate, config.seed, 0)
        degrees = degree_histograms(sampler, first, config.batch_size)
        checkpoint, state = None, TrainState()
    net = EdgeClassifier(config, *degrees).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=config.lr)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config.pos_weight, device=device))
    y_stop = y[stop]

    while not state.done and state.epoch < config.max_epochs:
        started = time.perf_counter()
        torch.manual_seed(config.seed * 1000 + state.epoch)
        seeds = epoch_seeds(train_seeds, y, config.negative_rate, config.seed, state.epoch)
        net.train()
        total, batches = 0.0, 0
        for batch in loader(BatchSource(sampler, seeds, config.batch_size, y), config.workers):
            batch = to_device(batch, device)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(net(batch), batch["y"])
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
            batches += 1
        trained = time.perf_counter()
        ap = metrics.average_precision(y_stop, predict(net, sampler, stop, config, device)) or 0.0
        state.epoch += 1
        record = {
            "epoch": state.epoch,
            "train_loss": total / max(batches, 1),
            "train_seeds": len(seeds),
            "stop_ap": ap,
            "train_s": round(trained - started, 1),
            "stop_s": round(time.perf_counter() - trained, 1),
        }
        state.history.append(record)
        if ap > state.best_ap:
            state.best_ap, state.best_epoch, state.stale = ap, state.epoch, 0
            _save({"model": net.state_dict(), "degrees": degrees, "epoch": state.epoch}, best_path)
        else:
            state.stale += 1
        state.done = state.stale >= config.patience or state.epoch >= config.max_epochs
        _save(
            {
                "model": net.state_dict(),
                "optimiser": optimiser.state_dict(),
                "degrees": degrees,
                "state": asdict(state),
            },
            checkpoint_path,
        )
        log.info(
            "epoch %d: loss %.4f, early-stopping AP %.4f (best %.4f at %d), %.0f s + %.0f s",
            state.epoch,
            record["train_loss"],
            ap,
            state.best_ap,
            state.best_epoch,
            record["train_s"],
            record["stop_s"],
        )
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    net = EdgeClassifier(config, *best["degrees"]).to(device)
    net.load_state_dict(best["model"])
    return net, state


# Scores on disk ------------------------------------------------------------------------------


@dataclass
class ScoreStore:
    """Scores of a model per split, saved as soon as they exist (``<name>.npy``)."""

    directory: Path

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.npy"

    def get(self, name: str, make: Callable[[], np.ndarray]) -> np.ndarray:
        path = self.path(name)
        if path.exists():
            log.info("%s: read the saved scores", name)
            return np.load(path)
        started = time.perf_counter()
        values = np.asarray(make(), dtype=np.float32)
        seconds = time.perf_counter() - started
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npy")
        np.save(partial, values)
        os.replace(partial, path)
        timing = {"rows": len(values), "seconds": round(seconds, 2)}
        path.with_suffix(".json").write_text(json.dumps(timing) + "\n", encoding="utf-8")
        return values

    def rate(self, name: str) -> float | None:
        """Rows scored per second when the scores were computed (not when read back)."""
        path = self.path(name).with_suffix(".json")
        if not path.exists():
            return None
        timing = json.loads(path.read_text(encoding="utf-8"))
        return round(timing["rows"] / timing["seconds"], 1) if timing["seconds"] else None


# The job -------------------------------------------------------------------------------------


@dataclass
class Prepared:
    paths: DatasetPaths
    graph: Graph
    y: np.ndarray
    typed: np.ndarray
    codes: np.ndarray

    def split(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.codes == SPLIT_CODES[name])


def graph_cache(paths: DatasetPaths) -> Path:
    """Where the built graph is kept, named after the silver files it comes from."""
    silver = paths.silver("transactions")
    files = sorted(
        (str(p.relative_to(silver)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in silver.rglob("*.parquet")
    )
    rates = paths.profile_table("fx_rates")
    files += sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in rates.rglob("*"))
    digest = hashlib.sha256(json.dumps(files).encode()).hexdigest()[:12]
    return paths.model_files_dir / "gnn" / f"graph-{digest}.npz"


def prepare(paths: DatasetPaths) -> Prepared:
    """The graph, the split of every edge and, apart from the inputs, the labels."""
    graph = gnn_data.load_graph(paths, graph_cache(paths))
    labels = lgbm.Labels.read(paths)
    y = pc.is_in(graph.ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
    typed = pc.is_in(graph.ids, value_set=labels.typed).to_numpy(zero_copy_only=False)
    codes = graph.split_codes(read_cutoffs(paths))
    return Prepared(paths, graph, y.astype(np.int8), typed.astype(bool), codes)


def _peaks() -> dict[str, float | None]:
    out: dict[str, float | None] = {"python_rss_gib": lgbm._peak_rss_gib()}
    try:
        import resource

        children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
        out["loader_worker_rss_gib"] = round(children, 2)
    except ImportError:  # Windows
        out["loader_worker_rss_gib"] = None
    if torch.cuda.is_available():
        out["gpu_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        out["gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    return out


def subgraph_sizes(sampler: TemporalSampler, seeds: np.ndarray, batch_size: int) -> dict:
    """Mean nodes and edges of a seed's subgraph, over a few batches."""
    nodes, edges, n = 0, 0, 0
    for i in range(min(4, math.ceil(len(seeds) / batch_size))):
        sub = sampler.sample(seeds[i * batch_size : (i + 1) * batch_size])
        nodes, edges, n = nodes + sub.n_nodes, edges + sub.edge_index.shape[1], n + len(sub.seeds)
    return {"nodes_per_seed": nodes / max(n, 1), "edges_per_seed": edges / max(n, 1)}


def inputs_by_day(
    sampler: TemporalSampler, codes: np.ndarray, seed: int, per_day: int = 2048
) -> list[dict[str, Any]]:
    """Label-free profile of the neighbourhoods by day: how many edges a transaction's
    subgraph holds and how old they are. Stationary inputs look alike from train to test."""
    graph = sampler.graph
    day = graph.minute // 1_440
    rng = np.random.default_rng([seed, 4])
    names = {code: name for name, code in SPLIT_CODES.items()}
    out = []
    for d in np.unique(day):
        index = np.flatnonzero(day == d)
        if len(index) < per_day:
            continue
        seeds = np.sort(rng.choice(index, per_day, replace=False))
        sub = sampler.sample(seeds)
        neighbours = np.arange(len(sub.edge_id)) >= len(seeds)
        split_codes, counts = np.unique(codes[seeds], return_counts=True)
        age = sub.edge_age[neighbours]
        out.append(
            {
                "day": int(d - day.min()),
                "split": names.get(int(split_codes[np.argmax(counts)])),
                "edges_per_seed": len(sub.edge_id) / len(seeds),
                "mean_age_h": float(age.mean() / 60) if len(age) else None,
            }
        )
    return out


def evaluate(
    prepared: Prepared,
    scores: dict[str, np.ndarray],
    points: list[lgbm.OperatingPoint],
    name: str,
) -> dict[str, Any]:
    """Transaction, account and attempt metrics of one model's scores at its points."""
    results: dict[str, Any] = {}
    full = np.full(len(prepared.graph), np.nan, dtype=np.float32)
    for split, values in scores.items():
        index = prepared.split(split)
        full[index] = values
        results[split] = lgbm.transaction_metrics(
            prepared.y[index], values, points, prepared.typed[index]
        )
    if TEST in scores and TAIL in scores:
        both = np.r_[prepared.y[prepared.split(TEST)], prepared.y[prepared.split(TAIL)]]
        results["test_with_tail"] = lgbm.transaction_metrics(
            both, np.r_[scores[TEST], scores[TAIL]], points, None
        )
    patterns = pq.read_table(
        prepared.paths.silver("pattern_transactions"),
        columns=["transaction_id", "attempt_id", "typology"],
    )
    accounts, attempts = gnn_data.unit_frames(
        prepared.graph, prepared.codes, prepared.y, {name: full}, patterns
    )
    for split in scores:
        for point, values in lgbm.unit_metrics(accounts, attempts, split, name, points).items():
            results[split]["points"][point].update(values)
    return results


def _write_scores(
    out_dir: Path, prepared: Prepared, scores: dict[str, np.ndarray], column: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, values in scores.items():
        index = prepared.split(split)
        table = pa.table(
            {
                "transaction_id": prepared.graph.ids.take(pa.array(index)),
                "split": [split] * len(index),
                column: values.astype(np.float32),
            }
        )
        pq.write_table(table, out_dir / f"{split}.parquet")


def _json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=2, default=lgbm._json_default) + "\n", encoding="utf-8"
    )


def gnn_dirs(paths: DatasetPaths, run: str) -> tuple[Path, Path]:
    """The run's aggregates (``gold/gnn/<run>``) and its model files (``models/.../gnn/<run>``)."""
    return paths.gold_dir / "gnn" / run, paths.model_files_dir / "gnn" / run


def rules_flagged(rules: dict[str, Any] | None) -> int | None:
    if rules and "validation:chosen" in rules["points"]:
        return rules["points"]["validation:chosen"]["flagged_transactions"]
    return None


def train_gnn(
    paths: DatasetPaths,
    config: GNNConfig,
    *,
    run_name: str | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train, choose, score and record one GNN run; return its ``metrics.json``."""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        log.info("%s: %s in %.1f s", paths.dataset, name, timings[name])
        return time.perf_counter()

    run = run_name or f"{config.arch}-{config.key()[:8]}"
    out_dir, model_dir = gnn_dirs(paths, run)
    device = device_of()
    prepared = prepare(paths)
    graph, y = prepared.graph, prepared.y
    step = lap("graph", started)

    train_seeds = prepared.split(TRAIN)
    validation = prepared.split(VALIDATION)
    stop = stop_set(validation, y, config.validation_negative_rate, config.seed)
    net, state = fit(graph, y, train_seeds, stop, config, model_dir, device)
    step = lap("fit", step)

    sampler = TemporalSampler(graph, config.fanout, config.window_min)
    store = ScoreStore(model_dir / "scores")
    scored = {
        VALIDATION: store.get(VALIDATION, lambda: predict(net, sampler, validation, config, device))
    }
    step = lap("validation", step)
    rules = lgbm.rules_reference(paths)
    points = lgbm.operating_points(y[validation], scored[VALIDATION], rules_flagged(rules))
    # Every threshold is fixed above; test and the tail are read now, once.
    for split in (TEST, TAIL):
        index = prepared.split(split)
        if len(index):
            scored[split] = store.get(
                split, lambda i=index: predict(net, sampler, i, config, device)
            )
            timings[f"{split}_edges_per_s"] = store.rate(split)
    step = lap("test", step)
    results = {GNN: evaluate(prepared, scored, points, f"score_{GNN}")}
    step = lap("units", step)
    _write_scores(out_dir / "scores", prepared, scored, f"score_{GNN}")

    best_f1 = next(p for p in points if p.name == "best_f1")
    counts = {name: int((prepared.codes == code).sum()) for name, code in SPLIT_CODES.items()}
    timings["total"] = round(time.perf_counter() - started, 1)
    document = {
        "dataset": paths.dataset,
        "run": run,
        "model": GNN,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": asdict(config),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cutoffs": read_cutoffs(paths).to_dict(),
        "graph": {
            "nodes": graph.n_nodes,
            "edges": len(graph),
            "edges_by_split": counts,
            "edge_features": list(EDGE_FEATURES),
            "node_features": list(NODE_FEATURES),
            **subgraph_sizes(sampler, train_seeds[-4 * config.batch_size :], config.batch_size),
        },
        "inputs_by_day": inputs_by_day(sampler, prepared.codes, config.seed),
        "parameters": sum(p.numel() for p in net.parameters()),
        "early_stopping_rows": len(stop),
        "early_stopping_laundering": int(y[stop].sum()),
        "history": state.history,
        "best_epoch": state.best_epoch,
        "epochs_run": state.epoch,
        "threshold": {"rule": best_f1.rule, "value": best_f1.threshold},
        "operating_points": {
            GNN: [{"name": p.name, "threshold": p.threshold, "rule": p.rule} for p in points]
        },
        "results": results,
        "curves": {
            s: lgbm._pr_points(y[prepared.split(s)], v) for s, v in scored.items() if s != TAIL
        },
        "rules": rules,
        "paper_f1_reported": {
            **(lgbm.PAPER_F1.get(paths.dataset) or {}),
            **{f"Multi-GNN {k}": v for k, v in MULTI_GNN_F1.get(paths.dataset, {}).items()},
        },
        "peaks": _peaks(),
        "timings_s": timings,
    }
    # A rerun of a finished run rewrites its aggregates but keeps its one MLflow run and the
    # memory peaks of the invocation that trained it.
    previous = _previous(out_dir / "metrics.json")
    if previous.get("mlflow_run_id"):
        document["mlflow_run_id"] = previous["mlflow_run_id"]
    document["peaks"] = _max_peaks(previous.get("peaks"), document["peaks"])
    _json(out_dir / "metrics.json", document)
    (paths.gold_dir / "gnn" / "latest.json").write_text(
        json.dumps({"run": run}) + "\n", encoding="utf-8"
    )
    if log_mlflow and "mlflow_run_id" not in document:
        document["mlflow_run_id"] = log_run(paths, document, out_dir, model_dir / "best.pt")
        _json(out_dir / "metrics.json", document)
    return document


def _previous(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _max_peaks(before: dict[str, Any] | None, now: dict[str, Any]) -> dict[str, Any]:
    out = dict(now)
    for key, value in (before or {}).items():
        if value is not None and (out.get(key) is None or value > out[key]):
            out[key] = value
    return out


# Stacking ------------------------------------------------------------------------------------


def fold_seeds(train: np.ndarray, folds: int = 2) -> list[np.ndarray]:
    """Train edges (in time order) cut into ``folds`` consecutive blocks of equal size."""
    return [part for part in np.array_split(np.sort(train), folds)]


_HEX = np.full(256, -1, dtype=np.int64)
for _i, _c in enumerate("0123456789abcdef"):
    _HEX[ord(_c)] = _HEX[ord(_c.upper())] = _i


def _hex_keys(ids: pa.Array | pa.ChunkedArray, chunk: int = 1 << 20) -> np.ndarray | None:
    """The first 16 hexadecimal digits of every id as a 64-bit key; None if an id is not a
    hexadecimal digest of at least that length."""
    if isinstance(ids, pa.ChunkedArray):
        ids = ids.combine_chunks()
    out = np.empty(len(ids), dtype=np.uint64)
    weights = (16 ** np.arange(15, -1, -1, dtype=np.uint64)).astype(np.uint64)
    for start in range(0, len(ids), chunk):
        part = pc.utf8_slice_codeunits(ids.slice(start, chunk), 0, 16).cast(pa.binary())
        width = pc.binary_length(part).to_numpy(zero_copy_only=False)
        if (width != 16).any():
            return None
        data = np.frombuffer(part.buffers()[2], dtype=np.uint8)
        offset = part.offset * 16
        digits = _HEX[data[offset : offset + 16 * len(part)].reshape(-1, 16)]
        if (digits < 0).any():
            return None
        out[start : start + len(part)] = (digits.astype(np.uint64) * weights).sum(axis=1)
    return out


class IdIndex:
    """Positions of transaction ids in an array of ids, indexed once.

    Arrow's set lookup hashes the whole value set on every call, which on HI-Medium's 32
    million ids costs seconds per batch. Hexadecimal digests (``transforms``' transaction ids)
    are keyed by their first 64 bits and searched in sorted order; a match is confirmed on the
    whole id. Other ids, or keys that collide, fall back on the set lookup.
    """

    def __init__(self, ids: pa.Array):
        self.ids = ids
        keys = _hex_keys(ids)
        self._order = self._keys = None
        if keys is not None:
            order = np.argsort(keys, kind="stable")
            ordered = keys[order]
            if not (ordered[1:] == ordered[:-1]).any():
                self._order, self._keys = order, ordered

    def positions(self, query: np.ndarray | pa.Array) -> np.ndarray:
        """The position of each queried id, -1 where it is absent."""
        query = query if isinstance(query, pa.Array | pa.ChunkedArray) else pa.array(query)
        keys = _hex_keys(query) if self._keys is not None and len(query) else None
        if keys is None:
            found = pc.index_in(query, value_set=self.ids).to_numpy(zero_copy_only=False)
            found = np.asarray(found, dtype=np.float64)
            return np.where(np.isnan(found), -1, found).astype(np.int64)
        at = np.clip(np.searchsorted(self._keys, keys), 0, len(self._keys) - 1)
        out = np.where(self._keys[at] == keys, self._order[at], -1).astype(np.int64)
        hit = out >= 0
        if hit.any():
            same = pc.equal(query.filter(pa.array(hit)), self.ids.take(pa.array(out[hit])))
            confirmed = np.asarray(same.to_numpy(zero_copy_only=False), dtype=bool)
            rows = np.flatnonzero(hit)
            out[rows[~confirmed]] = -1
        return out


def _lookup(ids: np.ndarray | pa.Array, index: IdIndex, values: np.ndarray) -> np.ndarray:
    """``values`` of each id of ``ids`` (by position in ``index``); NaN where absent."""
    position = index.positions(ids)
    out = np.full(len(position), np.nan, dtype=np.float32)
    known = position >= 0
    out[known] = values[position[known]]
    return out


def load_with_column(
    paths: DatasetPaths,
    split: str,
    names: Sequence[str],
    labels: lgbm.Labels,
    negative_rate: float,
    column: Callable[[pa.Array], np.ndarray],
) -> lgbm.SplitData:
    """A split's feature rows sampled as ``fincrime.model.load_split`` samples them (every
    laundering row, ``negative_rate`` of the others by transaction id), with ``column(ids)``
    as one more feature. The matrix is allocated once, so the larger datasets fit in memory."""
    keep_parts = []
    for batch in lgbm._split_dataset(paths, split).to_batches(
        columns=["transaction_id"], batch_size=lgbm.BATCH_ROWS
    ):
        ids = batch.column(0)
        keep = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
        if negative_rate < 1.0:
            keep = keep | (lgbm.uniform_from_ids(ids) < negative_rate)
        else:
            keep = np.ones(len(ids), dtype=bool)
        keep_parts.append(keep)
    keep = np.concatenate(keep_parts) if keep_parts else np.empty(0, dtype=bool)
    X = np.empty((int(keep.sum()), len(names) + 1), dtype=np.float32)
    y = np.empty(len(X), dtype=np.int8)
    offset = row = 0
    for batch_ids, batch_X, batch_y in lgbm.batches(paths, split, names, labels):
        mask = keep[offset : offset + len(batch_y)]
        offset += len(batch_y)
        size = int(mask.sum())
        X[row : row + size, :-1] = batch_X[mask]
        X[row : row + size, -1] = column(batch_ids.filter(pa.array(mask)))
        y[row : row + size] = batch_y[mask]
        row += size
    if offset != len(keep):
        raise GNNError(f"split {split} changed while it was read")
    return lgbm.SplitData(np.empty(0, dtype=object), X, y)


def stack_gnn(
    paths: DatasetPaths,
    run: str,
    *,
    folds: int = 2,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """LightGBM on the champion's features plus the GNN's score, without optimistic leakage.

    The GNN feature of a train transaction must not come from a model fitted on its label. The
    train split is cut in time into ``folds`` blocks; one GNN per block is trained on that
    block's labels only (same settings and early stopping as the run), and each train
    transaction gets the score of the GNN of the other block (out of fold). Validation, test
    and the tail get the mean of the fold models' scores, so that every split's feature comes
    from the same models. The stacked LightGBM reuses the champion's hyperparameters and
    sampling, stops early on validation, has every threshold fixed on validation, and scores
    test and the tail once.
    """
    import lightgbm as lgb

    from fincrime.features import read_feature_spec

    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        log.info("%s: %s in %.1f s", paths.dataset, name, timings[name])
        return time.perf_counter()

    out_dir, model_dir = gnn_dirs(paths, run)
    config = GNNConfig.from_dict(json.loads((model_dir / "config.json").read_text("utf-8")))
    champion_run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
    champion = json.loads((paths.model_run_dir(champion_run) / "metrics.json").read_text("utf-8"))
    device = device_of()
    prepared = prepare(paths)
    graph, y = prepared.graph, prepared.y
    train = prepared.split(TRAIN)
    validation = prepared.split(VALIDATION)
    stop = stop_set(validation, y, config.validation_negative_rate, config.seed)
    sampler = TemporalSampler(graph, config.fanout, config.window_min)
    step = lap("graph", started)

    blocks = fold_seeds(train, folds)
    nets, histories = [], []
    for k, block in enumerate(blocks):
        net, state = fit(graph, y, block, stop, config, model_dir / f"fold-{k}", device)
        nets.append(net)
        histories.append(
            {
                "fold": k,
                "seeds": len(block),
                "best_epoch": state.best_epoch,
                "epochs_run": state.epoch,
                "history": state.history,
            }
        )
    step = lap("fold_fit", step)

    store = ScoreStore(model_dir / "stack" / "scores")
    oof = np.full(len(graph), np.nan, dtype=np.float32)
    for k, block in enumerate(blocks):
        others = [j for j in range(folds) if j != k]
        oof[block] = np.mean(
            [
                store.get(
                    f"fold-{j}-on-{k}",
                    lambda j=j, b=block: predict(nets[j], sampler, b, config, device),
                )
                for j in others
            ],
            axis=0,
        )

    def mean_of_folds(split: str) -> np.ndarray:
        index = prepared.split(split)
        return np.mean(
            [
                store.get(
                    f"fold-{j}-{split}",
                    lambda j=j: predict(nets[j], sampler, index, config, device),
                )
                for j in range(folds)
            ],
            axis=0,
        )

    oof[validation] = mean_of_folds(VALIDATION)
    step = lap("fold_scores", step)

    spec = lgbm.model_spec(read_feature_spec(paths))
    names = [*spec["features"], "gnn_score"]
    labels = lgbm.Labels.read(paths)
    champion_config = champion["config"]
    params = {**champion["hyperparameters"], "num_threads": 0}

    id_index = IdIndex(graph.ids)

    def gnn_column(ids: pa.Array) -> np.ndarray:
        return _lookup(ids, id_index, oof)

    booster_path = model_dir / "stack" / "model.txt"
    if booster_path.exists():
        booster = lgb.Booster(model_file=str(booster_path))
    else:
        # The sampler's indexes are freed while LightGBM trains, and rebuilt for test below.
        del sampler
        train_data = load_with_column(
            paths, TRAIN, spec["features"], labels, champion_config["negative_rate"], gnn_column
        )
        stop_data = load_with_column(
            paths,
            VALIDATION,
            spec["features"],
            labels,
            champion_config["validation_negative_rate"],
            gnn_column,
        )
        train_set, stop_set_ = lgbm.datasets(train_data, stop_data, names, spec["categorical"])
        booster = lgbm.fit(
            params,
            train_set,
            stop_set_,
            lgbm.TrainConfig(
                max_rounds=champion_config["max_rounds"],
                early_stopping_rounds=champion_config["early_stopping_rounds"],
            ),
        )
        booster_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(booster_path), num_iteration=lgbm.rounds(booster))
        seconds = {"seconds": round(time.perf_counter() - step, 1)}
        booster_path.with_suffix(".json").write_text(json.dumps(seconds) + "\n", "utf-8")
        del train_data, stop_data, train_set, stop_set_
    step = lap("stack_fit", step)
    stack_fit_s = json.loads(booster_path.with_suffix(".json").read_text("utf-8"))["seconds"]
    sampler = TemporalSampler(graph, config.fanout, config.window_min)

    def stack_scores(split: str) -> np.ndarray:
        """The stacked model's score of every edge of the split, in graph order."""
        index = prepared.split(split)
        out = np.full(len(index), np.nan, dtype=np.float32)
        split_index = IdIndex(graph.ids.take(pa.array(index)))
        for batch_ids, X, _ in lgbm.batches(paths, split, spec["features"], labels):
            column = _lookup(batch_ids, id_index, oof)
            score = lgbm.predict(booster, np.c_[X, column].astype(np.float32))
            position = split_index.positions(batch_ids)
            if (position < 0).any():
                raise GNNError(f"feature rows of {split} that the graph does not have")
            out[position] = score
        return out

    stack_store = ScoreStore(model_dir / "stack" / "stacked")
    scored = {VALIDATION: stack_store.get(VALIDATION, lambda: stack_scores(VALIDATION))}
    rules = lgbm.rules_reference(paths)
    points = lgbm.operating_points(y[validation], scored[VALIDATION], rules_flagged(rules))
    step = lap("stack_validation", step)
    # Thresholds are fixed; now the fold models and the stacked model read test and the tail.
    for split in (TEST, TAIL):
        if len(prepared.split(split)):
            oof[prepared.split(split)] = mean_of_folds(split)
            scored[split] = stack_store.get(split, lambda s=split: stack_scores(s))
    step = lap("stack_test", step)
    results = {STACK: evaluate(prepared, scored, points, f"score_{STACK}")}
    # The fold-mean GNN score alone, at its own validation thresholds, for reference.
    gnn_scores = {s: oof[prepared.split(s)] for s in scored}
    gnn_points = lgbm.operating_points(y[validation], gnn_scores[VALIDATION], rules_flagged(rules))
    results["fold_gnn"] = evaluate(prepared, gnn_scores, gnn_points, "score_fold_gnn")
    oof_train = oof[train]
    results["fold_gnn"][TRAIN] = {
        "transactions": len(train),
        "laundering": int(y[train].sum()),
        "pr_auc": metrics.average_precision(y[train], oof_train),
        "roc_auc": metrics.roc_auc(y[train], oof_train),
    }
    step = lap("units", step)
    _write_scores(out_dir / "stack" / "scores", prepared, scored, f"score_{STACK}")

    gain = booster.feature_importance("gain")
    order = np.argsort(-gain)
    best_f1 = next(p for p in points if p.name == "best_f1")
    timings["total"] = round(time.perf_counter() - started, 1)
    document = {
        "dataset": paths.dataset,
        "run": run,
        "model": STACK,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": (
            f"{folds} temporal folds of train; out-of-fold GNN scores on train, the mean of"
            " the fold models on validation, test and the tail; LightGBM with the champion's"
            " hyperparameters and sampling on the champion's features plus the GNN score"
        ),
        "champion_run": champion_run,
        "folds": histories,
        "features": len(names),
        "best_iteration": lgbm.rounds(booster),
        "stack_fit_s": stack_fit_s,
        "threshold": {"rule": best_f1.rule, "value": best_f1.threshold},
        "operating_points": {
            STACK: [{"name": p.name, "threshold": p.threshold, "rule": p.rule} for p in points]
        },
        "results": results,
        "curves": {
            s: lgbm._pr_points(y[prepared.split(s)], v) for s, v in scored.items() if s != TAIL
        },
        "gnn_score_importance": {
            "rank": int(np.flatnonzero(order == len(names) - 1)[0]) + 1,
            "gain_share": float(gain[-1] / (gain.sum() or 1.0)),
        },
        "top_features": [
            {"feature": names[i], "gain_share": float(gain[i] / (gain.sum() or 1.0))}
            for i in order[:15]
        ],
        "peaks": _peaks(),
        "timings_s": timings,
    }
    _json(out_dir / "stack.json", document)
    if log_mlflow:
        document["mlflow_run_id"] = log_run(
            paths, document, out_dir, booster_path, name=f"{paths.dataset}-{run}-stack"
        )
        _json(out_dir / "stack.json", document)
    return document


# Tracking and checks -------------------------------------------------------------------------


def log_run(
    paths: DatasetPaths,
    document: dict[str, Any],
    out_dir: Path,
    model_file: Path,
    name: str | None = None,
) -> str:
    """Record a GNN or stacked run in the local MLflow store; return its id."""
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    import mlflow

    store = paths.mlflow_dir
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(store / 'mlflow.db').resolve().as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name or f"{paths.dataset}-{document['run']}") as active:
        mlflow.set_tags(
            {"dataset": paths.dataset, "run": document["run"], "model": document["model"]}
        )
        if "config" in document:
            mlflow.log_params({f"gnn.{k}": v for k, v in document["config"].items()})
        mlflow.log_params({"threshold": document["threshold"]["value"]})
        flat: dict[str, float] = {}
        for m, by_split in document["results"].items():
            for split, values in by_split.items():
                head = {k: v for k, v in values.items() if k != "points"}
                head["points"] = {
                    p: {
                        k: v
                        for k, v in pv.items()
                        if k in ("precision", "recall", "f1", "flagged", "attempt_recall")
                    }
                    for p, pv in values.get("points", {}).items()
                }
                lgbm._flatten(f"{m}.{split}", head, flat)
        for i, record in enumerate(document.get("history", [])):
            mlflow.log_metric("stop_ap", record["stop_ap"], step=i + 1)
            mlflow.log_metric("train_loss", record["train_loss"], step=i + 1)
        mlflow.log_metrics({k.replace(":", "_"): v for k, v in flat.items()})
        for path in out_dir.glob("*.json"):
            mlflow.log_artifact(str(path))
        if model_file.exists():
            mlflow.log_artifact(str(model_file), artifact_path="model")
        return active.info.run_id


def gnn_check() -> dict[str, Any]:
    """Torch, CUDA and the GPU, with a small CUDA operation; raises if it fails."""
    import torch_geometric

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "cuda_build": torch.version.cuda,
        "arch_flags": torch._C._cuda_getArchFlags() if torch.version.cuda else None,
        "cuda_available": torch.cuda.is_available(),
    }
    if not torch.cuda.is_available():
        raise GNNError(f"CUDA is not available: {info}")
    device = torch.device("cuda")
    capability = torch.cuda.get_device_capability(0)
    info["gpu"] = torch.cuda.get_device_name(0)
    info["capability"] = f"sm_{capability[0]}{capability[1]}"
    info["memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    a = torch.randn(512, 512, device=device)
    product = (a @ a.T).trace().item()
    expected = float((a.double() @ a.double().T).trace().item())
    info["matmul_ok"] = math.isclose(product, expected, rel_tol=1e-3)
    if not info["matmul_ok"]:
        raise GNNError(f"a matrix product on the GPU gave a wrong result: {info}")
    return info


def latest_run(paths: DatasetPaths) -> str:
    return json.loads((paths.gold_dir / "gnn" / "latest.json").read_text("utf-8"))["run"]


def remove_run(paths: DatasetPaths, run: str) -> None:
    """Delete a run's aggregates and model files (to start it again from scratch)."""
    for directory in gnn_dirs(paths, run):
        shutil.rmtree(directory, ignore_errors=True)


__all__: Sequence[str] = ("GNNConfig", "gnn_check", "stack_gnn", "train_gnn")
