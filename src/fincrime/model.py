"""The supervised transaction model: LightGBM on the features of ``fincrime features``.

``fincrime train --dataset <name>`` reads ``gold/features``, the labels (``is_laundering`` and
the patterns file) and the split cut-offs, and:

1. loads train with every laundering transaction and a share (``negative_rate``) of the others,
   and validation (all of it, or a share of its licit rows for early stopping only);
2. searches LightGBM's hyperparameters with Optuna (TPE, ``trials`` trials) on validation
   average precision, each trial stopping early on validation;
3. trains the ablations (no graph features, no rule features) with the chosen hyperparameters,
   and a shuffled-label control with as many rounds as the chosen model;
4. fixes every operating point of every model on validation: the threshold of the best F1, and
   the thresholds that flag 1 to 100 transactions per 10,000 (``BUDGETS``) and as many as the
   rules engine flags at its chosen thresholds;
5. only then reads test and the tail, once, and scores every model on them;
6. scores the units of ``fincrime.splits``: transactions, accounts and attempts, by typology;
7. writes ``gold/model/<run>/`` (``metrics.json``, the scores, SHAP values of test), the model
   file to ``data/models/<dataset>/<run>/`` and the run to MLflow (``data/mlruns``).

**Class imbalance.** Laundering is about 1 transaction in 1,000. Train keeps every laundering
transaction and ``negative_rate`` of the licit ones, drawn from the transaction id (a hash, so
the draw does not depend on the label or the row order); LightGBM's ``scale_pos_weight`` is part
of the search. Sampling shifts the scores, which are not probabilities at the real prevalence,
but every threshold is set on the full validation split, so precision and recall are those of
the real prevalence. Validation and test are never sampled for evaluation.

**Resuming.** A search takes hours on the larger datasets. The Optuna study is stored in SQLite
and every fitted model is saved under ``data/models/<dataset>/search/`` as soon as it exists,
keyed by the run's inputs (``search_key``): running the same command again after an
interruption skips the finished trials and models and carries on.
"""

import hashlib
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime import metrics
from fincrime.datasets import DatasetPaths
from fincrime.features import read_feature_spec
from fincrime.scenarios import TYPOLOGIES, UNTYPED
from fincrime.splits import TAIL, TEST, TRAIN, VALIDATION, read_cutoffs

log = logging.getLogger(__name__)

PER = metrics.PER
BUDGETS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # flagged transactions per 10,000
RULES_BUDGET = 10.0  # the rules engine's alert budget (config/scenarios.yaml)
ABLATIONS: dict[str, tuple[str, ...]] = {"no_graph": ("graph", "pattern"), "no_rules": ("rules",)}
MAIN = "main"
# Features of the table that the model leaves out: counts and ages over an account's or a
# pair's whole visible past grow with the time since the data starts, so they act as a clock.
# On HI-Small their validation medians are about four times their train medians, and validation
# average precision is higher without them. The windowed counts of ``fincrime.history`` carry
# the same information without the drift.
NONSTATIONARY = (
    "s_age_min",
    "r_age_min",
    "s_prior_n",
    "r_prior_n",
    "pair_prior_n",
    "pair_prior_usd",
)
EXPERIMENT = "fincrime-transaction-model"
BATCH_ROWS = 262_144
# Validation rows whose SHAP values give the global importance (TreeSHAP is slow: O(trees *
# leaves * depth^2) per row).
SHAP_SAMPLE = 20_000
# Minority-class F1 (%) as reported by Altman et al. (2023), arXiv:2306.16424v3, Table 2; not
# reproduced here.
PAPER_F1 = {
    "HI-Small": {"GIN": 28.70, "PNA": 56.77, "GFP+LightGBM": 62.86, "GFP+XGBoost": 63.23},
    "LI-Small": {"GIN": 7.90, "PNA": 16.45, "GFP+LightGBM": 20.83, "GFP+XGBoost": 27.30},
    "HI-Medium": {"GIN": 42.30, "PNA": 59.71, "GFP+LightGBM": 59.48, "GFP+XGBoost": 65.70},
    "LI-Medium": {"GIN": 3.86, "PNA": 27.73, "GFP+LightGBM": 20.85, "GFP+XGBoost": 28.16},
}
BASE_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "average_precision",
    "boosting_type": "gbdt",
    "max_bin": 255,
    "bagging_freq": 1,
    "feature_pre_filter": False,
    "force_row_wise": True,
    "deterministic": True,
    "verbosity": -1,
}


class ModelError(RuntimeError):
    """The model cannot be trained (no features, no positives in a split)."""


@dataclass
class TrainConfig:
    """What a run does; every field is logged to MLflow."""

    trials: int = 20
    negative_rate: float = 0.25
    validation_negative_rate: float = 1.0
    seed: int = 42
    max_rounds: int = 2000
    early_stopping_rounds: int = 200
    threads: int = 0
    # Wall-clock limit of the search in one invocation, in minutes (None: no limit). The search
    # is resumable, so a rerun continues where a limited or interrupted one stopped.
    search_timeout_min: float | None = None
    # Test transactions explained with SHAP: "all", or "top:<b>", those at or above the
    # validation threshold of b flagged transactions per 10,000 (every alert up to that budget).
    shap_rows: str = "top:100"
    ablations: bool = True
    shuffled_labels: bool = True
    # Hyperparameters tried first (Optuna's enqueued trial), e.g. the best of another dataset.
    initial_params: dict[str, Any] | None = None
    initial_params_from: str | None = None
    # Rescore: read the models of this earlier run (its main model, ablations and control) and
    # score them on the current feature table, instead of searching and fitting. Thresholds are
    # fixed again on validation, and test is read once after that, as in a fitted run.
    rescore_run: str | None = None


# Data ----------------------------------------------------------------------------------------


def uniform_from_ids(ids: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """A number in [0, 1) per transaction id, from its first 8 hexadecimal digits.

    Transaction ids are SHA-256 digests (``transforms.with_transaction_id``), so these numbers
    are uniform and independent of everything a model could learn, the label included.
    """
    if isinstance(ids, pa.ChunkedArray):
        ids = ids.combine_chunks()
    prefix = pc.utf8_slice_codeunits(ids, 0, 8).cast(pa.binary())
    width = pc.binary_length(prefix).to_numpy(zero_copy_only=False)
    if len(prefix) and (width != 8).any():
        raise ModelError("transaction ids are not hexadecimal digests")
    data = np.frombuffer(prefix.buffers()[2], dtype=np.uint8)
    start = prefix.offset * 8
    digits = data[start : start + 8 * len(prefix)].reshape(-1, 8)
    table = np.full(256, -1, dtype=np.int64)
    for i, c in enumerate("0123456789abcdef"):
        table[ord(c)] = i
        table[ord(c.upper())] = i
    values = table[digits]
    if (values < 0).any():
        raise ModelError("transaction ids are not hexadecimal digests")
    weights = 16 ** np.arange(7, -1, -1, dtype=np.int64)
    return (values * weights).sum(axis=1) / float(16**8)


@dataclass
class Labels:
    """Laundering transaction ids, and those of them listed in an attempt (typed)."""

    laundering: pa.Array
    typed: pa.Array

    @classmethod
    def read(cls, paths: DatasetPaths) -> "Labels":
        laundering = pq.read_table(
            paths.silver("transactions"),
            columns=["transaction_id"],
            filters=[("is_laundering", "==", True)],
        )["transaction_id"].combine_chunks()
        typed = pq.read_table(paths.silver("pattern_transactions"), columns=["transaction_id"])
        return cls(laundering, pc.unique(typed["transaction_id"].combine_chunks()))


@dataclass
class SplitData:
    ids: np.ndarray
    X: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def _split_dataset(paths: DatasetPaths, split: str) -> pds.Dataset:
    location = paths.features_table / f"split={split}"
    if not location.exists():
        raise ModelError(f"{location} not found; run: fincrime features --dataset ...")
    return pds.dataset(location, format="parquet")


def batches(
    paths: DatasetPaths, split: str, names: Sequence[str], labels: Labels
) -> Iterator[tuple[pa.Array, np.ndarray, np.ndarray]]:
    """``(ids, X, y)`` of a split in batches, in file order."""
    dataset = _split_dataset(paths, split)
    for batch in dataset.to_batches(columns=["transaction_id", *names], batch_size=BATCH_ROWS):
        if batch.num_rows == 0:
            continue
        ids = batch.column(0)
        X = np.empty((batch.num_rows, len(names)), dtype=np.float32)
        for j in range(len(names)):
            X[:, j] = batch.column(j + 1).to_numpy(zero_copy_only=False)
        y = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
        yield ids, X, y.astype(np.int8)


def load_split(
    paths: DatasetPaths,
    split: str,
    names: Sequence[str],
    labels: Labels,
    negative_rate: float = 1.0,
) -> SplitData:
    """A split's rows, keeping every laundering row and ``negative_rate`` of the others."""
    ids, xs, ys = [], [], []
    for batch_ids, X, y in batches(paths, split, names, labels):
        if negative_rate < 1.0:
            keep = (y == 1) | (uniform_from_ids(batch_ids) < negative_rate)
            batch_ids, X, y = batch_ids.filter(pa.array(keep)), X[keep], y[keep]
        ids.append(batch_ids.to_numpy(zero_copy_only=False))
        xs.append(X)
        ys.append(y)
    if not ys:
        raise ModelError(f"no rows in split {split}")
    return SplitData(np.concatenate(ids), np.concatenate(xs), np.concatenate(ys))


# Training ------------------------------------------------------------------------------------


def _params(config: TrainConfig, **extra: Any) -> dict[str, Any]:
    params = {**BASE_PARAMS, "seed": config.seed, "num_threads": config.threads, **extra}
    return params


# The search space: (low, high, log scale) per hyperparameter; integers where both are ints.
# Validation average precision rises slowly and unevenly over the first hundred rounds, so
# trials stop early only after 200 rounds without a gain (``TrainConfig``); learning rates above
# about 0.12 made it fall after the first rounds on HI-Small, and below 0.03 trials ran into
# ``max_rounds``.
SPACE: dict[str, tuple[float, float, bool]] = {
    "learning_rate": (0.03, 0.12, True),
    "num_leaves": (15, 255, True),
    "min_child_samples": (20, 1000, True),
    "feature_fraction": (0.4, 1.0, False),
    "bagging_fraction": (0.5, 1.0, False),
    "lambda_l2": (1e-3, 30.0, True),
    "scale_pos_weight": (1.0, 30.0, True),
}
SEARCHED = tuple(SPACE)


def best_params_of(paths: DatasetPaths) -> dict[str, Any]:
    """The searched hyperparameters of a dataset's latest run."""
    run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
    document = json.loads((paths.model_run_dir(run) / "metrics.json").read_text("utf-8"))
    return {k: document["hyperparameters"][k] for k in SEARCHED}


def suggest(trial: Any) -> dict[str, Any]:
    """One point of ``SPACE``."""
    values = {}
    for name, (low, high, log_scale) in SPACE.items():
        if isinstance(low, int) and isinstance(high, int):
            values[name] = trial.suggest_int(name, low, high, log=log_scale)
        else:
            values[name] = trial.suggest_float(name, low, high, log=log_scale)
    return values


def fit(
    params: dict[str, Any],
    train: lgb.Dataset,
    valid: lgb.Dataset,
    config: TrainConfig,
) -> lgb.Booster:
    return lgb.train(
        params,
        train,
        num_boost_round=config.max_rounds,
        valid_sets=[valid],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)],
    )


def rounds(booster: lgb.Booster) -> int:
    """The boosting rounds a booster predicts with: its early-stopping round, or all of them
    (a booster read from a file saved at that round)."""
    best = booster.best_iteration
    return int(best) if best and best > 0 else int(booster.current_iteration())


# Resumable state -----------------------------------------------------------------------------


def search_key(paths: DatasetPaths, spec: dict[str, Any], config: TrainConfig) -> str:
    """A name for the search and the fitted models of a run's inputs.

    Everything that changes what a trial computes is in it: the feature table (its columns and
    when it was written), the sampling, the seed, the rounds and the search space. A rerun with
    the same inputs finds the same study and the same saved models; any change starts afresh.
    """
    fingerprint = {
        "dataset": paths.dataset,
        "features": list(spec["features"]),
        "features_written": spec.get("generated_at"),
        "negative_rate": config.negative_rate,
        "validation_negative_rate": config.validation_negative_rate,
        "seed": config.seed,
        "max_rounds": config.max_rounds,
        "early_stopping_rounds": config.early_stopping_rounds,
        "initial_params": config.initial_params,
        "base_params": BASE_PARAMS,
        "space": SPACE,
    }
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True, default=str).encode())
    return f"{paths.dataset}-{digest.hexdigest()[:12]}"


@dataclass
class Checkpoints:
    """The search's Optuna study (SQLite) and the models already fitted, under
    ``data/models/<dataset>/search/``, so that an interrupted run resumes where it stopped."""

    directory: Path
    key: str

    @classmethod
    def of(cls, paths: DatasetPaths, key: str) -> "Checkpoints":
        directory = paths.model_files_dir / "search"
        directory.mkdir(parents=True, exist_ok=True)
        return cls(directory, key)

    @property
    def storage(self) -> str:
        return f"sqlite:///{(self.directory / 'optuna.db').resolve().as_posix()}"

    def model_file(self, name: str) -> Path:
        return self.directory / self.key / f"{name}.txt"

    def load(self, name: str) -> lgb.Booster | None:
        path = self.model_file(name)
        return lgb.Booster(model_file=str(path)) if path.exists() else None

    def save(self, name: str, booster: lgb.Booster) -> None:
        path = self.model_file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        booster.save_model(str(partial), num_iteration=rounds(booster))
        os.replace(partial, path)

    def fitted(self, name: str, make: Callable[..., lgb.Booster], *args: Any) -> lgb.Booster:
        """The saved model ``name``, or ``make(*args)`` saved under that name."""
        booster = self.load(name)
        if booster is not None:
            log.info("%s: read the saved model", name)
            return booster
        booster = make(*args)
        self.save(name, booster)
        return booster


def datasets(
    train: SplitData, valid: SplitData, names: Sequence[str], categorical: Sequence[str]
) -> tuple[lgb.Dataset, lgb.Dataset]:
    cats = [c for c in categorical if c in names]
    train_set = lgb.Dataset(
        train.X,
        label=train.y,
        feature_name=list(names),
        categorical_feature=cats,
        free_raw_data=False,
        params={"max_bin": BASE_PARAMS["max_bin"], "feature_pre_filter": False},
    )
    valid_set = lgb.Dataset(valid.X, label=valid.y, reference=train_set, free_raw_data=False)
    return train_set, valid_set


def search(
    train_set: lgb.Dataset,
    valid_set: lgb.Dataset,
    config: TrainConfig,
    checkpoints: Checkpoints,
) -> tuple[dict[str, Any], lgb.Booster, list[dict[str, Any]]]:
    """Optuna's TPE over ``SPACE``; returns the best parameters, booster and every trial.

    The study lives in ``checkpoints.storage`` and every new best booster is saved, so a rerun
    after an interruption only runs the trials still missing (a trial cut short is run again).
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=checkpoints.key,
        storage=checkpoints.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.seed),
    )
    complete = optuna.trial.TrialState.COMPLETE

    def done() -> list[Any]:
        return study.get_trials(deepcopy=False, states=(complete,))

    def best_so_far() -> float | None:
        values = [t.value for t in done()]
        return max(values) if values else None

    def objective(trial: Any) -> float:
        started = time.perf_counter()
        params = _params(config, **suggest(trial))
        booster = fit(params, train_set, valid_set, config)
        score = float(booster.best_score["validation"]["average_precision"])
        trial.set_user_attr("best_iteration", int(booster.best_iteration))
        trial.set_user_attr("seconds", round(time.perf_counter() - started, 1))
        previous = best_so_far()
        if previous is None or score > previous:
            # Keep the best trial's booster only: the final model, unless a later trial wins.
            checkpoints.save(f"trial-{trial.number}", booster)
            for old in checkpoints.model_file("trial").parent.glob("trial-*.txt"):
                if old.stem != f"trial-{trial.number}":
                    old.unlink()
        log.info(
            "trial %d: validation AP %.4f at %d rounds (%.0f s)",
            trial.number,
            score,
            booster.best_iteration,
            time.perf_counter() - started,
        )
        return score

    # A trial still marked running was cut short by the end of an earlier process.
    for stale in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(stale.number, state=optuna.trial.TrialState.FAIL)
    if config.initial_params and not study.trials:
        study.enqueue_trial(config.initial_params)
    remaining = config.trials - len(done())
    if remaining > 0:
        if done():
            log.info("resuming the search: %d trials done, %d to go", len(done()), remaining)
        timeout = config.search_timeout_min * 60 if config.search_timeout_min else None
        study.optimize(objective, n_trials=remaining, timeout=timeout)
    if not done():
        raise ModelError("the search has no completed trial")
    best = study.best_trial
    params = _params(config, **best.params)
    booster = checkpoints.fitted(f"trial-{best.number}", fit, params, train_set, valid_set, config)
    trials = [{"number": t.number, "value": t.value, **t.params, **t.user_attrs} for t in done()]
    return params, booster, trials


def fit_ablation(
    params: dict[str, Any],
    train: SplitData,
    stop: SplitData,
    columns: list[int],
    spec: dict[str, Any],
    config: TrainConfig,
) -> lgb.Booster:
    """The model on a subset of the feature columns, stopping early on validation."""
    names = spec["features"]
    sub_train, sub_stop = datasets(
        SplitData(train.ids, train.X[:, columns], train.y),
        SplitData(stop.ids, stop.X[:, columns], stop.y),
        [names[i] for i in columns],
        spec["categorical"],
    )
    return fit(params, sub_train, sub_stop, config)


def load_shuffled(
    paths: DatasetPaths,
    names: Sequence[str],
    labels: Labels,
    negative_rate: float,
    seed: int,
) -> SplitData:
    """Train with its labels permuted over the whole split, then sampled as ``load_split``
    samples: every row with a (permuted) positive label and ``negative_rate`` of the others.

    Permuting before sampling matters: train sampled on the real labels keeps every laundering
    row, so which rows it holds depends on the labels, and a model fitted to noise on it can
    still rank rows by where they sit in that sample.
    """
    ids = _split_dataset(paths, TRAIN).to_table(columns=["transaction_id"])["transaction_id"]
    real = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
    permuted = np.random.default_rng([seed, 1]).permutation(real.astype(np.int8))
    out_ids, xs, ys, offset = [], [], [], 0
    for batch_ids, X, _ in batches(paths, TRAIN, names, labels):
        y = permuted[offset : offset + len(X)]
        offset += len(X)
        keep = (y == 1) | (uniform_from_ids(batch_ids) < negative_rate)
        out_ids.append(batch_ids.filter(pa.array(keep)).to_numpy(zero_copy_only=False))
        xs.append(X[keep])
        ys.append(y[keep])
    if offset != len(permuted):
        raise ModelError("train changed while it was read")
    return SplitData(np.concatenate(out_ids), np.concatenate(xs), np.concatenate(ys))


def fit_shuffled(
    params: dict[str, Any],
    paths: DatasetPaths,
    labels: Labels,
    spec: dict[str, Any],
    n_rounds: int,
    config: TrainConfig,
) -> lgb.Booster:
    """The shuffled-label control: the same hyperparameters and ``n_rounds`` rounds on train
    with permuted labels (``load_shuffled``). No early stopping: choosing the round on the real
    validation labels would let them into the control."""
    names = spec["features"]
    train = load_shuffled(paths, names, labels, config.negative_rate, config.seed)
    shuffled = lgb.Dataset(
        train.X,
        label=train.y,
        feature_name=names,
        categorical_feature=[c for c in spec["categorical"] if c in names],
        free_raw_data=False,
        params={"max_bin": BASE_PARAMS["max_bin"], "feature_pre_filter": False},
    )
    return lgb.train(params, shuffled, num_boost_round=n_rounds)


def model_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """The feature spec without the ``NONSTATIONARY`` features."""
    keep = [f for f in spec["features"] if f not in NONSTATIONARY]
    return {
        **spec,
        "features": keep,
        "groups": {g: [f for f in fs if f in keep] for g, fs in spec["groups"].items()},
        "excluded": [f for f in spec["features"] if f in NONSTATIONARY],
    }


def predict(booster: lgb.Booster, X: np.ndarray) -> np.ndarray:
    return booster.predict(X, num_iteration=rounds(booster))


# Scoring and metrics -------------------------------------------------------------------------


@dataclass
class Scored:
    """One split's transaction ids, labels and the scores of every model."""

    split: str
    ids: np.ndarray
    y: np.ndarray
    scores: dict[str, np.ndarray] = field(default_factory=dict)


def score_split(
    paths: DatasetPaths,
    split: str,
    names: Sequence[str],
    labels: Labels,
    models: dict[str, tuple[lgb.Booster, list[int]]],
) -> Scored:
    """Stream a split from disk and score it with every model (each on its own columns)."""
    ids, ys, out = [], [], {m: [] for m in models}
    for batch_ids, X, y in batches(paths, split, names, labels):
        ids.append(batch_ids.to_numpy(zero_copy_only=False))
        ys.append(y)
        for name, (booster, columns) in models.items():
            out[name].append(predict(booster, X[:, columns]))
    return Scored(
        split,
        np.concatenate(ids),
        np.concatenate(ys),
        {m: np.concatenate(v) for m, v in out.items()},
    )


@dataclass(frozen=True)
class OperatingPoint:
    """A threshold chosen on validation, by name."""

    name: str
    threshold: float
    rule: str


def operating_points(
    y: np.ndarray, s: np.ndarray, rules_flagged: int | None
) -> list[OperatingPoint]:
    """Thresholds from the validation scores: best F1, every budget, the rules' volume."""
    best = metrics.best_f1(y, s)
    points = [OperatingPoint("best_f1", best.threshold, "the highest validation F1")]
    for budget in BUDGETS:
        k = round(budget * len(s) / PER)
        points.append(
            OperatingPoint(
                f"budget_{budget:g}",
                metrics.threshold_for_budget(s, k),
                f"{budget:g} flagged transactions per 10,000 validation transactions",
            )
        )
    if rules_flagged:
        points.append(
            OperatingPoint(
                "rules_volume",
                metrics.threshold_for_budget(s, rules_flagged),
                "as many flagged validation transactions as the rules at their chosen thresholds",
            )
        )
    return points


def transaction_metrics(
    y: np.ndarray, s: np.ndarray, points: Sequence[OperatingPoint], typed: np.ndarray | None
) -> dict[str, Any]:
    """Ranking metrics and, at every operating point, the confusion counts and untyped recall."""
    result: dict[str, Any] = {
        "transactions": len(y),
        "laundering": int(y.sum()),
        "pr_auc": metrics.average_precision(y, s),
        "roc_auc": metrics.roc_auc(y, s),
        "precision_at_k": {
            f"{b:g}": metrics.precision_at_k(y, s, max(1, round(b * len(y) / PER))) for b in BUDGETS
        },
        "points": {},
    }
    for point in points:
        entry = metrics.at_threshold(y, s, point.threshold).to_dict()
        if typed is not None:
            flagged = s >= point.threshold
            untyped = (y == 1) & ~typed
            entry["untyped_recall"] = float(flagged[untyped].mean()) if untyped.any() else None
            entry["typed_recall"] = (
                float(flagged[(y == 1) & typed].mean()) if ((y == 1) & typed).any() else None
            )
        result["points"][point.name] = entry
    return result


def unit_metrics(
    accounts: pd.DataFrame,
    attempts: pd.DataFrame,
    split: str,
    column: str,
    points: Sequence[OperatingPoint],
) -> dict[str, Any]:
    """Account precision and recall, attempt recall and recall by typology at every point."""
    acc = accounts[accounts["split"] == split]
    att = attempts[attempts["split"] == split]
    bad = acc["is_laundering"].to_numpy(dtype=bool)
    out = {}
    for point in points:
        flagged = acc[column].to_numpy() >= point.threshold
        detected = att[column].to_numpy() >= point.threshold
        by_typology = {}
        for t in TYPOLOGIES:
            mask = (att["typology"] == t).to_numpy()
            by_typology[t] = {
                "attempts": int(mask.sum()),
                "detected": int(detected[mask].sum()),
                "recall": float(detected[mask].mean()) if mask.any() else None,
            }
        out[point.name] = {
            "accounts": len(acc),
            "laundering_accounts": int(bad.sum()),
            "flagged_accounts": int(flagged.sum()),
            "account_precision": float(bad[flagged].mean()) if flagged.any() else None,
            "account_recall": float(flagged[bad].mean()) if bad.any() else None,
            "attempts": len(att),
            "attempts_detected": int(detected.sum()),
            "attempt_recall": float(detected.mean()) if len(att) else None,
            "typology_recall": by_typology,
        }
    return out


def unit_scores(spark: Any, paths: DatasetPaths, scores_path: Path, columns: Sequence[str]):
    """The highest score of each (split, account) and (split, attempt), from the transactions
    of the split, on the units of ``fincrime.splits`` (``account_labels``, ``attempt_labels``).
    """
    from pyspark.sql import functions as F

    from fincrime.splits import with_split
    from fincrime.transforms import party_key

    cutoffs = read_cutoffs(paths)
    transactions = spark.read.parquet(str(paths.silver("transactions")))
    scores = spark.read.parquet(str(scores_path)).drop("split")
    rows = with_split(transactions, cutoffs).join(scores, on="transaction_id")
    keep = ["split", "is_laundering", *columns]
    ends = rows.select(party_key("sender").alias("account_key"), *keep).unionByName(
        rows.where(
            (F.col("sender_bank_id") != F.col("receiver_bank_id"))
            | (F.col("sender_account") != F.col("receiver_account"))
        ).select(party_key("receiver").alias("account_key"), *keep)
    )
    accounts = (
        ends.groupBy("split", "account_key")
        .agg(F.max("is_laundering").alias("is_laundering"), *(F.max(c).alias(c) for c in columns))
        .drop("account_key")
        .toPandas()
    )
    patterns = spark.read.parquet(str(paths.silver("pattern_transactions")))
    attempts = (
        rows.join(patterns.select("transaction_id", "attempt_id", "typology"), "transaction_id")
        .groupBy("split", "attempt_id", "typology")
        .agg(*(F.max(c).alias(c) for c in columns))
        .drop("attempt_id")
        .toPandas()
    )
    return accounts, attempts


# Rules and paper -----------------------------------------------------------------------------


def rules_reference(paths: DatasetPaths) -> dict[str, Any] | None:
    """The rules engine's headline metrics from ``gold/rules/evaluation.json`` and its
    validation budget curve, or None if the rules were not evaluated."""
    if not paths.rules_evaluation_file.exists():
        return None
    document = json.loads(paths.rules_evaluation_file.read_text(encoding="utf-8"))
    keys = (
        "alerts",
        "alerts_per_10k",
        "flagged_transactions",
        "transaction_precision",
        "transaction_recall",
        "transaction_f1",
        "untyped_transaction_recall",
        "account_precision",
        "account_recall",
        "attempt_recall",
    )
    points = {
        name: {k: values.get(k) for k in keys} for name, values in document["all_scenarios"].items()
    }
    curve_path = paths.rules_eval_table("budget_curve")
    curve = (
        pd.read_parquet(curve_path)[
            [
                "budget_alerts_per_10k",
                "flagged_transactions",
                "transaction_precision",
                "transaction_recall",
                "transaction_f1",
                "attempt_recall",
                "account_recall",
            ]
        ].to_dict("records")
        if curve_path.exists()
        else []
    )
    typology_path = paths.rules_eval_table("typology_recall")
    typology = {}
    if typology_path.exists():
        table = pd.read_parquet(typology_path)
        table = table[(table["scenario_id"] == "all") & (table["operating_point"] == "chosen")]
        for r in table.itertuples():
            recall = r.attempt_recall if r.typology != UNTYPED else r.transaction_recall
            typology.setdefault(r.split, {})[r.typology] = (
                None
                if recall is None or (isinstance(recall, float) and math.isnan(recall))
                else float(recall)
            )
    return {
        "budget_alerts_per_10k": document.get("budget_alerts_per_10k"),
        "best_f1_budget_alerts_per_10k": document.get("best_f1_budget_alerts_per_10k"),
        "points": points,
        "validation_budget_curve": curve,
        "typology_recall_chosen": typology,
    }


# The job -------------------------------------------------------------------------------------


def _peak_rss_gib() -> float | None:
    """The process's peak resident memory (Linux reports it in KiB); None where unknown."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)


def _pr_points(y: np.ndarray, s: np.ndarray, n: int = 200) -> dict[str, list[float]]:
    """The precision-recall curve thinned to about ``n`` points, for the figures."""
    _, precision, recall = metrics.pr_curve(y, s)
    if len(recall) > n:
        keep = np.unique(np.searchsorted(recall, np.linspace(0, recall[-1], n)))
        keep = np.clip(keep, 0, len(recall) - 1)
        precision, recall = precision[keep], recall[keep]
    return {"recall": recall.round(5).tolist(), "precision": precision.round(5).tolist()}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"not serialisable: {type(value)}")


def _flatten(prefix: str, value: Any, out: dict[str, float]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}_{k}" if prefix else str(k), v, out)
    elif isinstance(value, bool):
        return
    elif isinstance(value, int | float) and value is not None and math.isfinite(value):
        out[prefix] = float(value)


def write_shap(
    paths: DatasetPaths,
    booster: lgb.Booster,
    names: Sequence[str],
    labels: Labels,
    selected: Callable[[np.ndarray, np.ndarray], np.ndarray],
    out_dir: Path,
) -> int:
    """SHAP values (LightGBM ``pred_contrib``) of the selected test transactions to Parquet:
    ``transaction_id``, ``score``, ``shap_<feature>`` and ``shap_bias`` (raw-score units)."""
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [("transaction_id", pa.string()), ("score", pa.float64())]
        + [(f"shap_{n}", pa.float32()) for n in names]
        + [("shap_bias", pa.float32())]
    )
    written = 0
    with pq.ParquetWriter(out_dir / "part-00000.parquet", schema) as writer:
        for batch_ids, X, _ in batches(paths, TEST, names, labels):
            score = predict(booster, X)
            keep = selected(batch_ids.to_numpy(zero_copy_only=False), score)
            if not keep.any():
                continue
            contrib = booster.predict(
                X[keep], num_iteration=rounds(booster), pred_contrib=True
            ).astype(np.float32)
            columns = [batch_ids.filter(pa.array(keep)), pa.array(score[keep], pa.float64())]
            columns += [pa.array(contrib[:, j]) for j in range(contrib.shape[1])]
            writer.write_table(pa.Table.from_arrays(columns, schema=schema))
            written += int(keep.sum())
    return written


def train_model(
    paths: DatasetPaths,
    config: TrainConfig,
    *,
    spark_factory: Callable[[], Any] | None = None,
    run_name: str | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train, choose, score and record one run; return its ``metrics.json``."""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        log.info("%s: %s in %.1f s", paths.dataset, name, timings[name])
        return time.perf_counter()

    spec = model_spec(read_feature_spec(paths))
    names: list[str] = spec["features"]
    groups: dict[str, list[str]] = spec["groups"]
    cutoffs = read_cutoffs(paths)
    run = run_name or f"lgbm-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    labels = Labels.read(paths)

    if config.rescore_run:
        # Rescoring: the earlier run's models, read from their files; nothing is fitted.
        stop = load_split(paths, VALIDATION, names, labels, config.validation_negative_rate)
        previous = _rescored_run(paths, config.rescore_run, names)
        train = None
        loaded = {**previous["rows"], "early_stopping_rows": len(stop)}
        loaded["early_stopping_laundering"] = int(stop.y.sum())
        loaded.pop("scored", None)
        params = {**previous["hyperparameters"], "num_threads": config.threads}
        trials = previous["search"]
        model_dir = paths.model_files_dir / config.rescore_run
        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        checkpoints = None
    else:
        checkpoints = None
        train = load_split(paths, TRAIN, names, labels, config.negative_rate)
        stop = load_split(paths, VALIDATION, names, labels, config.validation_negative_rate)
        if train.y.sum() == 0 or stop.y.sum() == 0:
            raise ModelError("no laundering in train or validation")
        loaded = {
            "train_rows": len(train),
            "train_laundering": int(train.y.sum()),
            "early_stopping_rows": len(stop),
            "early_stopping_laundering": int(stop.y.sum()),
        }
        log.info(
            "train %d rows (%d laundering), validation for early stopping %d rows (%d laundering)",
            len(train),
            train.y.sum(),
            len(stop),
            stop.y.sum(),
        )
    step = lap("load", started)

    if not config.rescore_run:
        assert train is not None
        train_set, stop_set = datasets(train, stop, names, spec["categorical"])
        checkpoints = Checkpoints.of(paths, search_key(paths, spec, config))
        log.info("search and fitted models: %s (%s)", checkpoints.directory, checkpoints.key)
        params, booster, trials = search(train_set, stop_set, config, checkpoints)
        del train_set, stop_set
        step = lap("search", step)

    # The other models depend on the chosen hyperparameters: their saved files are named by them.
    chosen = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
    models: dict[str, tuple[lgb.Booster, list[int]]] = {MAIN: (booster, list(range(len(names))))}
    ablation_rounds = {}
    if config.ablations:
        for name, dropped in ABLATIONS.items():
            removed = {f for g in dropped for f in groups[g]}
            columns = [i for i, f in enumerate(names) if f not in removed]
            if checkpoints is None:
                model_file = paths.model_files_dir / str(config.rescore_run) / f"model_{name}.txt"
                ablation = lgb.Booster(model_file=str(model_file))
            else:
                ablation = checkpoints.fitted(
                    f"{name}-{chosen}", fit_ablation, params, train, stop, columns, spec, config
                )
            models[name] = (ablation, columns)
            ablation_rounds[name] = rounds(ablation)
        step = lap("ablations", step)
    del train
    if config.shuffled_labels:
        control_name = f"shuffled-{chosen}"
        if checkpoints is None:
            # The control of the rescored run, if its file is still among the checkpoints.
            saved = sorted((paths.model_files_dir / "search").glob(f"*/{control_name}.txt"))
            if len(saved) == 1:
                control = lgb.Booster(model_file=str(saved[0]))
            else:
                control = fit_shuffled(params, paths, labels, spec, rounds(booster), config)
        else:
            control = checkpoints.fitted(
                control_name,
                fit_shuffled,
                *(params, paths, labels, spec, rounds(booster), config),
            )
        models["shuffled_labels"] = (control, list(range(len(names))))
        step = lap("shuffled_labels", step)

    # Validation: every threshold is fixed here, before test is read.
    validation = score_split(paths, VALIDATION, names, labels, models)
    rules = rules_reference(paths)
    rules_flagged = None
    if rules and "validation:chosen" in rules["points"]:
        rules_flagged = rules["points"]["validation:chosen"]["flagged_transactions"]
    points = {
        m: operating_points(validation.y, validation.scores[m], rules_flagged) for m in models
    }
    step = lap("validation", step)

    importance_gain = booster.feature_importance("gain")
    rng = np.random.default_rng([config.seed, 2])
    sample = stop.X[rng.choice(len(stop), size=min(len(stop), SHAP_SAMPLE), replace=False)]
    contrib = booster.predict(sample, num_iteration=rounds(booster), pred_contrib=True)
    mean_abs_shap = np.abs(contrib[:, :-1]).mean(axis=0)
    del stop, sample, contrib
    step = lap("shap_validation_sample", step)

    # Test and tail: read once, after every choice above.
    scored = {VALIDATION: validation}
    evaluated = [m for m in models if m != "shuffled_labels"]
    for split in (TEST, TAIL):
        if (paths.features_table / f"split={split}").exists():
            scored[split] = score_split(
                paths, split, names, labels, {m: models[m] for m in evaluated}
            )
    step = lap("test", step)

    run_dir = paths.model_run_dir(run)
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    scores_path = run_dir / "scores"
    scores_path.mkdir()
    for split, s in scored.items():
        table = {"transaction_id": s.ids, "split": [split] * len(s.ids)}
        # Scores are kept as computed (doubles): every metric can be recomputed exactly.
        table.update({f"score_{m}": s.scores[m].astype(np.float64) for m in evaluated})
        pq.write_table(pa.table(table), scores_path / f"{split}.parquet")

    typed_of = {
        split: pc.is_in(pa.array(s.ids), value_set=labels.typed).to_numpy(zero_copy_only=False)
        for split, s in scored.items()
    }
    results: dict[str, Any] = {}
    for m in models:
        results[m] = {}
        for split, s in scored.items():
            if m not in s.scores:
                continue
            results[m][split] = transaction_metrics(s.y, s.scores[m], points[m], typed_of[split])
    if TEST in scored and TAIL in scored:
        both_y = np.concatenate([scored[TEST].y, scored[TAIL].y])
        for m in evaluated:
            both = np.concatenate([scored[TEST].scores[m], scored[TAIL].scores[m]])
            results[m]["test_with_tail"] = transaction_metrics(both_y, both, points[m], None)

    if spark_factory is not None:
        accounts, attempts = unit_scores(
            spark_factory(), paths, scores_path, [f"score_{m}" for m in evaluated]
        )
        for m in evaluated:
            for split in scored:
                units = unit_metrics(accounts, attempts, split, f"score_{m}", points[m])
                for point, values in units.items():
                    results[m][split]["points"][point].update(values)
        step = lap("units", step)

    shap_dir = run_dir / "shap_test"
    shap_rows = 0
    if TEST in scored:
        selector = _shap_selector(config.shap_rows, points[MAIN])
        shap_rows = write_shap(paths, booster, names, labels, selector, shap_dir)
        step = lap("shap", step)

    model_dir = paths.model_files_dir / run
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "model.txt"), num_iteration=rounds(booster))
    for name in ABLATIONS:
        if name in models:
            models[name][0].save_model(str(model_dir / f"model_{name}.txt"))

    best_f1 = next(p for p in points[MAIN] if p.name == "best_f1")
    curves = {
        split: _pr_points(s.y, s.scores[MAIN]) for split, s in scored.items() if split != TAIL
    }
    order = np.argsort(-importance_gain)
    importance = [
        {
            "feature": names[i],
            "group": next(g for g, fs in groups.items() if names[i] in fs),
            "gain": float(importance_gain[i]),
            "gain_share": float(importance_gain[i] / (importance_gain.sum() or 1.0)),
            "mean_abs_shap": float(mean_abs_shap[i]),
        }
        for i in order
    ]
    timings["total"] = round(time.perf_counter() - started, 1)
    document = {
        "dataset": paths.dataset,
        "run": run,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": asdict(config),
        "cutoffs": cutoffs.to_dict(),
        "features": {
            "count": len(names),
            "groups": {g: len(f) for g, f in groups.items()},
            "excluded": spec["excluded"],
        },
        "hyperparameters": {k: v for k, v in params.items() if k not in ("num_threads",)},
        "best_iteration": rounds(booster),
        "ablation_rounds": ablation_rounds,
        "threshold": {"rule": best_f1.rule, "value": best_f1.threshold},
        "operating_points": {
            m: [{"name": p.name, "threshold": p.threshold, "rule": p.rule} for p in points[m]]
            for m in models
        },
        "results": results,
        "rules": rules,
        "paper_f1_reported": PAPER_F1.get(paths.dataset),
        "importance": importance,
        "curves": curves,
        "search": trials,
        "rows": {**loaded, "scored": {split: len(s.ids) for split, s in scored.items()}},
        "shap_test_rows": shap_rows,
        "peak_python_rss_gib": _peak_rss_gib(),
        "timings_s": timings,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(document, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    paths.latest_model_file.write_text(json.dumps({"run": run}) + "\n", encoding="utf-8")
    if log_mlflow:
        document["mlflow_run_id"] = log_run(paths, document, model_dir, run_dir, names)
        (run_dir / "metrics.json").write_text(
            json.dumps(document, indent=2, default=_json_default) + "\n", encoding="utf-8"
        )
    return document


def _rescored_run(paths: DatasetPaths, run: str, names: Sequence[str]) -> dict[str, Any]:
    """The ``metrics.json`` of the run to rescore, checked against the current features."""
    path = paths.model_run_dir(run) / "metrics.json"
    if not path.exists():
        raise ModelError(f"{path} not found: no run {run} to rescore")
    previous = json.loads(path.read_text(encoding="utf-8"))
    model_file = paths.model_files_dir / run / "model.txt"
    if not model_file.exists():
        raise ModelError(f"{model_file} not found: no model of run {run} to rescore")
    used = lgb.Booster(model_file=str(model_file)).feature_name()
    if list(used) != list(names):
        raise ModelError(f"run {run} was fitted on other features than the current table's")
    return previous


def _shap_selector(
    rule: str, points: Sequence[OperatingPoint]
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """``all``, or ``top:<budget>``: test rows at or above that budget's validation threshold."""
    if rule == "all":
        return lambda ids, score: np.ones(len(ids), dtype=bool)
    if rule.startswith("top:"):
        name = f"budget_{float(rule.split(':', 1)[1]):g}"
        threshold = next(p.threshold for p in points if p.name == name)
        return lambda ids, score: score >= threshold
    raise ModelError(f"unknown SHAP selection {rule!r}")


def log_run(
    paths: DatasetPaths,
    document: dict[str, Any],
    model_dir: Path,
    run_dir: Path,
    names: Sequence[str],
) -> str:
    """Record the run in the local MLflow store; return its id."""
    # MLflow records the git commit of the working directory through GitPython when it can;
    # the image has no git executable, so silence GitPython's warning about it.
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    import mlflow
    import mlflow.lightgbm

    from fincrime import model_report

    store = paths.mlflow_dir
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(store / 'mlflow.db').resolve().as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{paths.dataset}-{document['run']}") as active:
        mlflow.set_tags({"dataset": paths.dataset, "run": document["run"]})
        mlflow.log_params({f"config.{k}": v for k, v in document["config"].items()})
        mlflow.log_params({f"lgbm.{k}": v for k, v in document["hyperparameters"].items()})
        mlflow.log_params(
            {
                "threshold": document["threshold"]["value"],
                "threshold_rule": document["threshold"]["rule"],
                "best_iteration": document["best_iteration"],
                "n_features": len(names),
                "validation_start": document["cutoffs"]["validation_start"],
                "test_start": document["cutoffs"]["test_start"],
                "test_end": document["cutoffs"]["test_end"],
            }
        )
        flat: dict[str, float] = {}
        for m, by_split in document["results"].items():
            for split, values in by_split.items():
                head = {k: v for k, v in values.items() if k != "points"}
                head["points"] = {
                    p: {
                        k: v
                        for k, v in pv.items()
                        if k
                        in (
                            "precision",
                            "recall",
                            "f1",
                            "flagged",
                            "account_recall",
                            "attempt_recall",
                            "untyped_recall",
                        )
                    }
                    for p, pv in values["points"].items()
                }
                _flatten(f"{m}.{split}", head, flat)
        mlflow.log_metrics({k.replace(":", "_"): v for k, v in flat.items()})
        mlflow.log_dict({"features": list(names)}, "features.json")
        mlflow.log_artifact(str(run_dir / "metrics.json"))
        mlflow.log_artifact(str(paths.features_file), artifact_path="feature_spec")
        figures = run_dir / "figures"
        for path in model_report.run_figures(document, figures):
            mlflow.log_artifact(str(path), artifact_path="figures")
        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        mlflow.lightgbm.log_model(booster, name="model")
        return active.info.run_id
