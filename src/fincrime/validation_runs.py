"""Retrainings and controls of the independent validation, around the LightGBM champion.

``fincrime validate-runs --dataset <name> --what <run kinds>`` fits models next to the
champion, never in its place: the champion's files, scores and ``gold/model/latest.json`` are
read, not written. Every result goes to ``gold/validation/runs/<name>.json`` and every model
file to ``data/models/<dataset>/validation/``; a run whose result exists is skipped, so the
command resumes after an interruption. The kinds:

* ``seeds``: the champion's protocol again with other seeds. A seed changes LightGBM's own
  randomness (bagging, feature sampling) *and* which licit train rows are kept: the champion
  keeps the rows whose first eight hexadecimal digits of the transaction id fall under the
  sampling rate, seed ``k`` a hash of the whole id salted with ``k`` (``uniform_window``), an
  independent draw. Early stopping, thresholds (fixed on validation) and the single read of
  test and the tail are as in ``fincrime.model``.
* ``controls``: the shuffled-label control with other permutations of the train labels, the
  champion's hyperparameters and rounds, no early stopping; and the champion's own control
  file scored again. Each is scored on validation only, overall and within strata (payment
  format, typed and untyped laundering, amount bands), to see where its ranking comes from.
* ``hyperparameters``: a seeded random draw of hyperparameter sets from ``model.SPACE``, each
  fitted with early stopping and scored on the full validation split only. Test is not read.
  Early stopping only counts from ``HP_MIN_ROUNDS`` rounds on: with a high learning rate and
  positive weight, validation PR-AUC can peak at the first tree and fall for the next
  ``early_stopping_rounds``, and a one-tree model says nothing about its region of the space.
* ``random_split``: a time-agnostic control. The rows of the documented period are dealt into
  train, validation and test at random (60/20/20, from another salted draw of the id)
  instead of by time, and the champion's protocol runs on that split.
* ``adversarial``: label-free classifiers that tell one split's rows from another's (train
  from validation, train from test, validation from test), on every feature of the table and
  on the model's features without the calendar ones; a feature that separates splits well is a
  proxy of the clock. Then the champion's test PR-AUC with each of the most separating
  features (and ``hour`` and ``weekday``) permuted.

No run here changes a choice of the champion: they measure how much its numbers could move.
"""

import json
import logging
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds

from fincrime import metrics
from fincrime.datasets import DatasetPaths
from fincrime.features import read_feature_spec
from fincrime.model import (
    BASE_PARAMS,
    BATCH_ROWS,
    SPACE,
    Labels,
    ModelError,
    OperatingPoint,
    model_spec,
    operating_points,
    rules_reference,
    uniform_from_ids,
)
from fincrime.splits import TAIL, TEST, TRAIN, VALIDATION
from fincrime.validation_stats import Sorted, weighted_average_precision, weighted_roc_auc

log = logging.getLogger(__name__)

RUN_KINDS = ("seeds", "controls", "hyperparameters", "random_split", "adversarial")
DEFAULT_SEEDS = (1, 2, 3, 4)
DEFAULT_CONTROL_SEEDS = (1, 2, 3, 4)
DEFAULT_HP_DRAWS = 6
HP_SEED = 2026
# A hyperparameter draw keeps at least this many trees (the best round is chosen from here on).
HP_MIN_ROUNDS = 200
SUMMARY_POINTS = ("best_f1", "budget_10", "budget_100")
ADVERSARIAL_ROWS = 250_000  # rows per side
ADVERSARIAL_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_child_samples": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "max_bin": 255,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
    "seed": 7,
}
ADVERSARIAL_ROUNDS = 300
PERMUTED_ALWAYS = ("hour", "weekday")
CALENDAR_FEATURES = ("hour", "weekday")
PERMUTED_TOP = 5
# Salts of the independent uniform draws per transaction (``uniform_window``).
WINDOW_RANDOM_SPLIT, WINDOW_RANDOM_SAMPLE, WINDOW_ADVERSARIAL, WINDOW_HALF = 105, 106, 103, 104
WINDOW_PERMUTATION_SAMPLE = 107


# The champion ---------------------------------------------------------------------------------


@dataclass
class Champion:
    """The latest LightGBM run of a dataset, as written by ``fincrime train``."""

    paths: DatasetPaths
    run: str
    document: dict[str, Any]
    spec: dict[str, Any]

    @classmethod
    def of(cls, paths: DatasetPaths) -> "Champion":
        if not paths.latest_model_file.exists():
            raise ModelError(f"{paths.latest_model_file} not found; run: fincrime train")
        run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
        document = json.loads((paths.model_run_dir(run) / "metrics.json").read_text("utf-8"))
        return cls(paths, run, document, model_spec(read_feature_spec(paths)))

    @property
    def names(self) -> list[str]:
        return list(self.spec["features"])

    @property
    def categorical(self) -> list[str]:
        return [c for c in self.spec["categorical"] if c in self.names]

    @property
    def params(self) -> dict[str, Any]:
        return {**self.document["hyperparameters"], "num_threads": 0}

    @property
    def rounds(self) -> int:
        return int(self.document["best_iteration"])

    @property
    def config(self) -> dict[str, Any]:
        return self.document["config"]

    @property
    def model_file(self) -> Path:
        return self.paths.model_files_dir / self.run / "model.txt"

    def booster(self) -> lgb.Booster:
        return lgb.Booster(model_file=str(self.model_file))

    def points(self) -> list[OperatingPoint]:
        return [OperatingPoint(**p) for p in self.document["operating_points"]["main"]]

    def threshold(self, name: str) -> float:
        return next(p.threshold for p in self.points() if p.name == name)


def runs_dir(paths: DatasetPaths) -> Path:
    return paths.gold_dir / "validation" / "runs"


def run_models_dir(paths: DatasetPaths) -> Path:
    return paths.model_files_dir / "validation"


# Reading rows ---------------------------------------------------------------------------------


_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """The SplitMix64 finaliser (Steele, Lea and Flood 2014), elementwise on uint64."""
    x = x + _GOLDEN
    x = (x ^ (x >> np.uint64(30))) * _MIX1
    x = (x ^ (x >> np.uint64(27))) * _MIX2
    return x ^ (x >> np.uint64(31))


def uniform_window(ids: pa.Array | pa.ChunkedArray, salt: int) -> np.ndarray:
    """A number in [0, 1) per transaction id; each ``salt`` is an independent draw.

    Salt 0 is the champion's own draw (``model.uniform_from_ids``, the id's first eight
    hexadecimal digits). Any other salt hashes the id's 96 bits (24 hexadecimal digits) with the
    salt through SplitMix64, so the draw depends on neither the label nor the row order.
    """
    if isinstance(ids, pa.ChunkedArray):
        ids = ids.combine_chunks()
    if salt == 0:
        return uniform_from_ids(ids)
    words = [
        (uniform_from_ids(pc.utf8_slice_codeunits(ids, 8 * w, 8 * w + 8)) * 16**8).astype(np.uint64)
        for w in range(3)
    ]
    x = (words[0] << np.uint64(32)) | words[1]
    salted = np.uint64((salt * int(_MIX1)) & 0xFFFFFFFFFFFFFFFF)
    x = _splitmix64(x ^ _splitmix64(words[2] + salted))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def feature_batches(
    paths: DatasetPaths, split: str, names: Sequence[str], labels: Labels
) -> Iterator[tuple[pa.Array, np.ndarray, np.ndarray]]:
    """``(ids, X, y)`` of a split of ``gold/features`` in batches, in file order."""
    location = paths.features_table / f"split={split}"
    if not location.exists():
        raise ModelError(f"{location} not found; run: fincrime features --dataset ...")
    dataset = pds.dataset(location, format="parquet")
    for batch in dataset.to_batches(columns=["transaction_id", *names], batch_size=BATCH_ROWS):
        if batch.num_rows == 0:
            continue
        ids = batch.column(0)
        X = np.empty((batch.num_rows, len(names)), dtype=np.float32)
        for j in range(len(names)):
            X[:, j] = batch.column(j + 1).to_numpy(zero_copy_only=False)
        y = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
        yield ids, X, y.astype(np.int8)


@dataclass
class Rows:
    X: np.ndarray
    y: np.ndarray
    weight: np.ndarray | None = None
    # A uniform per row from another salted draw (``sample_rows(extra=...)``).
    u: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.y)


def sample_rows(
    paths: DatasetPaths,
    splits: Sequence[str],
    names: Sequence[str],
    labels: Labels,
    keep: Callable[[pa.Array, np.ndarray], np.ndarray],
    extra: int | None = None,
) -> Rows:
    """The rows of ``splits`` that ``keep(ids, y)`` keeps; with ``extra``, also the uniform of
    that salt for each kept row."""
    xs, ys, us = [], [], []
    for split in splits:
        for ids, X, y in feature_batches(paths, split, names, labels):
            mask = keep(ids, y)
            xs.append(X[mask])
            ys.append(y[mask])
            if extra is not None:
                us.append(uniform_window(ids, extra)[mask])
    if not ys:
        raise ModelError(f"no rows in {list(splits)}")
    return Rows(
        np.concatenate(xs), np.concatenate(ys), u=np.concatenate(us) if extra is not None else None
    )


def negative_sample(rate: float, window: int) -> Callable[[pa.Array, np.ndarray], np.ndarray]:
    """Every laundering row and ``rate`` of the others, from the draw of ``window``."""

    def keep(ids: pa.Array, y: np.ndarray) -> np.ndarray:
        if rate >= 1.0:
            return np.ones(len(y), dtype=bool)
        return (y == 1) | (uniform_window(ids, window) < rate)

    return keep


def lgb_dataset(
    rows: Rows, names: Sequence[str], categorical: Sequence[str], reference: Any = None
) -> lgb.Dataset:
    """A LightGBM dataset that drops its raw matrix once binned (to keep memory low)."""
    data = lgb.Dataset(
        rows.X,
        label=rows.y,
        weight=rows.weight,
        feature_name=list(names),
        categorical_feature=list(categorical),
        reference=reference,
        free_raw_data=True,
        params={"max_bin": BASE_PARAMS["max_bin"], "feature_pre_filter": False},
    )
    return data.construct()


def early_stopping_from(min_rounds: int, patience: int) -> Callable[[Any], None]:
    """LightGBM's early stopping on the first metric, with the best round chosen among rounds
    ``min_rounds`` and later only (``min_rounds`` 1 is LightGBM's own rule)."""
    best: dict[str, Any] = {"round": -1, "score": None, "results": None}

    def callback(env: Any) -> None:
        results = env.evaluation_result_list
        _, _, score, higher_is_better = results[0]
        done = env.iteration + 1
        if done >= min_rounds:
            better = best["score"] is None or (
                score > best["score"] if higher_is_better else score < best["score"]
            )
            if better:
                best.update({"round": env.iteration, "score": score, "results": results})
        last = env.iteration == env.end_iteration - 1
        if best["round"] >= 0 and (env.iteration - best["round"] >= patience or last):
            raise lgb.callback.EarlyStopException(best["round"], best["results"])

    callback.order = 30  # type: ignore[attr-defined]
    return callback


def fit_early(
    params: dict[str, Any],
    train: lgb.Dataset,
    stop: lgb.Dataset,
    max_rounds: int,
    patience: int,
    min_rounds: int = 1,
) -> lgb.Booster:
    return lgb.train(
        params,
        train,
        num_boost_round=max_rounds,
        valid_sets=[stop],
        valid_names=["validation"],
        callbacks=[early_stopping_from(min_rounds, patience)],
    )


def booster_rounds(booster: lgb.Booster) -> int:
    best = booster.best_iteration
    return int(best) if best and best > 0 else int(booster.current_iteration())


def score(
    booster: lgb.Booster,
    paths: DatasetPaths,
    split: str,
    names: Sequence[str],
    labels: Labels,
    columns: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Scores and labels of a whole split, and the requested feature columns (by name)."""
    rounds = booster_rounds(booster)
    ss, ys, cols = [], [], {c: [] for c in columns or {}}
    for _, X, y in feature_batches(paths, split, names, labels):
        ss.append(booster.predict(X, num_iteration=rounds))
        ys.append(y)
        for c, j in (columns or {}).items():
            cols[c].append(X[:, j].copy())
    return (
        np.concatenate(ss),
        np.concatenate(ys),
        {c: np.concatenate(v) for c, v in cols.items()},
    )


def summarise(y: np.ndarray, s: np.ndarray, points: Sequence[OperatingPoint]) -> dict[str, Any]:
    """PR-AUC, ROC-AUC and the confusion counts at the summary operating points."""
    out: dict[str, Any] = {
        "rows": len(y),
        "laundering": int(y.sum()),
        "pr_auc": metrics.average_precision(y, s),
        "roc_auc": metrics.roc_auc(y, s),
        "points": {},
    }
    for p in points:
        if p.name in SUMMARY_POINTS:
            out["points"][p.name] = metrics.at_threshold(y, s, p.threshold).to_dict()
    return out


def _write(path: Path, document: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(document, indent=2, default=_default) + "\n", encoding="utf-8")
    partial.replace(path)
    return document


def _default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"not serialisable: {type(value)}")


def _done(path: Path) -> dict[str, Any] | None:
    if path.exists():
        log.info("%s: done earlier, skipped", path.name)
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _peak_rss_gib() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)


# Seeds ----------------------------------------------------------------------------------------


def protocol_run(
    champion: Champion,
    labels: Labels,
    *,
    name: str,
    params: dict[str, Any],
    train_rows: Callable[[], Rows],
    stop_rows: Callable[[], Rows],
    evaluate: Callable[[lgb.Booster], dict[str, Any]],
    extra: dict[str, Any],
    min_rounds: int = 1,
) -> dict[str, Any]:
    """Fit with early stopping (or read the saved model), then ``evaluate`` it."""
    path = runs_dir(champion.paths) / f"{name}.json"
    if (done := _done(path)) is not None:
        return done
    started = time.perf_counter()
    model_path = run_models_dir(champion.paths) / f"{name}.txt"
    names, cats = champion.names, champion.categorical
    if model_path.exists():
        booster = lgb.Booster(model_file=str(model_path))
        fit_s = None
    else:
        train = lgb_dataset(train_rows(), names, cats)
        stop = lgb_dataset(stop_rows(), names, cats, reference=train)
        t0 = time.perf_counter()
        booster = fit_early(
            params,
            train,
            stop,
            champion.config["max_rounds"],
            champion.config["early_stopping_rounds"],
            min_rounds,
        )
        fit_s = round(time.perf_counter() - t0, 1)
        del train, stop
        model_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(model_path), num_iteration=booster_rounds(booster))
    document = {
        "dataset": champion.paths.dataset,
        "run": name,
        "champion_run": champion.run,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **extra,
        "params": {k: v for k, v in params.items() if k != "num_threads"},
        "rounds": booster_rounds(booster),
        **evaluate(booster),
        "fit_s": fit_s,
        "total_s": round(time.perf_counter() - started, 1),
        "peak_python_rss_gib": _peak_rss_gib(),
    }
    return _write(path, document)


def temporal_evaluation(
    champion: Champion, labels: Labels
) -> Callable[[lgb.Booster], dict[str, Any]]:
    """Thresholds fixed on the full validation split, then test and the tail scored once."""
    paths, names = champion.paths, champion.names

    def evaluate(booster: lgb.Booster) -> dict[str, Any]:
        sv, yv, _ = score(booster, paths, VALIDATION, names, labels)
        rules = rules_reference(paths)
        flagged = None
        if rules and "validation:chosen" in rules["points"]:
            flagged = rules["points"]["validation:chosen"]["flagged_transactions"]
        points = operating_points(yv, sv, flagged)
        results = {VALIDATION: summarise(yv, sv, points)}
        for split in (TEST, TAIL):
            if (paths.features_table / f"split={split}").exists():
                s, y, _ = score(booster, paths, split, names, labels)
                results[split] = summarise(y, s, points)
        return {
            "thresholds": {p.name: p.threshold for p in points if p.name in SUMMARY_POINTS},
            "results": results,
        }

    return evaluate


def run_seeds(champion: Champion, labels: Labels, seeds: Sequence[int]) -> list[dict[str, Any]]:
    cfg = champion.config
    out = []
    names = champion.names
    for seed in seeds:
        if seed < 1:
            raise ValueError("seed 0 is the champion's own draw; use seeds from 1")
        out.append(
            protocol_run(
                champion,
                labels,
                name=f"seed-{seed}",
                params={**champion.params, "seed": seed},
                train_rows=lambda s=seed: sample_rows(
                    champion.paths,
                    [TRAIN],
                    names,
                    labels,
                    negative_sample(cfg["negative_rate"], s),
                ),
                stop_rows=lambda s=seed: sample_rows(
                    champion.paths,
                    [VALIDATION],
                    names,
                    labels,
                    negative_sample(cfg["validation_negative_rate"], s),
                ),
                evaluate=temporal_evaluation(champion, labels),
                extra={"kind": "seed", "seed": seed, "sample_window": seed},
            )
        )
    return out


# Hyperparameters ------------------------------------------------------------------------------


def draw_hyperparameters(count: int, seed: int = HP_SEED) -> list[dict[str, Any]]:
    """``count`` points of ``model.SPACE`` drawn uniformly (log-uniformly where marked)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        point: dict[str, Any] = {}
        for name, (low, high, log_scale) in SPACE.items():
            u = rng.random()
            value = (
                math.exp(math.log(low) + u * (math.log(high) - math.log(low)))
                if log_scale
                else low + u * (high - low)
            )
            point[name] = round(value) if isinstance(low, int) else float(value)
        out.append(point)
    return out


def run_hyperparameters(
    champion: Champion, labels: Labels, draws: int, seed: int = HP_SEED
) -> list[dict[str, Any]]:
    """Each drawn set fitted like a search trial and scored on the full validation split."""
    cfg, names, paths = champion.config, champion.names, champion.paths

    def evaluate(booster: lgb.Booster) -> dict[str, Any]:
        sv, yv, _ = score(booster, paths, VALIDATION, names, labels)
        best = metrics.best_f1(yv, sv)
        return {
            "results": {
                VALIDATION: {
                    "pr_auc": metrics.average_precision(yv, sv),
                    "roc_auc": metrics.roc_auc(yv, sv),
                    "best_f1": best.f1,
                }
            }
        }

    def train_rows() -> Rows:
        return sample_rows(paths, [TRAIN], names, labels, negative_sample(cfg["negative_rate"], 0))

    def stop_rows() -> Rows:
        rate = cfg["validation_negative_rate"]
        return sample_rows(paths, [VALIDATION], names, labels, negative_sample(rate, 0))

    out = []
    base = {k: v for k, v in champion.params.items() if k not in SPACE}
    for i, point in enumerate(draw_hyperparameters(draws, seed)):
        out.append(
            protocol_run(
                champion,
                labels,
                name=f"hp-{i}",
                params={**base, **point},
                train_rows=train_rows,
                stop_rows=stop_rows,
                evaluate=evaluate,
                extra={
                    "kind": "hyperparameters",
                    "draw": i,
                    "draw_seed": seed,
                    "min_rounds": HP_MIN_ROUNDS,
                },
                min_rounds=HP_MIN_ROUNDS,
            )
        )
    return out


# Shuffled-label controls ----------------------------------------------------------------------

AMOUNT_BANDS = (1e3, 1e4, 1e5, 1e6)


def stratified_auc(
    y: np.ndarray,
    s: np.ndarray,
    strata: np.ndarray,
    min_positives: int = 20,
) -> dict[str, Any]:
    """ROC-AUC within each stratum with enough laundering, and their positive-weighted mean."""
    out: dict[str, Any] = {}
    weighted, total = 0.0, 0
    for value in np.unique(strata[np.isfinite(strata)] if strata.dtype.kind == "f" else strata):
        mask = strata == value
        k = int(y[mask].sum())
        if k < min_positives or k == mask.sum():
            continue
        auc = metrics.roc_auc(y[mask], s[mask])
        out[str(value)] = {"laundering": k, "rows": int(mask.sum()), "roc_auc": auc}
        if auc is not None:
            weighted += auc * k
            total += k
    return {"strata": out, "within_mean": weighted / total if total else None}


DENSITY_FEATURES = ("payment_format", "payment_currency", "receiving_currency", "cross_bank")
DENSITY_SAMPLE = 0.05


def _cell(cols: dict[str, np.ndarray], edges: np.ndarray) -> np.ndarray:
    """A cell id per row: the codes of ``DENSITY_FEATURES`` and the amount's train decile."""
    key = np.digitize(cols["amount_usd"], edges).astype(np.int64)
    for name in DENSITY_FEATURES:
        if name not in cols:
            continue
        code = np.nan_to_num(cols[name], nan=-1.0).astype(np.int64) + 1
        key = key * 64 + code
    return key


def train_density(
    paths: DatasetPaths, names: Sequence[str], labels: Labels
) -> Callable[[dict[str, np.ndarray]], np.ndarray]:
    """How common a row's kind of transfer is in train: the share of a 5% train sample in the
    same cell of payment format, currencies, route and amount decile (no label is read)."""
    wanted = [c for c in (*DENSITY_FEATURES, "amount_usd") if c in names]
    index = [names.index(c) for c in wanted]
    rows = sample_rows(
        paths, [TRAIN], names, labels, lambda ids, y: uniform_window(ids, 0) < DENSITY_SAMPLE
    )
    cols = {c: rows.X[:, j] for c, j in zip(wanted, index, strict=True)}
    edges = np.quantile(
        cols["amount_usd"][np.isfinite(cols["amount_usd"])], np.linspace(0, 1, 11)[1:-1]
    )
    cells, counts = np.unique(_cell(cols, edges), return_counts=True)
    total = len(rows)

    def density(values: dict[str, np.ndarray]) -> np.ndarray:
        key = _cell(values, edges)
        at = np.searchsorted(cells, key)
        found = (at < len(cells)) & (cells[np.minimum(at, len(cells) - 1)] == key)
        out = np.zeros(len(key))
        out[found] = counts[at[found]] / total
        return out

    return density


def control_evaluation(
    champion: Champion, labels: Labels, champion_scores: np.ndarray | None
) -> Callable[[lgb.Booster], dict[str, Any]]:
    """A control scored on validation: overall, within strata (payment format, amount band,
    how common the kind of transfer is in train) and against the champion."""
    paths, names = champion.paths, champion.names
    columns = {c: names.index(c) for c in (*DENSITY_FEATURES, "amount_usd") if c in names}
    typed_ids = labels.typed
    density_of = train_density(paths, names, labels)

    def evaluate(booster: lgb.Booster) -> dict[str, Any]:
        s, y, cols = score(booster, paths, VALIDATION, names, labels, columns)
        density = density_of(cols)
        deciles = np.digitize(density, np.unique(np.quantile(density, np.linspace(0, 1, 11)[1:-1])))
        ids = pds.dataset(paths.features_table / f"split={VALIDATION}", format="parquet")
        tid = ids.to_table(columns=["transaction_id"])["transaction_id"]
        typed = pc.is_in(tid, value_set=typed_ids).to_numpy(zero_copy_only=False)
        licit = y == 0
        bands = np.digitize(cols["amount_usd"], AMOUNT_BANDS).astype(float)
        bands[~np.isfinite(cols["amount_usd"])] = np.nan
        typed_mask = licit | (typed & (y == 1))
        untyped_mask = licit | (~typed & (y == 1))
        result = {
            "roc_auc": metrics.roc_auc(y, s),
            "pr_auc": metrics.average_precision(y, s),
            "prevalence": float(y.mean()),
            "typed_vs_licit_roc_auc": metrics.roc_auc(y[typed_mask], s[typed_mask]),
            "untyped_vs_licit_roc_auc": metrics.roc_auc(y[untyped_mask], s[untyped_mask]),
            "by_payment_format": stratified_auc(y, s, cols["payment_format"]),
            "by_amount_band": stratified_auc(y, s, bands),
            "score_quantiles_licit": np.quantile(s[licit], [0.1, 0.5, 0.9]).tolist(),
            "score_quantiles_laundering": np.quantile(s[~licit], [0.1, 0.5, 0.9]).tolist(),
        }
        rng = np.random.default_rng(0)
        pick = rng.choice(len(s), size=min(len(s), 200_000), replace=False)
        if champion_scores is not None and len(champion_scores) == len(s):
            result["spearman_with_champion"] = _spearman(s[pick], champion_scores[pick])
        licit_pick = pick[licit[pick]]
        result["train_density"] = {
            "spearman_with_score_licit": _spearman(s[licit_pick], density[licit_pick]),
            "median_licit": float(np.median(density[licit])),
            "median_laundering": float(np.median(density[~licit])),
            "laundering_vs_licit_roc_auc": metrics.roc_auc(y, density),
        }
        result["by_train_density_decile"] = stratified_auc(y, s, deciles.astype(float))
        return {"results": {VALIDATION: result}}

    return evaluate


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def shuffled_rows(
    paths: DatasetPaths, names: Sequence[str], labels: Labels, rate: float, seed: int
) -> Rows:
    """Train with its labels permuted over the whole split (generator ``[seed, 1]``, as
    ``model.load_shuffled``), then every positive and ``rate`` of the others kept."""
    location = paths.features_table / f"split={TRAIN}"
    ids = pds.dataset(location, format="parquet").to_table(columns=["transaction_id"])
    real = pc.is_in(ids["transaction_id"], value_set=labels.laundering).to_numpy(
        zero_copy_only=False
    )
    permuted = np.random.default_rng([seed, 1]).permutation(real.astype(np.int8))
    del ids, real
    xs, ys, offset = [], [], 0
    for batch_ids, X, _ in feature_batches(paths, TRAIN, names, labels):
        y = permuted[offset : offset + len(X)]
        offset += len(X)
        keep = (y == 1) | (uniform_window(batch_ids, 0) < rate)
        xs.append(X[keep])
        ys.append(y[keep])
    if offset != len(permuted):
        raise ModelError("train changed while it was read")
    return Rows(np.concatenate(xs), np.concatenate(ys))


def champion_control_file(champion: Champion) -> Path | None:
    """The champion's own shuffled-label control, saved by its search."""
    import hashlib

    chosen = hashlib.sha256(
        json.dumps(
            {k: v for k, v in champion.document["hyperparameters"].items()} | {"num_threads": 0},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:8]
    found = sorted((champion.paths.model_files_dir / "search").glob(f"*/shuffled-{chosen}.txt"))
    if not found:
        found = sorted((champion.paths.model_files_dir / "search").glob("*/shuffled-*.txt"))
    return found[-1] if found else None


def run_controls(champion: Champion, labels: Labels, seeds: Sequence[int]) -> list[dict[str, Any]]:
    paths, names = champion.paths, champion.names
    champion_scores, _, _ = score(champion.booster(), paths, VALIDATION, names, labels)
    evaluate = control_evaluation(champion, labels, champion_scores)
    out = []
    original = champion_control_file(champion)
    path = runs_dir(paths) / "control-champion.json"
    if original is not None and (done := _done(path)) is None:
        started = time.perf_counter()
        booster = lgb.Booster(model_file=str(original))
        document = {
            "dataset": paths.dataset,
            "run": "control-champion",
            "champion_run": champion.run,
            "kind": "control",
            "permutation_seed": champion.config["seed"],
            "model_file": original.name,
            "rounds": booster_rounds(booster),
            **evaluate(booster),
            "total_s": round(time.perf_counter() - started, 1),
        }
        out.append(_write(path, document))
    elif original is not None:
        out.append(done)
    for seed in seeds:
        name = f"control-{seed}"
        path = runs_dir(paths) / f"{name}.json"
        if (done := _done(path)) is not None:
            out.append(done)
            continue
        started = time.perf_counter()
        model_path = run_models_dir(paths) / f"{name}.txt"
        if model_path.exists():
            booster = lgb.Booster(model_file=str(model_path))
        else:
            rows = shuffled_rows(paths, names, labels, champion.config["negative_rate"], seed)
            data = lgb_dataset(rows, names, champion.categorical)
            del rows
            booster = lgb.train(champion.params, data, num_boost_round=champion.rounds)
            del data
            model_path.parent.mkdir(parents=True, exist_ok=True)
            booster.save_model(str(model_path))
        document = {
            "dataset": paths.dataset,
            "run": name,
            "champion_run": champion.run,
            "kind": "control",
            "permutation_seed": seed,
            "rounds": booster_rounds(booster),
            **evaluate(booster),
            "total_s": round(time.perf_counter() - started, 1),
            "peak_python_rss_gib": _peak_rss_gib(),
        }
        out.append(_write(path, document))
    return out


# Random split ---------------------------------------------------------------------------------


def run_random_split(champion: Champion, labels: Labels) -> dict[str, Any]:
    """The champion's protocol on a split that ignores time (``RANDOM_SPLIT`` window)."""
    paths, names, cfg = champion.paths, champion.names, champion.config
    documented = (TRAIN, VALIDATION, TEST)

    def part(low: float, high: float, rate: float) -> Callable[[pa.Array, np.ndarray], np.ndarray]:
        def keep(ids: pa.Array, y: np.ndarray) -> np.ndarray:
            u = uniform_window(ids, WINDOW_RANDOM_SPLIT)
            inside = (u >= low) & (u < high)
            if rate < 1.0:
                inside &= (y == 1) | (uniform_window(ids, WINDOW_RANDOM_SAMPLE) < rate)
            return inside

        return keep

    def evaluate(booster: lgb.Booster) -> dict[str, Any]:
        rounds = booster_rounds(booster)
        parts = {"validation": (0.6, 0.8), "test": (0.8, 1.0)}
        scored: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for split_name, (low, high) in parts.items():
            ss, ys = [], []
            for split in documented:
                for ids, X, y in feature_batches(paths, split, names, labels):
                    u = uniform_window(ids, WINDOW_RANDOM_SPLIT)
                    mask = (u >= low) & (u < high)
                    ss.append(booster.predict(X[mask], num_iteration=rounds))
                    ys.append(y[mask])
            scored[split_name] = (np.concatenate(ss), np.concatenate(ys))
        sv, yv = scored["validation"]
        points = operating_points(yv, sv, None)
        return {
            "thresholds": {p.name: p.threshold for p in points if p.name in SUMMARY_POINTS},
            "results": {k: summarise(y, s, points) for k, (s, y) in scored.items()},
        }

    return protocol_run(
        champion,
        labels,
        name="random-split",
        params=champion.params,
        train_rows=lambda: sample_rows(
            paths, documented, names, labels, part(0.0, 0.6, cfg["negative_rate"])
        ),
        stop_rows=lambda: sample_rows(
            paths, documented, names, labels, part(0.6, 0.8, cfg["validation_negative_rate"])
        ),
        evaluate=evaluate,
        extra={"kind": "random_split", "fractions": [0.6, 0.2, 0.2]},
    )


# Adversarial validation -----------------------------------------------------------------------


def univariate_separation(a: np.ndarray, b: np.ndarray) -> float | None:
    """How well one feature alone tells rows of ``b`` from rows of ``a``: ``|AUC - 0.5| * 2``
    (0: not at all, 1: perfectly), NaN ranked lowest."""
    x = np.r_[a, b].astype(np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        return 0.0
    # Missing values tie with each other, below every value.
    x = np.where(finite, x, x[finite].min() - 1.0)
    y = np.r_[np.zeros(len(a), np.int8), np.ones(len(b), np.int8)]
    auc = weighted_roc_auc(Sorted.of(y, x))
    return None if auc is None else abs(auc - 0.5) * 2


def adversarial_pair(
    paths: DatasetPaths,
    names: Sequence[str],
    categorical: Sequence[str],
    labels: Labels,
    first: str,
    second: str,
    rows_per_side: int,
) -> dict[str, Any]:
    """A classifier of ``second`` against ``first`` rows (no laundering label is used)."""
    sides = []
    for split in (first, second):
        total = pds.dataset(paths.features_table / f"split={split}", format="parquet").count_rows()
        rate = min(1.0, rows_per_side / max(total, 1))
        rows = sample_rows(
            paths,
            [split],
            names,
            labels,
            lambda ids, y, r=rate: uniform_window(ids, WINDOW_ADVERSARIAL) < r,
            extra=WINDOW_HALF,
        )
        sides.append((rows.X, rows.u < 0.5))
    X = np.vstack([sides[0][0], sides[1][0]])
    y = np.r_[np.zeros(len(sides[0][0]), np.int8), np.ones(len(sides[1][0]), np.int8)]
    fit_half = np.r_[sides[0][1], sides[1][1]]
    train = lgb.Dataset(
        X[fit_half],
        label=y[fit_half],
        feature_name=list(names),
        categorical_feature=list(categorical),
        params={"max_bin": 255, "feature_pre_filter": False},
    )
    booster = lgb.train(ADVERSARIAL_PARAMS, train, num_boost_round=ADVERSARIAL_ROUNDS)
    held = ~fit_half
    auc = metrics.roc_auc(y[held], booster.predict(X[held]))
    gain = booster.feature_importance("gain")
    order = np.argsort(-gain)
    univariate = {
        n: univariate_separation(sides[0][0][:, j], sides[1][0][:, j]) for j, n in enumerate(names)
    }
    top_uni = sorted(((n, v) for n, v in univariate.items() if v is not None), key=lambda x: -x[1])[
        :15
    ]
    return {
        "first": first,
        "second": second,
        "rows": [len(sides[0][0]), len(sides[1][0])],
        "held_out_roc_auc": auc,
        "top_gain": [
            {"feature": names[i], "gain_share": float(gain[i] / (gain.sum() or 1.0))}
            for i in order[:15]
        ],
        "top_univariate": [{"feature": n, "separation": v} for n, v in top_uni],
    }


def run_adversarial(champion: Champion, labels: Labels) -> dict[str, Any]:
    """Split classifiers on every feature of the table (the six excluded from the model act
    as known clocks), then the champion's test PR-AUC with clock-like features permuted."""
    paths = champion.paths
    path = runs_dir(paths) / "adversarial.json"
    if (done := _done(path)) is not None:
        return done
    started = time.perf_counter()
    spec = read_feature_spec(paths)
    every = list(spec["features"])
    in_model = set(champion.names)
    # Every feature of the table; then only the model's, without the calendar features: what
    # still tells the splits apart once the known clocks are gone.
    sets = {
        "all": every,
        "model_without_calendar": [f for f in champion.names if f not in CALENDAR_FEATURES],
    }
    pairs = []
    for name, columns in sets.items():
        cats = [c for c in spec["categorical"] if c in columns]
        for a, b in ((TRAIN, VALIDATION), (TRAIN, TEST), (VALIDATION, TEST)):
            pair = adversarial_pair(paths, columns, cats, labels, a, b, ADVERSARIAL_ROWS)
            pairs.append({"features": name, **pair})
    log.info("%s: adversarial classifiers done", paths.dataset)
    reduced = next(
        p
        for p in pairs
        if p["features"] == "model_without_calendar" and p["second"] == TEST and p["first"] == TRAIN
    )
    ranked = [f["feature"] for f in reduced["top_gain"]]
    permuted = list(dict.fromkeys([*PERMUTED_ALWAYS, *ranked[:PERMUTED_TOP]]))
    permutation = permutation_test(champion, labels, permuted)
    document = {
        "dataset": paths.dataset,
        "run": "adversarial",
        "champion_run": champion.run,
        "kind": "adversarial",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": len(every),
        "excluded_from_model": [f for f in every if f not in in_model],
        "params": ADVERSARIAL_PARAMS,
        "rounds": ADVERSARIAL_ROUNDS,
        "pairs": pairs,
        "permutation": permutation,
        "total_s": round(time.perf_counter() - started, 1),
        "peak_python_rss_gib": _peak_rss_gib(),
    }
    return _write(path, document)


def permutation_test(
    champion: Champion, labels: Labels, features: Sequence[str], licit_rate: float = 0.25
) -> dict[str, Any]:
    """Test PR-AUC of the champion with each feature permuted across test rows.

    Test is subsampled (every laundering row, ``licit_rate`` of the others, weighted back), so
    the reference PR-AUC is that of the same subsample without permutation.
    """
    paths, names = champion.paths, champion.names
    rows = sample_rows(
        paths,
        [TEST],
        names,
        labels,
        lambda ids, y: (y == 1) | (uniform_window(ids, WINDOW_PERMUTATION_SAMPLE) < licit_rate),
    )
    weight = np.where(rows.y == 1, 1.0, 1.0 / licit_rate)
    booster = champion.booster()
    ranked = Sorted.of(rows.y, booster.predict(rows.X, num_iteration=champion.rounds))
    reference = weighted_average_precision(ranked, weight)
    rng = np.random.default_rng(11)
    out = {}
    for name in features:
        j = names.index(name)
        X = rows.X.copy()
        X[:, j] = X[rng.permutation(len(X)), j]
        s = booster.predict(X, num_iteration=champion.rounds)
        out[name] = weighted_average_precision(Sorted.of(rows.y, s), weight)
        del X
    return {
        "rows": len(rows),
        "licit_rate": licit_rate,
        "reference_pr_auc": reference,
        "permuted_pr_auc": out,
    }


# The job --------------------------------------------------------------------------------------


def validate_runs(
    paths: DatasetPaths,
    kinds: Sequence[str],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    control_seeds: Sequence[int] = DEFAULT_CONTROL_SEEDS,
    hp_draws: int = DEFAULT_HP_DRAWS,
) -> dict[str, Any]:
    """Run the requested kinds in order; return what each wrote."""
    unknown = set(kinds) - set(RUN_KINDS)
    if unknown:
        raise ValueError(f"unknown run kinds: {sorted(unknown)}")
    champion = Champion.of(paths)
    labels = Labels.read(paths)
    out: dict[str, Any] = {}
    for kind in kinds:
        t0 = time.perf_counter()
        if kind == "seeds":
            out[kind] = run_seeds(champion, labels, seeds)
        elif kind == "controls":
            out[kind] = run_controls(champion, labels, control_seeds)
        elif kind == "hyperparameters":
            out[kind] = run_hyperparameters(champion, labels, hp_draws)
        elif kind == "random_split":
            out[kind] = run_random_split(champion, labels)
        elif kind == "adversarial":
            out[kind] = run_adversarial(champion, labels)
        log.info("%s: %s in %.0f s", paths.dataset, kind, time.perf_counter() - t0)
    return out


def read_runs(paths: DatasetPaths) -> dict[str, dict[str, Any]]:
    """Every result under ``gold/validation/runs``, by name."""
    directory = runs_dir(paths)
    if not directory.exists():
        return {}
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))
    }
