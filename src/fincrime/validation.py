"""Independent validation of the detectors, from the artefacts they left behind.

``fincrime validate --dataset <name>`` reads the LightGBM champion's scores and operating
points (``gold/model/<run>``), the rules' candidates, the GNN challenger's and the stacked
model's scores, the case queue and the streaming run, and writes one document per part under
``gold/validation/``:

* ``performance.json``: out-of-time performance of the champion, the challenger and the stacked
  model on validation, on every test day and on the tail after the documented period, at the
  operating points fixed on validation, with block-bootstrap intervals and the degradation
  from validation;
* ``stability.json``: the population stability index of the champion's score and of every
  feature between train, validation, test and the tail (``fincrime.validation_stats``);
* ``below_the_line.json``: what lies just under each operating threshold of the model and of
  each scenario of the scenarios file: the laundering rate in bands under it and what lowering
  it would buy;
* ``coverage.json``: recall per typology and of untyped laundering on test for the rules, the
  model, the case queue and the streaming scorer, with Wilson intervals;
* ``dollars.json``: the share of laundered dollars each detector reaches, with cluster-bootstrap
  intervals, and a dollar-weighted ranking for comparison;
* ``leakage.json`` and ``open_items.json`` (``fincrime.validation_checks``).

Nothing here changes the champion or any threshold: every threshold is the one fixed on
validation when its detector was built, and test and the tail are only measured. No row,
account or individual score is written out, only aggregates.
"""

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime import metrics
from fincrime.datasets import DatasetPaths
from fincrime.features import read_feature_spec
from fincrime.model import BUDGETS, Labels, OperatingPoint, model_spec, operating_points
from fincrime.queue_settings import Settings
from fincrime.scenarios import TYPOLOGIES, UNTYPED, RuleSet
from fincrime.splits import TAIL, TEST, TRAIN, VALIDATION, read_cutoffs
from fincrime.validation_runs import Champion, feature_batches, uniform_window
from fincrime.validation_stats import (
    bin_counts,
    bootstrap_split,
    cluster_ratio,
    interval,
    proportion,
    psi,
    psi_band,
    quantile_edges,
    wilson,
)

log = logging.getLogger(__name__)

EVAL_SPLITS = (VALIDATION, TEST, TAIL)
POINTS = ("best_f1", "budget_10", "budget_100", "rules_volume")
BLOCK_MIN = 60  # bootstrap block: an hour of the clock
BTL_POINTS = ("best_f1", "budget_10", "budget_100")
BTL_BANDS = 4  # bands under each model threshold, each as wide as the alert volume above it
BTL_RULE_STEPS = 2  # grid steps under each configured rule threshold
BTL_SAMPLE = 100  # rows a below-the-line review would sample from each band
STABILITY_SAMPLE = 0.05  # share of train rows whose quantiles give the bins
STABILITY_BINS = 10
PSI_PAIRS = ((TRAIN, VALIDATION), (TRAIN, TEST), (TRAIN, TAIL), (VALIDATION, TEST))
QUEUE_CAPACITY_KEY = "within_capacity"
PARTS = (
    "performance",
    "stability",
    "below_the_line",
    "coverage",
    "dollars",
    "leakage",
    "open_items",
)


class ValidationError(RuntimeError):
    """An artefact the validation reads is missing."""


def validation_dir(paths: DatasetPaths) -> Path:
    return paths.gold_dir / "validation"


def write_part(paths: DatasetPaths, part: str, document: dict[str, Any]) -> Path:
    path = validation_dir(paths) / f"{part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "dataset": paths.dataset,
        "part": part,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **document,
    }
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(document, indent=2, default=_default) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def read_part(paths: DatasetPaths, part: str) -> dict[str, Any] | None:
    path = validation_dir(paths) / f"{part}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not serialisable: {type(value)}")


# Frames ---------------------------------------------------------------------------------------


@dataclass
class Attempts:
    """Laundering attempts of the patterns file: an id per transaction and a typology each."""

    ids: pa.Array  # transaction ids listed in an attempt
    attempt: np.ndarray  # attempt code of each listed transaction
    typology: list[str]  # typology of each attempt code

    @classmethod
    def read(cls, paths: DatasetPaths) -> "Attempts":
        table = pq.read_table(
            paths.silver("pattern_transactions"),
            columns=["transaction_id", "attempt_id", "typology"],
        )
        frame = table.to_pandas()
        codes, uniques = pd.factorize(frame["attempt_id"])
        typology = frame.groupby(codes)["typology"].first().reindex(range(len(uniques))).tolist()
        return cls(pa.array(frame["transaction_id"]), codes.astype(np.int64), typology)


@dataclass
class Frame:
    """One split's transactions: labels, time, dollars, attempts and detector scores."""

    split: str
    ids: pa.Array
    y: np.ndarray
    minute: np.ndarray
    amount_usd: np.ndarray
    attempt: np.ndarray  # attempt code, -1 when the transaction is in no attempt
    scores: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def typed(self) -> np.ndarray:
        return self.attempt >= 0

    @property
    def day(self) -> np.ndarray:
        return (self.minute // 1_440).astype(np.int64)

    @property
    def block(self) -> np.ndarray:
        return (self.minute // BLOCK_MIN).astype(np.int64)

    def flag_ids(self, flagged_ids: pa.Array) -> np.ndarray:
        """Which rows of the split are in ``flagged_ids``."""
        return pc.is_in(self.ids, value_set=flagged_ids).to_numpy(zero_copy_only=False)


def _align(ids: pa.Array, other_ids: pa.Array, values: np.ndarray) -> np.ndarray:
    """``values`` (in the order of ``other_ids``) in the order of ``ids``; NaN where absent."""
    if len(ids) == len(other_ids) and pc.all(pc.equal(ids, other_ids)).as_py():
        return values.astype(np.float64)
    index = pc.index_in(ids, value_set=other_ids).to_numpy(zero_copy_only=False)
    out = np.full(len(ids), np.nan)
    known = ~pd.isna(index)
    out[known] = values[index[known].astype(np.int64)]
    return out


def _combine(column: pa.ChunkedArray | pa.Array) -> pa.Array:
    return column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column


def read_frame(
    paths: DatasetPaths,
    split: str,
    labels: Labels,
    attempts: Attempts,
    score_files: dict[str, tuple[Path, str]],
) -> Frame:
    """A split of ``gold/features`` with the scores of ``score_files`` (name -> (parquet file,
    column)); a detector with no file for the split is left out."""
    location = paths.features_table / f"split={split}"
    if not location.exists():
        raise ValidationError(f"{location} not found")
    table = pds.dataset(location, format="parquet").to_table(
        columns=["transaction_id", "timestamp", "amount_usd"]
    )
    ids = _combine(table["transaction_id"])
    minute = (table["timestamp"].cast(pa.timestamp("s")).cast(pa.int64()).to_numpy() // 60).astype(
        np.int64
    )
    y = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False).astype(np.int8)
    index = pc.index_in(ids, value_set=attempts.ids).to_numpy(zero_copy_only=False)
    attempt = np.full(len(ids), -1, dtype=np.int64)
    known = ~pd.isna(index)
    attempt[known] = attempts.attempt[index[known].astype(np.int64)]
    frame = Frame(split, ids, y, minute, table["amount_usd"].to_numpy().astype(np.float64), attempt)
    for name, (path, column) in score_files.items():
        if path.exists():
            scored = pq.read_table(path, columns=["transaction_id", column])
            frame.scores[name] = _align(
                ids,
                _combine(scored["transaction_id"]),
                scored[column].to_numpy().astype(np.float64),
            )
    return frame


@dataclass
class Detector:
    """A scored detector: its score column and its operating points (fixed on validation)."""

    name: str
    run: str
    points: list[OperatingPoint]
    files: dict[str, Path]
    column: str

    def threshold(self, point: str) -> float | None:
        return next((p.threshold for p in self.points if p.name == point), None)


def detectors(paths: DatasetPaths) -> list[Detector]:
    """The champion, and the GNN challenger and stacked model when they exist."""
    champion = Champion.of(paths)
    run_dir = paths.model_run_dir(champion.run)
    out = [
        Detector(
            "champion",
            champion.run,
            champion.points(),
            {s: run_dir / "scores" / f"{s}.parquet" for s in EVAL_SPLITS},
            "score_main",
        )
    ]
    latest = paths.gold_dir / "gnn" / "latest.json"
    if latest.exists():
        run = json.loads(latest.read_text(encoding="utf-8"))["run"]
        gnn_dir = paths.gold_dir / "gnn" / run
        document = json.loads((gnn_dir / "metrics.json").read_text(encoding="utf-8"))
        points = [OperatingPoint(**p) for p in document["operating_points"]["gnn"]]
        out.append(
            Detector(
                "gnn",
                run,
                points,
                {s: gnn_dir / "scores" / f"{s}.parquet" for s in EVAL_SPLITS},
                "score_gnn",
            )
        )
        stack = gnn_dir / "stack.json"
        if stack.exists():
            document = json.loads(stack.read_text(encoding="utf-8"))
            points = [OperatingPoint(**p) for p in document["operating_points"]["stack"]]
            out.append(
                Detector(
                    "stack",
                    run,
                    points,
                    {s: gnn_dir / "stack" / "scores" / f"{s}.parquet" for s in EVAL_SPLITS},
                    "score_stack",
                )
            )
    return out


def read_frames(
    paths: DatasetPaths, found: Sequence[Detector], splits: Sequence[str] = EVAL_SPLITS
) -> dict[str, Frame]:
    labels = Labels.read(paths)
    attempts = Attempts.read(paths)
    out = {}
    for split in splits:
        if not (paths.features_table / f"split={split}").exists():
            continue
        files = {d.name: (d.files[split], d.column) for d in found if split in d.files}
        out[split] = read_frame(paths, split, labels, attempts, files)
    return out


# Performance ----------------------------------------------------------------------------------


def point_metrics(frame: Frame, s: np.ndarray, threshold: float) -> dict[str, Any]:
    """Confusion counts at a threshold, Wilson intervals of precision and recall, and attempt
    recall (an attempt present in the split is detected when one of its rows is flagged)."""
    flagged = s >= threshold
    y = frame.y.astype(bool)
    tp = int((flagged & y).sum())
    out = metrics.at_threshold(frame.y, s, threshold).to_dict()
    out["precision_interval"] = wilson(tp, int(flagged.sum()))
    out["recall_interval"] = wilson(tp, int(y.sum()))
    present = np.unique(frame.attempt[frame.attempt >= 0])
    detected = np.unique(frame.attempt[(frame.attempt >= 0) & flagged])
    out["attempts"] = proportion(len(detected), len(present))
    return out


def split_performance(
    frame: Frame, s: np.ndarray, detector: Detector, reps: int, seed: int
) -> dict[str, Any]:
    """Ranking metrics, every summary point and block-bootstrap intervals of one split."""
    thresholds = {p: detector.threshold(p) for p in POINTS if detector.threshold(p) is not None}
    keep = np.isfinite(s)
    y, s, blocks = frame.y[keep], s[keep], frame.block[keep]
    out: dict[str, Any] = {
        "rows": len(y),
        "laundering": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else None,
        "pr_auc": metrics.average_precision(y, s),
        "roc_auc": metrics.roc_auc(y, s),
        "blocks": len(np.unique(blocks)),
        "points": {},
    }
    sub = Frame(
        frame.split, frame.ids, y, frame.minute[keep], frame.amount_usd[keep], frame.attempt[keep]
    )
    for name, t in thresholds.items():
        out["points"][name] = point_metrics(sub, s, t)
    if y.sum() and reps:
        replicates = bootstrap_split(y, s, blocks, thresholds, reps=reps, seed=seed)
        out["replicates"] = {k: v for k, v in replicates.items()}
        out["intervals"] = {k: interval(v) for k, v in replicates.items()}
    return out


def day_performance(frame: Frame, s: np.ndarray, detector: Detector) -> list[dict[str, Any]]:
    """Each calendar day of a split: PR-AUC and the summary points with Wilson intervals."""
    out = []
    keep = np.isfinite(s)
    for day in np.unique(frame.day[keep]):
        mask = keep & (frame.day == day)
        y, sd = frame.y[mask], s[mask]
        sub = Frame(
            frame.split,
            frame.ids,
            y,
            frame.minute[mask],
            frame.amount_usd[mask],
            frame.attempt[mask],
        )
        entry = {
            "day": str(np.datetime64(int(day), "D")),
            "rows": int(mask.sum()),
            "laundering": int(y.sum()),
            "pr_auc": metrics.average_precision(y, sd) if y.sum() else None,
            "points": {
                p: point_metrics(sub, sd, detector.threshold(p))
                for p in POINTS
                if detector.threshold(p) is not None
            },
        }
        out.append(entry)
    return out


def degradation(base: dict[str, Any], other: dict[str, Any], key: str) -> dict[str, Any] | None:
    """``other - base`` of a metric with the interval of the difference of independent
    bootstrap replicates."""
    a = base.get("replicates", {}).get(key)
    b = other.get("replicates", {}).get(key)
    point_a, point_b = _value(base, key), _value(other, key)
    if point_a is None or point_b is None:
        return None
    diff = None
    if a and b:
        diff = interval(
            [y - x for x, y in zip(a, b, strict=False) if x is not None and y is not None]
        )
    return {"base": point_a, "other": point_b, "difference": point_b - point_a, "interval": diff}


def _value(entry: dict[str, Any], key: str) -> float | None:
    if ":" not in key:
        return entry.get(key)
    point, metric = key.split(":")
    return (entry.get("points", {}).get(point) or {}).get(metric)


DEGRADATION_KEYS = (
    "pr_auc",
    "best_f1:f1",
    "budget_10:recall",
    "budget_10:precision",
    "budget_100:recall",
    "budget_10:flagged_per_10k",
)


def performance(paths: DatasetPaths, reps: int) -> dict[str, Any]:
    found = detectors(paths)
    frames = read_frames(paths, found)
    out: dict[str, Any] = {"detectors": {}, "block_minutes": BLOCK_MIN, "reps": reps}
    for d in found:
        entry: dict[str, Any] = {
            "run": d.run,
            "thresholds": {p.name: p.threshold for p in d.points},
        }
        splits = {}
        for i, (split, frame) in enumerate(frames.items()):
            if d.name not in frame.scores:
                continue
            s = frame.scores[d.name]
            splits[split] = split_performance(frame, s, d, reps, seed=17 + i)
            splits[split]["days"] = day_performance(frame, s, d)
        entry["splits"] = splits
        if VALIDATION in splits:
            # Keyed by the later split; "tail_vs_test" compares the tail with test.
            pairs = [
                (TEST, VALIDATION, TEST),
                (TAIL, VALIDATION, TAIL),
                ("tail_vs_test", TEST, TAIL),
            ]
            entry["degradation"] = {
                key: {k: degradation(splits[base], splits[other], k) for k in DEGRADATION_KEYS}
                for key, base, other in pairs
                if base in splits and other in splits
            }
        for split_entry in splits.values():
            split_entry.pop("replicates", None)
        out["detectors"][d.name] = entry
        log.info("%s: performance of %s done", paths.dataset, d.name)
    champion = out["detectors"]["champion"]
    document = Champion.of(paths).document
    out["reproduced"] = {
        split: {
            "reported_pr_auc": document["results"]["main"].get(split, {}).get("pr_auc"),
            "recomputed_pr_auc": champion["splits"].get(split, {}).get("pr_auc"),
        }
        for split in EVAL_SPLITS
    }
    return out


# Stability ------------------------------------------------------------------------------------


def stability(paths: DatasetPaths) -> dict[str, Any]:
    """Score and feature distributions per split against train (and validation).

    Bins are the deciles of a 5% sample of train (``STABILITY_SAMPLE``, drawn from the id
    digest), plus a bin for missing values; categorical features use their codes. The score is
    also binned at the validation thresholds of the alert budgets (``decision`` bins), where
    the alerts are decided. Train is scored with the champion here (its scores are not kept).
    """
    champion = Champion.of(paths)
    spec = read_feature_spec(paths)
    names = champion.names
    cats = set(champion.categorical)
    labels = Labels.read(paths)
    booster = champion.booster()
    rounds = champion.rounds

    sample_x, sample_s = [], []
    for ids, X, _ in feature_batches(paths, TRAIN, names, labels):
        keep = uniform_window(ids, 0) < STABILITY_SAMPLE
        sample_x.append(X[keep])
        sample_s.append(booster.predict(X[keep], num_iteration=rounds))
    sx = np.concatenate(sample_x)
    edges = {}
    for j, name in enumerate(names):
        if name in cats:
            edges[name] = np.arange(len(spec["codes"][name]), dtype=np.float64)
        else:
            edges[name] = quantile_edges(sx[:, j], STABILITY_BINS)
    score_edges = quantile_edges(np.concatenate(sample_s), STABILITY_BINS)
    decision_edges = np.unique(
        [champion.threshold(f"budget_{b:g}") for b in sorted(BUDGETS, reverse=True)]
    )
    del sample_x, sample_s, sx

    counts: dict[str, dict[str, np.ndarray]] = {}
    score_counts: dict[str, np.ndarray] = {}
    decision_counts: dict[str, np.ndarray] = {}
    day_counts: dict[str, dict[str, np.ndarray]] = {}
    rows: dict[str, int] = {}
    reproduced: dict[str, float] = {}
    cutoffs = read_cutoffs(paths)
    for split in (TRAIN, *EVAL_SPLITS):
        location = paths.features_table / f"split={split}"
        if not location.exists():
            continue
        counts[split] = {
            n: np.zeros(len(bin_counts(np.array([]), edges[n], n in cats))) for n in names
        }
        score_counts[split] = np.zeros(len(score_edges) + 2)
        decision_counts[split] = np.zeros(len(decision_edges) + 2)
        stored = None
        if split != TRAIN:
            file = paths.model_run_dir(champion.run) / "scores" / f"{split}.parquet"
            stored = pq.read_table(file, columns=["score_main"])["score_main"].to_numpy()
        offset, worst = 0, 0.0
        dataset = pds.dataset(location, format="parquet")
        for batch in dataset.to_batches(columns=["timestamp", *names], batch_size=262_144):
            X = np.column_stack(
                [batch.column(j + 1).to_numpy(zero_copy_only=False) for j in range(len(names))]
            ).astype(np.float32)
            s = booster.predict(X, num_iteration=rounds)
            if stored is not None:
                worst = max(worst, float(np.max(np.abs(stored[offset : offset + len(s)] - s))))
            offset += len(s)
            for j, name in enumerate(names):
                counts[split][name] += bin_counts(X[:, j], edges[name], name in cats)
            score_counts[split] += bin_counts(s, score_edges)
            decision_counts[split] += bin_counts(s, decision_edges)
            if split in (VALIDATION, TEST):
                minute = batch.column(0).cast(pa.timestamp("s")).cast(pa.int64()).to_numpy() // 60
                day = minute // 1_440
                for d in np.unique(day):
                    key = str(np.datetime64(int(d), "D"))
                    day_counts.setdefault(split, {}).setdefault(key, np.zeros(len(score_edges) + 2))
                    day_counts[split][key] += bin_counts(s[day == d], score_edges)
        rows[split] = offset
        if stored is not None:
            reproduced[split] = worst
        log.info("%s: stability counts of %s done", paths.dataset, split)

    def pair_psi(table: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            f"{a}->{b}": {"psi": psi(table[a], table[b]), "band": psi_band(psi(table[a], table[b]))}
            for a, b in PSI_PAIRS
            if a in table and b in table
        }

    features = {}
    for name in names:
        per = {split: counts[split][name] for split in counts}
        features[name] = pair_psi(per)
    gain = {i["feature"]: i["gain_share"] for i in champion.document["importance"]}
    return {
        "run": champion.run,
        "bins": STABILITY_BINS,
        "sample_share": STABILITY_SAMPLE,
        "rows": rows,
        "cutoffs": cutoffs.to_dict(),
        "score": {
            "edges": score_edges,
            "counts": {k: v for k, v in score_counts.items()},
            "psi": pair_psi(score_counts),
        },
        "decision": {
            "edges": decision_edges,
            "counts": {k: v for k, v in decision_counts.items()},
            "psi": pair_psi(decision_counts),
        },
        "score_by_day": {
            split: {
                day: {"rows": int(c.sum()), "psi_vs_train": psi(score_counts[TRAIN], c)}
                for day, c in days.items()
            }
            for split, days in day_counts.items()
        },
        "features": features,
        "gain_share": gain,
        "rescored_max_abs_difference": reproduced,
    }


# Below the line -------------------------------------------------------------------------------


def model_bands(frames: dict[str, Frame], detector: Detector) -> dict[str, Any]:
    """For each summary threshold, bands of scores under it, each holding as many validation
    rows as the threshold flags; their laundering rate on validation and test, and what moving
    the threshold to each band's lower edge would add."""
    validation = frames[VALIDATION]
    sv = validation.scores[detector.name]
    ordered = np.sort(sv[np.isfinite(sv)])[::-1]
    out = {}
    rng = np.random.default_rng(5)
    for point in BTL_POINTS:
        t = detector.threshold(point)
        if t is None:
            continue
        k = int((sv >= t).sum())
        edges = [t]
        for j in range(1, BTL_BANDS + 1):
            rank = min(len(ordered) - 1, (j + 1) * k - 1)
            edges.append(float(ordered[rank]))
        entry: dict[str, Any] = {"threshold": t, "validation_alerts": k, "edges": edges}
        for split in (VALIDATION, TEST):
            if split not in frames or detector.name not in frames[split].scores:
                continue
            f = frames[split]
            s = f.scores[detector.name]
            y = f.y.astype(bool)
            above = s >= t
            detected = set(np.unique(f.attempt[above & (f.attempt >= 0)]).tolist())
            bands, cum_alerts, cum_tp = [], int(above.sum()), int((above & y).sum())
            for j in range(1, len(edges)):
                band = (s >= edges[j]) & (s < edges[j - 1])
                hits = int((band & y).sum())
                new_attempts = set(np.unique(f.attempt[band & (f.attempt >= 0)]).tolist())
                new_attempts -= detected
                detected |= new_attempts
                cum_alerts += int(band.sum())
                cum_tp += hits
                index = np.flatnonzero(band)
                sample = rng.choice(index, size=min(BTL_SAMPLE, len(index)), replace=False)
                sample_hits = int(y[sample].sum()) if len(sample) else 0
                bands.append(
                    {
                        "band": j,
                        "upper": edges[j - 1],
                        "lower": edges[j],
                        "rows": int(band.sum()),
                        "laundering": proportion(hits, int(band.sum())),
                        "new_attempts": len(new_attempts),
                        "laundering_usd": float(f.amount_usd[band & y].sum()),
                        "cumulative_alerts": cum_alerts,
                        "cumulative_recall": cum_tp / int(y.sum()) if y.sum() else None,
                        "cumulative_precision": cum_tp / cum_alerts if cum_alerts else None,
                        "review_sample": proportion(sample_hits, len(sample)),
                    }
                )
            entry[split] = {
                "alerts": int(above.sum()),
                "precision": float(y[above].mean()) if above.any() else None,
                "recall": float(y[above].sum() / y.sum()) if y.sum() else None,
                "bands": bands,
            }
        out[point] = entry
    return out


def _candidates(directory: Path, split: str) -> pa.Table | None:
    """The rule candidates of a split (scenario, score, linked transactions), or None."""
    location = directory / f"split={split}"
    if not location.exists():
        return None
    table = pds.dataset(location, format="parquet", partitioning="hive").to_table(
        columns=["scenario_id", "score", "transaction_ids"]
    )
    return table if table.num_rows else None


def rule_levels(rules: RuleSet, scenario_id: str, score: np.ndarray) -> np.ndarray:
    """The level of each candidate score on its scenario's grid (``rules_eval.Grid``)."""
    scenario = next(s for s in rules.enabled if s.id == scenario_id)
    values = list(scenario.strictness_order)
    level = np.zeros(len(score), dtype=np.int64)
    for v in values:
        level += (score >= v) if scenario.direction == "min" else (score <= v)
    return level


@dataclass
class Links:
    """What a split's candidates link: whether each links laundering of the split, and the
    (candidate, transaction) pairs of the laundering transactions they link."""

    hit: np.ndarray
    parent: np.ndarray
    ids: list[str]


def laundering_links(table: pa.Table, frame: Frame) -> Links:
    lists = table["transaction_ids"].combine_chunks()
    flat = pc.list_flatten(lists)
    parent = pc.list_parent_indices(lists).to_numpy(zero_copy_only=False)
    laundering = pc.filter(frame.ids, pa.array(frame.y.astype(bool)))
    bad = pc.is_in(flat, value_set=laundering).to_numpy(zero_copy_only=False)
    hit = np.zeros(table.num_rows, dtype=bool)
    hit[parent[bad]] = True
    return Links(hit, parent[bad], flat.filter(pa.array(bad)).to_pylist())


def rule_flags(
    paths: DatasetPaths, frame: Frame, rules: RuleSet, thresholds: dict[str, float | None]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Transactions of the split flagged by the scenarios at ``thresholds`` (scenario id ->
    value; None switches it off): all together, and per scenario."""
    table = _candidates(paths.rule_candidates_dir, frame.split)
    if table is None:
        return np.zeros(len(frame), dtype=bool), {}
    flagged = np.zeros(len(frame), dtype=bool)
    per: dict[str, np.ndarray] = {}
    scenario = table["scenario_id"].to_numpy(zero_copy_only=False)
    scores = table["score"].to_numpy(zero_copy_only=False).astype(np.float64)
    for s in rules.enabled:
        value = thresholds.get(s.id)
        if value is None:
            continue
        mask = scenario == s.id
        if not mask.any():
            continue
        level = rule_levels(rules, s.id, scores[mask])
        target = list(s.strictness_order).index(float(value)) + 1
        picked = table.filter(pa.array(mask)).filter(pa.array(level >= target))
        ids = pc.unique(pc.list_flatten(picked["transaction_ids"].combine_chunks()))
        per[s.id] = frame.flag_ids(ids)
        flagged |= per[s.id]
    return flagged, per


def rule_bands(paths: DatasetPaths, frames: dict[str, Frame], rules: RuleSet) -> dict[str, Any]:
    """For each scenario, the candidates one and two grid steps more permissive than its
    configured threshold: how many, how many link laundering, and what they would add."""
    out: dict[str, Any] = {}
    for split in (VALIDATION, TEST):
        if split not in frames:
            continue
        frame = frames[split]
        table = _candidates(paths.rule_candidates_dir, split)
        if table is None:
            continue
        scenario = table["scenario_id"].to_numpy(zero_copy_only=False)
        scores = table["score"].to_numpy(zero_copy_only=False).astype(np.float64)
        links = laundering_links(table, frame)
        typed = frame.attempt >= 0
        attempt_of = dict(
            zip(
                pc.filter(frame.ids, pa.array(typed)).to_pylist(),
                frame.attempt[typed].tolist(),
                strict=True,
            )
        )
        for s in rules.enabled:
            mask = scenario == s.id
            if not mask.any():
                continue
            values = list(s.strictness_order)
            configured = values.index(float(s.threshold)) + 1
            level = np.zeros(len(scenario), dtype=np.int64)
            level[mask] = rule_levels(rules, s.id, scores[mask])

            def linked(candidates: np.ndarray, links: Links = links) -> set[str]:
                keep = candidates[links.parent]
                return {x for x, k in zip(links.ids, keep, strict=True) if k}

            above = mask & (level >= configured)
            covered = linked(above)
            attempts = {attempt_of[x] for x in covered if x in attempt_of}
            entry = out.setdefault(
                s.id,
                {
                    "parameter": s.tuning.parameter,
                    "direction": s.direction,
                    "configured": s.threshold,
                    "grid": values,
                },
            )
            bands = []
            for step in range(1, BTL_RULE_STEPS + 1):
                lv = configured - step
                if lv < 1:
                    break
                band = mask & (level == lv)
                new = linked(band) - covered
                new_attempts = {attempt_of[x] for x in new if x in attempt_of} - attempts
                covered |= new
                attempts |= new_attempts
                bands.append(
                    {
                        "step": step,
                        "value": values[lv - 1],
                        "candidates": int(band.sum()),
                        "per_10k": 10_000 * int(band.sum()) / len(frame),
                        "alert_precision": proportion(
                            int((band & links.hit).sum()), int(band.sum())
                        ),
                        "new_laundering": len(new),
                        "new_attempts": len(new_attempts),
                    }
                )
            entry[split] = {
                "above": {
                    "candidates": int(above.sum()),
                    "per_10k": 10_000 * int(above.sum()) / len(frame),
                    "alert_precision": proportion(int((above & links.hit).sum()), int(above.sum())),
                    "laundering": len(linked(above)),
                    "attempts": len({attempt_of[x] for x in linked(above) if x in attempt_of}),
                },
                "bands": bands,
            }
    return out


def below_the_line(paths: DatasetPaths, rules: RuleSet) -> dict[str, Any]:
    found = detectors(paths)
    frames = read_frames(paths, found[:1], (VALIDATION, TEST))
    return {
        "model": model_bands(frames, found[0]),
        "rules": rule_bands(paths, frames, rules),
        "bands": BTL_BANDS,
        "review_sample": BTL_SAMPLE,
    }


# Coverage and dollars -------------------------------------------------------------------------


def queue_flags(paths: DatasetPaths, frame: Frame) -> np.ndarray | None:
    """Transactions of the split inside a case the queue reviews at its capacity."""
    latest = paths.latest_prioritisation_file
    if not latest.exists():
        return None
    run = json.loads(latest.read_text(encoding="utf-8"))["run"]
    queue = paths.prioritisation_run_dir(run) / "queue" / f"{frame.split}.parquet"
    if not queue.exists():
        return None
    q = pq.read_table(queue, columns=["case_id", QUEUE_CAPACITY_KEY])
    reviewed = q.filter(q[QUEUE_CAPACITY_KEY])["case_id"]
    links = pds.dataset(paths.cases_table("labels/links"), format="parquet").to_table()
    linked = links.filter(pc.is_in(links["case_id"], value_set=reviewed.combine_chunks()))
    return frame.flag_ids(pc.unique(linked["transaction_id"].combine_chunks()))


def stream_flags(paths: DatasetPaths, frame: Frame) -> tuple[np.ndarray, str] | None:
    """Transactions of the split alerted by the streaming throughput run (model or rules)."""
    report = paths.stream_dir / "report.json"
    if not report.exists():
        return None
    run = json.loads(report.read_text(encoding="utf-8")).get("throughput")
    alerts = paths.stream_run_dir(run) / "alerts" if run else None
    if alerts is None or not alerts.exists():
        return None
    ids = pds.dataset(alerts, format="parquet").to_table(columns=["transaction_id"])
    return frame.flag_ids(pc.unique(ids["transaction_id"].combine_chunks())), run


def detector_flags(
    paths: DatasetPaths, frame: Frame, found: Sequence[Detector], rules: RuleSet
) -> dict[str, np.ndarray]:
    """Every detector's flagged transactions on a split, by name."""
    out: dict[str, np.ndarray] = {}
    configured = {s.id: s.threshold for s in rules.enabled}
    out["rules_configured"], _ = rule_flags(paths, frame, rules, configured)
    if paths.rules_evaluation_file.exists():
        chosen = {
            c["scenario_id"]: c["chosen_value"]
            for c in json.loads(paths.rules_evaluation_file.read_text("utf-8"))["chosen"]
        }
        out["rules_chosen"], _ = rule_flags(paths, frame, rules, chosen)
    for d in found:
        if d.name not in frame.scores:
            continue
        s = np.nan_to_num(frame.scores[d.name], nan=-np.inf)
        out[f"{d.name}_best_f1"] = s >= d.threshold("best_f1")
        if d.name == "champion":
            out["champion_budget_100"] = s >= d.threshold("budget_100")
    queue = queue_flags(paths, frame)
    if queue is not None:
        out["queue"] = queue
    stream = stream_flags(paths, frame)
    if stream is not None:
        out["stream"] = stream[0]
    return out


def typology_recall(frame: Frame, flagged: np.ndarray, typology: list[str]) -> dict[str, Any]:
    """Attempt recall per typology and in total, untyped and total transaction recall."""
    present = np.unique(frame.attempt[frame.attempt >= 0])
    detected = set(np.unique(frame.attempt[(frame.attempt >= 0) & flagged]).tolist())
    out: dict[str, Any] = {}
    for t in TYPOLOGIES:
        codes = [a for a in present if typology[a] == t]
        out[t] = proportion(sum(a in detected for a in codes), len(codes))
    y = frame.y.astype(bool)
    untyped = y & (frame.attempt < 0)
    out[UNTYPED] = proportion(int((flagged & untyped).sum()), int(untyped.sum()))
    out["attempts"] = proportion(len(detected), len(present))
    out["transactions"] = proportion(int((flagged & y).sum()), int(y.sum()))
    out["flagged"] = int(flagged.sum())
    out["flagged_per_10k"] = 10_000 * int(flagged.sum()) / len(frame) if len(frame) else None
    return out


def coverage_and_dollars(
    paths: DatasetPaths, rules: RuleSet, split: str = TEST
) -> tuple[dict[str, Any], dict[str, Any]]:
    found = detectors(paths)
    frames = read_frames(paths, found, (split,))
    if split not in frames:
        raise ValidationError(f"no {split} split")
    frame = frames[split]
    attempts = Attempts.read(paths)
    flags = detector_flags(paths, frame, found, rules)
    coverage = {name: typology_recall(frame, f, attempts.typology) for name, f in flags.items()}

    y = frame.y.astype(bool)
    usd = frame.amount_usd[y]
    clusters = np.where(frame.attempt[y] >= 0, frame.attempt[y], -1 - np.arange(int(y.sum())))
    dollars: dict[str, Any] = {
        "laundering_usd": float(usd.sum()),
        "concentration": _concentration(usd),
        "detectors": {
            name: {**cluster_ratio(f[y], usd, clusters), "flagged": int(f.sum())}
            for name, f in flags.items()
        },
    }
    dollars["ranking"] = dollar_ranking(paths, found[0])
    return (
        {"split": split, "detectors": coverage, "typologies": list(TYPOLOGIES)},
        {"split": split, **dollars},
    )


def _concentration(usd: np.ndarray) -> dict[str, float | None]:
    total = usd.sum()
    if total <= 0:
        return {"top1": None, "top10": None, "top1pct": None}
    ordered = np.sort(usd)[::-1]
    top = max(1, int(np.ceil(0.01 * len(ordered))))
    return {
        "top1": float(ordered[:1].sum() / total),
        "top10": float(ordered[:10].sum() / total),
        "top1pct": float(ordered[:top].sum() / total),
        "transactions": len(ordered),
    }


def dollar_ranking(paths: DatasetPaths, champion: Detector) -> dict[str, Any]:
    """The champion's score against score times amount (expected dollars) as rankings: at each
    alert budget (thresholds fixed on validation), the share of laundering transactions and of
    laundered dollars flagged on test."""
    frames = read_frames(paths, [champion], (VALIDATION, TEST))
    out: dict[str, Any] = {}
    rankings = {
        "score": lambda f: f.scores["champion"],
        "score_times_usd": lambda f: f.scores["champion"] * f.amount_usd,
    }
    for name, rank in rankings.items():
        sv = rank(frames[VALIDATION])
        st = rank(frames[TEST])
        f = frames[TEST]
        y = f.y.astype(bool)
        rows = []
        for b in BUDGETS:
            t = metrics.threshold_for_budget(sv, round(b * len(sv) / 10_000))
            flagged = st >= t
            rows.append(
                {
                    "budget": b,
                    "flagged": int(flagged.sum()),
                    "recall_transactions": float((flagged & y).sum() / y.sum()),
                    "recall_usd": float(f.amount_usd[flagged & y].sum() / f.amount_usd[y].sum()),
                    "precision": float(y[flagged].mean()) if flagged.any() else None,
                }
            )
        out[name] = rows
    return out


# LI-Small transfer ----------------------------------------------------------------------------


def _code_map(source: dict[str, Any], target: dict[str, Any], name: str) -> np.ndarray | None:
    """Target codes of a categorical feature mapped to the source's (None if identical)."""
    a, b = source["codes"][name], target["codes"][name]
    if a == b:
        return None
    return np.array([a.index(v) if v in a else np.nan for v in b], dtype=np.float64)


def transfer(target: DatasetPaths, source: DatasetPaths) -> dict[str, Any]:
    """Score the target dataset with the source dataset's champion, unchanged."""
    started = time.perf_counter()
    champion = Champion.of(source)
    source_spec = read_feature_spec(source)
    target_spec = model_spec(read_feature_spec(target))
    names = champion.names
    missing = [n for n in names if n not in target_spec["features"]]
    if missing:
        raise ValidationError(f"{target.dataset} lacks features {missing}")
    maps = {
        n: m
        for n in champion.categorical
        if (m := _code_map(source_spec, read_feature_spec(target), n)) is not None
    }
    booster = champion.booster()
    labels = Labels.read(target)
    attempts = Attempts.read(target)
    scored: dict[str, Frame] = {}
    for split in (TRAIN, *EVAL_SPLITS):
        if not (target.features_table / f"split={split}").exists():
            continue
        ss = []
        for _, X, _ in feature_batches(target, split, names, labels):
            for n, m in maps.items():
                j = names.index(n)
                codes = X[:, j]
                ok = np.isfinite(codes)
                X[ok, j] = m[codes[ok].astype(np.int64)]
            ss.append(booster.predict(X, num_iteration=champion.rounds))
        frame = read_frame(target, split, labels, attempts, {})
        frame.scores["transfer"] = np.concatenate(ss)
        scored[split] = frame
    source_points = champion.points()
    yv, sv = scored[VALIDATION].y, scored[VALIDATION].scores["transfer"]
    refit_points = operating_points(yv, sv, None)
    out: dict[str, Any] = {
        "source": source.dataset,
        "target": target.dataset,
        "champion_run": champion.run,
        "remapped_codes": sorted(maps),
        "rows": {k: len(v) for k, v in scored.items()},
        "prevalence": {k: float(v.y.mean()) for k, v in scored.items()},
        "thresholds": {
            "source": {p.name: p.threshold for p in source_points},
            "target_validation": {p.name: p.threshold for p in refit_points},
        },
        "splits": {},
    }
    for split, frame in scored.items():
        s = frame.scores["transfer"]
        entry: dict[str, Any] = {
            "pr_auc": metrics.average_precision(frame.y, s),
            "roc_auc": metrics.roc_auc(frame.y, s),
            "laundering": int(frame.y.sum()),
        }
        for label, points in (("source", source_points), ("target_validation", refit_points)):
            entry[label] = {
                p.name: point_metrics(frame, s, p.threshold)
                for p in points
                if p.name in ("best_f1", "budget_10", "budget_100")
            }
        entry["precision_at_budget"] = {
            f"{b:g}": metrics.precision_at_k(frame.y, s, max(1, round(b * len(s) / 10_000)))
            for b in BUDGETS
        }
        if split == TEST:
            entry["typology_recall_budget_10"] = typology_recall(
                frame,
                s >= next(p.threshold for p in refit_points if p.name == "budget_10"),
                attempts.typology,
            )
        out["splits"][split] = entry
    # Score distribution of the target against the source's own validation scores.
    src_scores = pq.read_table(
        source.model_run_dir(champion.run) / "scores" / f"{VALIDATION}.parquet",
        columns=["score_main"],
    )["score_main"].to_numpy()
    edges = quantile_edges(src_scores, STABILITY_BINS)
    out["score_psi_vs_source_validation"] = {
        split: psi(bin_counts(src_scores, edges), bin_counts(f.scores["transfer"], edges))
        for split, f in scored.items()
    }
    out["seconds"] = round(time.perf_counter() - started, 1)
    path = validation_dir(target) / f"transfer-{source.dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=_default) + "\n", encoding="utf-8")
    return out


# The job --------------------------------------------------------------------------------------


def validate(
    paths: DatasetPaths,
    parts: Sequence[str],
    rules: RuleSet,
    settings: Settings,
    *,
    reps: int = 500,
) -> dict[str, Path]:
    """Compute and write the requested parts; return their files."""
    from fincrime import validation_checks

    written: dict[str, Path] = {}
    for part in parts:
        started = time.perf_counter()
        if part == "performance":
            document = performance(paths, reps)
        elif part == "stability":
            document = stability(paths)
        elif part == "below_the_line":
            document = below_the_line(paths, rules)
        elif part in ("coverage", "dollars"):
            if "coverage" in written and part == "dollars":
                continue
            coverage, dollars = coverage_and_dollars(paths, rules)
            written["coverage"] = write_part(paths, "coverage", coverage)
            written["dollars"] = write_part(paths, "dollars", dollars)
            log.info(
                "%s: coverage and dollars in %.0f s", paths.dataset, time.perf_counter() - started
            )
            continue
        elif part == "leakage":
            document = validation_checks.leakage(paths, rules)
        elif part == "open_items":
            document = validation_checks.open_items(paths, rules, settings)
        else:
            raise ValueError(f"unknown part {part!r}")
        document["seconds"] = round(time.perf_counter() - started, 1)
        written[part] = write_part(paths, part, document)
        log.info("%s: %s in %.0f s", paths.dataset, part, document["seconds"])
    return written
