"""Leakage checks and the open questions of the earlier work, for ``fincrime validate``.

``leakage`` gathers, beyond the checks of ``docs/model.md``:

* the prefix check on the real data (``validate-prefix``): features rebuilt on the data cut at
  a minute, compared with the full feature table for every earlier transaction;
* identity leakage: how the champion does on test transactions whose sender, receiver or pair
  already had laundering in train, against those that did not (facts of ``validate-spark``),
  and on attempts that started in an earlier split against those that started in test;
* proxies of the clock or of the split: the label-free split classifiers and the permutation
  test of ``validate-runs --what adversarial``, and the time-agnostic random split;
* the side tables: how far the same-day dollar rates are from the rates known the day before,
  how many transfers that moves across a rule's dollar threshold, and how far it moves the
  champion's scores and decisions; the high-degree segment's lookahead inside train (facts of
  ``validate-spark``); and what the daily graph snapshot of a transaction contains.

``open_items`` answers, with numbers, the questions the earlier work left open: the spread of
the champion over seeds, the shuffled-label control, the stacking protocol of the GNN, the rise
of ``activity_spike`` candidates from validation to test, the two prioritisation grids widened
after test had been seen, and HI-Medium's borrowed hyperparameters.
"""

import calendar
import json
import logging
from collections.abc import Sequence
from datetime import datetime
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
from fincrime.model import Labels
from fincrime.queue_settings import Settings
from fincrime.scenarios import RuleSet
from fincrime.splits import TEST, TRAIN, VALIDATION, read_cutoffs
from fincrime.validation import (
    Attempts,
    Detector,
    Frame,
    detectors,
    read_frame,
    read_frames,
    validation_dir,
)
from fincrime.validation_runs import Champion, read_runs, uniform_window
from fincrime.validation_stats import bin_counts, proportion, psi, quantile_edges

log = logging.getLogger(__name__)

FACTS = "facts"
# Transaction-level dollar thresholds of the scenarios file: a transfer whose price moves across
# one of them changes a rule's verdict on it directly.
FX_SAMPLE_LICIT = 0.1
# The grids of the case queue before they were widened: the penalty grid started at 1e-4 and the
# capacity grid ended at 2,500 cases a day.
FIRST_L2_FLOOR = 1e-4
FIRST_CAPACITY_CEILING = 2_500


def epoch_minute(when: datetime) -> int:
    """Minutes since the epoch of a cut-off (naive times are UTC, as in the lake)."""
    return int(calendar.timegm(when.timetuple()) // 60)


def facts_dir(paths: DatasetPaths) -> Path:
    return validation_dir(paths) / FACTS


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# Leakage --------------------------------------------------------------------------------------


def identity(paths: DatasetPaths, frame: Frame, champion: Detector) -> dict[str, Any] | None:
    """The champion on transactions whose ends or pair had laundering in train, and on the
    rest."""
    location = facts_dir(paths) / "identity" / f"split={frame.split}"
    if not location.exists():
        return None
    facts = pds.dataset(location, format="parquet").to_table()
    ids = facts["transaction_id"].combine_chunks()
    s = frame.scores["champion"]
    groups: dict[str, np.ndarray] = {}
    for column in ("sender_bad", "receiver_bad", "pair_bad", "sender_seen", "receiver_seen"):
        values = facts[column].to_numpy(zero_copy_only=False).astype(np.float64)
        aligned = pd.Series(values, index=ids.to_pylist())
        groups[column] = (
            aligned.reindex(frame.ids.to_pylist()).fillna(0).to_numpy(dtype=np.float64) > 0
        )
    known = groups["sender_bad"] | groups["receiver_bad"]
    unseen = ~groups["sender_seen"] & ~groups["receiver_seen"]
    subsets = {
        "an end laundered in train": known,
        "no end laundered in train": ~known,
        "pair laundered in train": groups["pair_bad"],
        "both ends new since train": unseen,
    }
    t10 = champion.threshold("budget_10")
    tbest = champion.threshold("best_f1")
    y = frame.y.astype(bool)
    out: dict[str, Any] = {"split": frame.split, "subsets": {}}
    for name, mask in subsets.items():
        ym, sm = frame.y[mask], s[mask]
        out["subsets"][name] = {
            "rows": int(mask.sum()),
            "laundering": int(ym.sum()),
            "laundering_share": float(y[mask].sum() / y.sum()) if y.sum() else None,
            "prevalence": float(ym.mean()) if mask.any() else None,
            "pr_auc": metrics.average_precision(ym, sm) if ym.sum() else None,
            "recall_budget_10": proportion(int((sm >= t10)[ym == 1].sum()), int(ym.sum())),
            "recall_best_f1": proportion(int((sm >= tbest)[ym == 1].sum()), int(ym.sum())),
            "precision_budget_10": proportion(
                int(((sm >= t10) & (ym == 1)).sum()), int((sm >= t10).sum())
            ),
        }
    return out


def attempt_starts(paths: DatasetPaths) -> dict[int, int]:
    """The minute of each attempt's earliest listed transaction, by attempt code."""
    patterns = pq.read_table(paths.silver("pattern_transactions"), columns=["transaction_id"])
    listed = pc.unique(patterns["transaction_id"].combine_chunks())
    rows = pds.dataset(paths.silver("transactions"), format="parquet").to_table(
        columns=["transaction_id", "timestamp"], filter=pc.field("transaction_id").isin(listed)
    )
    attempts = Attempts.read(paths)
    index = pc.index_in(rows["transaction_id"], value_set=attempts.ids).to_numpy(
        zero_copy_only=False
    )
    minute = rows["timestamp"].cast(pa.timestamp("s")).cast(pa.int64()).to_numpy() // 60
    return pd.Series(minute).groupby(attempts.attempt[index.astype(np.int64)]).min().to_dict()


def control_by_origin(paths: DatasetPaths, model_file: Path) -> dict[str, Any] | None:
    """A control's validation ROC-AUC for three kinds of laundering against all licit rows:
    transactions of attempts that began in train, of attempts that began later, and untyped
    laundering. Attempts that began in train have siblings in train, which the control was fitted
    on as licit or as random positives."""
    import lightgbm as lgb

    from fincrime.validation_runs import score

    if not model_file.exists():
        return None
    champion = Champion.of(paths)
    labels = Labels.read(paths)
    s, _, _ = score(
        lgb.Booster(model_file=str(model_file)), paths, VALIDATION, champion.names, labels
    )
    frame = read_frame(paths, VALIDATION, labels, Attempts.read(paths), {})
    start = attempt_starts(paths)
    cutoff = epoch_minute(read_cutoffs(paths).validation_start)
    began = np.array([start.get(a, cutoff) for a in frame.attempt])
    licit = frame.y == 0
    groups = {
        "attempts_begun_in_train": (frame.y == 1) & (frame.attempt >= 0) & (began < cutoff),
        "attempts_begun_in_validation": (frame.y == 1) & (frame.attempt >= 0) & (began >= cutoff),
        "untyped": (frame.y == 1) & (frame.attempt < 0),
    }
    out = {}
    for name, mask in groups.items():
        keep = licit | mask
        out[name] = {
            "laundering": int(mask.sum()),
            "roc_auc": metrics.roc_auc(mask[keep].astype(np.int8), s[keep]) if mask.any() else None,
        }
    return out


def attempt_start(paths: DatasetPaths, frame: Frame, champion: Detector) -> dict[str, Any]:
    """Attempt recall on test for attempts that began before test and for those that began in
    it (an attempt's start is its earliest listed transaction)."""
    start = attempt_starts(paths)
    cutoff = epoch_minute(read_cutoffs(paths).bounds()[frame.split][0])
    s = frame.scores["champion"]
    out: dict[str, Any] = {}
    for point in ("best_f1", "budget_10"):
        flagged = s >= champion.threshold(point)
        present = np.unique(frame.attempt[frame.attempt >= 0])
        detected = set(np.unique(frame.attempt[(frame.attempt >= 0) & flagged]).tolist())
        earlier = [a for a in present if start[a] < cutoff]
        fresh = [a for a in present if start[a] >= cutoff]
        out[point] = {
            "began_earlier": proportion(sum(a in detected for a in earlier), len(earlier)),
            "began_in_split": proportion(sum(a in detected for a in fresh), len(fresh)),
        }
    return {"split": frame.split, "points": out}


def rule_dollar_thresholds(rules: RuleSet) -> list[float]:
    """The dollar thresholds a single transfer is compared with in the scenarios file."""
    out: set[float] = set()
    for s in rules.enabled:
        p = s.parameters
        if s.unit == "transaction" and getattr(p, "min_amount_usd", None):
            out.add(float(p.min_amount_usd))
        if s.type == "structuring":
            out.add(float(p.reporting_threshold_usd))
            out.add(float(p.reporting_threshold_usd) * (1 - float(p.margin)))
    return sorted(out)


def fx_lookahead(paths: DatasetPaths, rules: RuleSet) -> dict[str, Any] | None:
    """How far the same-day dollar rate is from the rate known the day before, and what that
    does to the rules' dollar thresholds and the champion's scores on test."""
    rates_path = paths.profile_table("fx_rates")
    if not rates_path.exists():
        return None
    rates = pd.read_parquet(rates_path)
    rates["transaction_date"] = pd.to_datetime(rates["transaction_date"])
    rates = rates.sort_values(["currency", "transaction_date"])
    rates["previous"] = rates.groupby("currency")["usd_per_unit"].shift(1)
    rates["ratio"] = (rates["previous"] / rates["usd_per_unit"]).fillna(1.0)
    period = rates.groupby("currency")["usd_per_unit"].transform("median")
    deviation = (rates["usd_per_unit"] / period - 1).abs()
    sources = rates.groupby("source").size().to_dict()

    spec = read_feature_spec(paths)
    champion = Champion.of(paths)
    names = champion.names
    currencies = spec["codes"]["payment_currency"]
    lookup = {
        (currencies.index(r.currency), r.transaction_date.date()): r.ratio
        for r in rates.itertuples()
        if r.currency in currencies
    }
    labels = Labels.read(paths)
    j_amount, j_log = names.index("amount_usd"), names.index("log_amount_usd")
    j_ccy = names.index("payment_currency")
    thresholds = np.array(rule_dollar_thresholds(rules))
    crossings = crossing_laundering = rows = 0
    xs, ys, rs = [], [], []
    location = paths.features_table / f"split={TEST}"
    dataset = pds.dataset(location, format="parquet")
    batches = dataset.to_batches(
        columns=["transaction_id", "timestamp", *names], batch_size=262_144
    )
    for batch in batches:
        ids = batch.column(0)
        X = np.column_stack(
            [batch.column(j + 2).to_numpy(zero_copy_only=False) for j in range(len(names))]
        ).astype(np.float32)
        y = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
        days = pd.to_datetime(batch.column(1).to_numpy()).date
        ratio = np.array(
            [
                lookup.get((int(c), d), 1.0) if np.isfinite(c) else 1.0
                for c, d in zip(X[:, j_ccy], days, strict=True)
            ],
            dtype=np.float64,
        )
        before = X[:, j_amount].astype(np.float64)
        after = before * ratio
        side_before = np.searchsorted(thresholds, before, side="right")
        side_after = np.searchsorted(thresholds, after, side="right")
        moved = side_before != side_after
        crossings += int(moved.sum())
        crossing_laundering += int((moved & y).sum())
        rows += len(y)
        keep = y | (uniform_window(ids, 102) < FX_SAMPLE_LICIT)
        xs.append(X[keep])
        ys.append(y[keep])
        rs.append(ratio[keep])
    X, y, ratio = np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)
    booster = champion.booster()
    s0 = booster.predict(X, num_iteration=champion.rounds)
    X[:, j_amount] = (X[:, j_amount] * ratio).astype(np.float32)
    X[:, j_log] = (X[:, j_log] + np.log10(ratio)).astype(np.float32)
    s1 = booster.predict(X, num_iteration=champion.rounds)
    delta = np.abs(s1 - s0)
    flips = {}
    for point in ("best_f1", "budget_10", "budget_100"):
        t = champion.threshold(point)
        changed = (s0 >= t) != (s1 >= t)
        flips[point] = {"rows": int(changed.sum()), "laundering": int((changed & y).sum())}
    return {
        "rates": {
            "currencies": int(rates["currency"].nunique()),
            "days": int(rates["transaction_date"].nunique()),
            "max_relative_deviation_from_period_median": float(deviation.max()),
            "max_relative_day_to_day_change": float((rates["ratio"] - 1).abs().max()),
            "by_source": {str(k): int(v) for k, v in sources.items()},
        },
        "rule_thresholds_usd": thresholds.tolist(),
        "test_rows": rows,
        "test_rows_crossing_a_rule_threshold": crossings,
        "laundering_rows_crossing": crossing_laundering,
        "rescored": {
            "rows": len(y),
            "licit_share": FX_SAMPLE_LICIT,
            "max_abs_score_change": float(delta.max()),
            "median_abs_score_change": float(np.median(delta)),
            "decision_changes": flips,
        },
        "note": "own amount features repriced at the previous day's rate; windowed dollar sums"
        " keep the same-day rates",
    }


def runs_summary(paths: DatasetPaths) -> dict[str, Any]:
    runs = read_runs(paths)
    out: dict[str, Any] = {}
    if "adversarial" in runs:
        a = runs["adversarial"]
        out["adversarial"] = {
            "pairs": [
                {
                    "features": p.get("features", "all"),
                    "first": p["first"],
                    "second": p["second"],
                    "held_out_roc_auc": p["held_out_roc_auc"],
                    "top_gain": p["top_gain"][:8],
                    "top_univariate": p["top_univariate"][:8],
                }
                for p in a["pairs"]
            ],
            "excluded_from_model": a["excluded_from_model"],
            "permutation": a["permutation"],
        }
    if "random-split" in runs:
        r = runs["random-split"]
        out["random_split"] = {
            "rounds": r["rounds"],
            "test_pr_auc": r["results"]["test"]["pr_auc"],
            "validation_pr_auc": r["results"]["validation"]["pr_auc"],
            "test_best_f1": r["results"]["test"]["points"]["best_f1"]["f1"],
        }
    return out


def graph_snapshots(paths: DatasetPaths) -> dict[str, Any]:
    spec = read_feature_spec(paths)
    snapshots = spec.get("graph", {}).get("snapshots", [])
    cutoffs = read_cutoffs(paths)
    return {
        "lookback_days": spec.get("graph", {}).get("lookback_days"),
        "rule": "a transaction on day d sees the snapshot built from the transfers of the"
        " lookback days before d, midnight to midnight",
        "snapshots": snapshots,
        "train_days_with_partial_window": sum(
            1
            for s in snapshots
            if pd.Timestamp(s["date"]) < pd.Timestamp(cutoffs.validation_start)
            and (pd.Timestamp(s["date"]) - pd.Timestamp(cutoffs.start)).days
            < spec.get("graph", {}).get("lookback_days", 0)
        ),
    }


def leakage(paths: DatasetPaths, rules: RuleSet) -> dict[str, Any]:
    found = detectors(paths)
    champion = found[0]
    frames = read_frames(paths, found[:1], (TEST,))
    frame = frames[TEST]
    prefix = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(validation_dir(paths).glob("prefix-*.json"))
    ]
    document = champion_document(paths)
    gain = {i["feature"]: i for i in document["importance"]}
    return {
        "prefix": prefix,
        "identity": identity(paths, frame, champion),
        "attempt_start": attempt_start(paths, frame, champion),
        "fx": fx_lookahead(paths, rules),
        "high_degree": _json(facts_dir(paths) / "high_degree.json"),
        "segment_gain_share": {
            f: gain[f]["gain_share"] for f in ("s_high_degree", "r_high_degree") if f in gain
        },
        "graph_snapshots": graph_snapshots(paths),
        "rule_grid_ties": rule_grid_ties(paths, rules),
        "runs": runs_summary(paths),
        "clock_features_gain_share": {
            f: gain[f]["gain_share"] for f in ("hour", "weekday") if f in gain
        },
    }


def rule_grid_ties(paths: DatasetPaths, rules: RuleSet, tolerance: float = 1e-9) -> dict[str, int]:
    """Rule candidates (every split) whose score sits on a value of its scenario's grid, off
    by a nonzero amount within ``tolerance`` relative: whether such a candidate passes
    depends on the last bits of a floating-point sum, so on the order rows are summed in."""
    location = paths.feature_rule_candidates_dir
    if not location.exists():
        return {}
    table = pds.dataset(location, format="parquet", partitioning="hive").to_table(
        columns=["scenario_id", "score"]
    )
    scenario = table["scenario_id"].to_numpy(zero_copy_only=False)
    score = table["score"].to_numpy(zero_copy_only=False).astype(np.float64)
    out = {}
    for s in rules.enabled:
        mask = scenario == s.id
        grid = np.array([v for v in s.strictness_order if v], dtype=np.float64)
        if not mask.any() or not len(grid):
            continue
        gap = np.min(np.abs(score[mask][:, None] - grid[None, :]) / grid[None, :], axis=1)
        ties = int(((gap > 0) & (gap < tolerance)).sum())
        if ties:
            out[s.id] = ties
    return out


def champion_document(paths: DatasetPaths) -> dict[str, Any]:
    return Champion.of(paths).document


# Open items -----------------------------------------------------------------------------------


def _spread(values: Sequence[float | None]) -> dict[str, Any]:
    kept = np.array([v for v in values if v is not None], dtype=float)
    if len(kept) == 0:
        return {"n": 0}
    return {
        "n": len(kept),
        "mean": float(kept.mean()),
        "sd": float(kept.std(ddof=1)) if len(kept) > 1 else None,
        "min": float(kept.min()),
        "max": float(kept.max()),
        "values": kept.tolist(),
    }


def seeds_summary(paths: DatasetPaths) -> dict[str, Any] | None:
    runs = read_runs(paths)
    seeds = [r for name, r in sorted(runs.items()) if name.startswith("seed-")]
    if not seeds:
        return None
    champion = champion_document(paths)
    main = champion["results"]["main"]
    rows = [
        {
            "run": "champion",
            "seed": champion["config"]["seed"],
            "rounds": champion["best_iteration"],
            "validation_pr_auc": main["validation"]["pr_auc"],
            "test_pr_auc": main["test"]["pr_auc"],
            "test_best_f1": main["test"]["points"]["best_f1"]["f1"],
            "test_recall_budget_10": main["test"]["points"]["budget_10"]["recall"],
        }
    ]
    for r in seeds:
        res = r["results"]
        rows.append(
            {
                "run": r["run"],
                "seed": r["seed"],
                "rounds": r["rounds"],
                "validation_pr_auc": res["validation"]["pr_auc"],
                "test_pr_auc": res["test"]["pr_auc"],
                "test_best_f1": res["test"]["points"]["best_f1"]["f1"],
                "test_recall_budget_10": res["test"]["points"]["budget_10"]["recall"],
            }
        )
    keys = ("validation_pr_auc", "test_pr_auc", "test_best_f1", "test_recall_budget_10")
    return {"runs": rows, "spread": {k: _spread([r[k] for r in rows]) for k in keys}}


def g_(document: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(document, dict) or key not in document:
            return None
        document = document[key]
    return document


LEAF_TRAIN_ROWS = 100_000
LEAF_LICIT_ROWS = 50_000


def leaf_density(paths: DatasetPaths, model_file: Path) -> dict[str, Any] | None:
    """How much training data a control model saw around each validation row, in its own
    trees: for a row, the mean over trees of log(1 + training rows of a train sample in the
    row's leaf). A model fitted to noise can only rank by where rows fall in its trees; if the
    control's ROC-AUC comes back near 0.5 within deciles of this leaf density, that is what it
    ranks by. Validation is sampled (every laundering row, a share of the rest, reweighted)."""
    import lightgbm as lgb

    from fincrime.validation_runs import sample_rows
    from fincrime.validation_stats import Sorted, weighted_roc_auc

    if not model_file.exists():
        return None
    champion = Champion.of(paths)
    names, labels = champion.names, Labels.read(paths)
    spec = read_feature_spec(paths)
    train_rate = min(1.0, LEAF_TRAIN_ROWS / max(spec["rows"]["train"], 1))
    licit_rate = min(1.0, LEAF_LICIT_ROWS / max(spec["rows"]["validation"], 1))
    train = sample_rows(
        paths, [TRAIN], names, labels, lambda ids, y: uniform_window(ids, 108) < train_rate
    )
    valid = sample_rows(
        paths,
        [VALIDATION],
        names,
        labels,
        lambda ids, y: (y == 1) | (uniform_window(ids, 109) < licit_rate),
    )
    booster = lgb.Booster(model_file=str(model_file))
    leaves = booster.predict(train.X, pred_leaf=True)
    counts = [np.bincount(leaves[:, j]) for j in range(leaves.shape[1])]
    del leaves
    at = booster.predict(valid.X, pred_leaf=True)
    density = np.zeros(len(valid))
    for j, c in enumerate(counts):
        leaf = at[:, j]
        density += np.log1p(np.where(leaf < len(c), c[np.minimum(leaf, len(c) - 1)], 0))
    density /= max(len(counts), 1)
    score = booster.predict(valid.X)
    weight = np.where(valid.y == 1, 1.0, 1.0 / licit_rate)
    y = valid.y
    edges = np.unique(np.quantile(density, np.linspace(0, 1, 11)[1:-1]))
    decile = np.digitize(density, edges)
    within, total = 0.0, 0
    for d in np.unique(decile):
        m = decile == d
        k = int(y[m].sum())
        if k < 20 or k == m.sum():
            continue
        auc = weighted_roc_auc(Sorted.of(y[m], score[m]), weight[m])
        if auc is not None:
            within += auc * k
            total += k
    licit = y == 0
    return {
        "rows": len(y),
        "laundering": int(y.sum()),
        "roc_auc_sample": weighted_roc_auc(Sorted.of(y, score), weight),
        "laundering_vs_licit_density_roc_auc": weighted_roc_auc(Sorted.of(y, density), weight),
        "spearman_density_score_licit": float(
            pd.Series(density[licit]).corr(pd.Series(score[licit]), method="spearman")
        ),
        "within_density_decile_roc_auc": within / total if total else None,
    }


def control_model_file(paths: DatasetPaths, run: dict[str, Any]) -> Path:
    from fincrime.validation_runs import champion_control_file, run_models_dir

    if run["run"] == "control-champion":
        found = champion_control_file(Champion.of(paths))
        return found if found is not None else Path("missing")
    return run_models_dir(paths) / f"{run['run']}.txt"


def controls_summary(paths: DatasetPaths) -> dict[str, Any] | None:
    runs = read_runs(paths)
    controls = [r for name, r in sorted(runs.items()) if name.startswith("control-")]
    if not controls:
        return None
    rows = []
    for r in controls:
        v = r["results"][VALIDATION]
        model_file = control_model_file(paths, r)
        leaf = leaf_density(paths, model_file)
        origin = control_by_origin(paths, model_file)
        rows.append(
            {
                "run": r["run"],
                "permutation_seed": r["permutation_seed"],
                "roc_auc": v["roc_auc"],
                "pr_auc": v["pr_auc"],
                "prevalence": v["prevalence"],
                "typed_vs_licit_roc_auc": v["typed_vs_licit_roc_auc"],
                "untyped_vs_licit_roc_auc": v["untyped_vs_licit_roc_auc"],
                "within_payment_format_roc_auc": v["by_payment_format"]["within_mean"],
                "within_amount_band_roc_auc": v["by_amount_band"]["within_mean"],
                "within_train_density_roc_auc": g_(v, "by_train_density_decile", "within_mean"),
                "train_density": v.get("train_density"),
                "by_payment_format": v["by_payment_format"]["strata"],
                "spearman_with_champion": v.get("spearman_with_champion"),
                "leaf_density": leaf,
                "by_origin": origin,
                "within_leaf_density_roc_auc": g_(leaf, "within_density_decile_roc_auc"),
            }
        )
    return {
        "runs": rows,
        "roc_auc": _spread([r["roc_auc"] for r in rows]),
        "within_payment_format_roc_auc": _spread(
            [r["within_payment_format_roc_auc"] for r in rows]
        ),
        "within_train_density_roc_auc": _spread([r["within_train_density_roc_auc"] for r in rows]),
        "within_leaf_density_roc_auc": _spread([r["within_leaf_density_roc_auc"] for r in rows]),
    }


def _senders_on(paths: DatasetPaths, day: pd.Timestamp) -> set[str]:
    """Account keys (``<bank_id>:<account>``) that sent at least one transfer on ``day``."""
    location = paths.silver("transactions") / f"transaction_date={day.date()}"
    if not location.exists():
        return set()
    table = pds.dataset(location, format="parquet").to_table(
        columns=["sender_bank_id", "sender_account"]
    )
    keys = pc.binary_join_element_wise(
        pc.cast(table["sender_bank_id"], pa.string()), table["sender_account"], ":"
    )
    return set(pc.unique(keys).to_pylist())


def activity_spike_days(paths: DatasetPaths) -> dict[str, Any] | None:
    """``activity_spike`` candidates per day (all splits) and what explains them.

    The scenario compares a day's outflow with the account's daily mean over the previous 7
    days. An account that pays once a week on the same weekday has a 7-day mean of a seventh of
    its payment, so its ratio is about 7; one that pays every other week has nothing in the
    previous 7 days, so its ratio is its payment over the floor. For each candidate this checks
    whether its account also sent 7 days earlier (same weekday) or 14 days earlier with nothing
    in between, from the silver transactions (no label is read).
    """
    location = paths.feature_rule_candidates_dir
    if not location.exists():
        return None
    table = pds.dataset(location, format="parquet", partitioning="hive").to_table(
        columns=["account_key", "window_start", "score", "metrics", "split"],
        filter=pc.field("scenario_id") == "activity_spike",
    )
    if table.num_rows == 0:
        return None
    frame = table.to_pandas()
    detail = pd.DataFrame([dict(m) for m in frame["metrics"]])
    frame = pd.concat([frame.drop(columns="metrics"), detail], axis=1)
    frame["day"] = pd.to_datetime(frame["window_start"]).dt.normalize()
    frame["configured"] = frame["ratio"] >= 10
    frame["weekly"] = False
    frame["fortnightly"] = False
    for day, index in frame.groupby("day").groups.items():
        keys = frame.loc[index, "account_key"]
        week = _senders_on(paths, day - pd.Timedelta(days=7))
        fortnight = _senders_on(paths, day - pd.Timedelta(days=14))
        no_history = frame.loc[index, "baseline_daily_usd"].to_numpy() == 0
        frame.loc[index, "weekly"] = keys.isin(week).to_numpy()
        frame.loc[index, "fortnightly"] = keys.isin(fortnight).to_numpy() & no_history
    spec = read_feature_spec(paths)
    rows_per_split = spec["rows"]
    days = []
    for day, g in frame.groupby("day"):
        days.append(
            {
                "day": str(day.date()),
                "weekday": day.day_name(),
                "split": g["split"].mode().iat[0],
                "candidates": len(g),
                "at_configured_ratio": int(g["configured"].sum()),
                "median_ratio": float(g["ratio"].median()),
                "sent_7_days_before": float(g["weekly"].mean()),
                "sent_14_days_before_only": float(g["fortnightly"].mean()),
                "configured_sent_14_days_before_only": float(
                    g.loc[g["configured"], "fortnightly"].mean()
                )
                if g["configured"].any()
                else None,
            }
        )
    by_split = {}
    for split, g in frame.groupby("split"):
        n = rows_per_split.get(split)
        periodic = g["weekly"] | g["fortnightly"]
        configured = g["configured"]
        by_split[split] = {
            "candidates": len(g),
            "per_10k": 10_000 * len(g) / n if n else None,
            "periodic": int(periodic.sum()),
            "not_periodic_per_10k": 10_000 * int((~periodic).sum()) / n if n else None,
            "at_configured_ratio_per_10k": 10_000 * int(configured.sum()) / n if n else None,
            "at_configured_ratio_not_periodic_per_10k": 10_000
            * int((configured & ~periodic).sum())
            / n
            if n
            else None,
        }
    return {"days": days, "by_split": by_split}


def _graph_cache(paths: DatasetPaths) -> Path | None:
    found = sorted(
        (paths.model_files_dir / "gnn").glob("graph-*.npz"), key=lambda p: p.stat().st_mtime
    )
    return found[-1] if found else None


def stacking(paths: DatasetPaths) -> dict[str, Any] | None:
    """The out-of-fold GNN score the stacked model was trained on, against the score it meets
    on validation and test; and a blend fitted on validation instead, for comparison."""
    latest = paths.gold_dir / "gnn" / "latest.json"
    cache = _graph_cache(paths)
    if not latest.exists() or cache is None:
        return None
    run = json.loads(latest.read_text(encoding="utf-8"))["run"]
    scores_dir = paths.model_files_dir / "gnn" / run / "stack" / "scores"
    if not (scores_dir / "fold-0-on-1.npy").exists():
        return None
    graph = np.load(cache)
    minute = graph["minute"]
    ids = pq.read_table(cache.with_suffix(".ids.parquet"))["transaction_id"].combine_chunks()
    cutoffs = read_cutoffs(paths)
    edges = {k: epoch_minute(v[0]) for k, v in cutoffs.bounds().items()}
    ends = {k: epoch_minute(v[1]) for k, v in cutoffs.bounds().items()}
    labels = Labels.read(paths)
    y = pc.is_in(ids, value_set=labels.laundering).to_numpy(zero_copy_only=False).astype(np.int8)
    train = np.flatnonzero((minute >= edges[TRAIN]) & (minute < ends[TRAIN]))
    blocks = np.array_split(np.sort(train), 2)
    oof = [np.load(scores_dir / "fold-1-on-0.npy"), np.load(scores_dir / "fold-0-on-1.npy")]
    out: dict[str, Any] = {"run": run, "folds": []}
    for k, block in enumerate(blocks):
        out["folds"].append(
            {
                "fold": k,
                "rows": len(block),
                "laundering": int(y[block].sum()),
                "oof_pr_auc": metrics.average_precision(y[block], oof[k]),
            }
        )
    train_scores = np.concatenate(oof)
    train_y = np.concatenate([y[b] for b in blocks])
    out["train_oof_pr_auc"] = metrics.average_precision(train_y, train_scores)
    edges_q = quantile_edges(train_scores, 10)
    split_scores = {}
    for split in (VALIDATION, TEST):
        index = np.flatnonzero((minute >= edges[split]) & (minute < ends[split]))
        folds = [np.load(scores_dir / f"fold-{j}-{split}.npy") for j in range(2)]
        mean = np.mean(folds, axis=0)
        split_scores[split] = mean
        out[f"{split}_fold_mean_pr_auc"] = metrics.average_precision(y[index], mean)
        out[f"{split}_fold_pr_auc"] = [metrics.average_precision(y[index], f) for f in folds]
        out[f"psi_train_oof_to_{split}"] = psi(
            bin_counts(train_scores, edges_q), bin_counts(mean, edges_q)
        )
    stack = _json(paths.gold_dir / "gnn" / run / "stack.json")
    champion = champion_document(paths)
    if stack:
        out["stack_rounds"] = stack["best_iteration"]
        out["champion_rounds"] = champion["best_iteration"]
        out["stack_test_pr_auc"] = stack["results"]["stack"]["test"]["pr_auc"]
    out["blend"] = blend_on_validation(paths)
    return out


def blend_on_validation(paths: DatasetPaths) -> dict[str, Any] | None:
    """A logistic blend of the champion's and the GNN's logits fitted on validation (both
    scores are out of sample there), thresholds fixed on validation, test scored once."""
    from fincrime.prioritisation import fit_logistic

    found = [d for d in detectors(paths) if d.name in ("champion", "gnn")]
    if len(found) < 2:
        return None
    frames = read_frames(paths, found, (VALIDATION, TEST))

    def logits(frame: Frame) -> np.ndarray:
        cols = []
        for name in ("champion", "gnn"):
            p = np.clip(frame.scores[name], 1e-7, 1 - 1e-7)
            cols.append(np.log(p / (1 - p)))
        return np.column_stack(cols)

    Xv = logits(frames[VALIDATION])
    mean, sd = Xv.mean(axis=0), Xv.std(axis=0)
    weights, intercept = fit_logistic((Xv - mean) / sd, frames[VALIDATION].y, l2=1e-4)
    out: dict[str, Any] = {"weights": weights.tolist(), "intercept": intercept}
    sv = (Xv - mean) / sd @ weights + intercept
    best = metrics.best_f1(frames[VALIDATION].y, sv)
    k10 = round(10 * len(sv) / 10_000)
    t10 = metrics.threshold_for_budget(sv, k10)
    for split, frame in frames.items():
        s = (logits(frame) - mean) / sd @ weights + intercept
        out[split] = {
            "pr_auc": metrics.average_precision(frame.y, s),
            "best_f1": metrics.at_threshold(frame.y, s, best.threshold).to_dict(),
            "budget_10": metrics.at_threshold(frame.y, s, t10).to_dict(),
            "champion_pr_auc": metrics.average_precision(frame.y, frame.scores["champion"]),
        }
    return out


def grids(paths: DatasetPaths, settings: Settings) -> dict[str, Any] | None:
    """The case queue with the penalty grid as it was before it was widened: the penalty chosen
    on validation and the test outcome at the configured capacity, against the reported run.
    The capacity grid feeds no choice (only the reported curve), so it needs no rerun."""
    from fincrime import prioritisation as pr

    if not paths.latest_prioritisation_file.exists() or not paths.cases_summary.exists():
        return None
    run = json.loads(paths.latest_prioritisation_file.read_text(encoding="utf-8"))["run"]
    reported = json.loads((paths.prioritisation_run_dir(run) / "metrics.json").read_text("utf-8"))
    summary = pr.read_summary(paths)
    scenario_ids = list(summary["scenarios"])
    first_grid = [v for v in settings.combiner.l2_grid if v >= FIRST_L2_FLOOR]
    data = {s: pr.split_data(paths, s, summary, settings, scenario_ids) for s in (VALIDATION, TEST)}
    validation = data[VALIDATION]
    validation.labels = pr.read_labels(paths, VALIDATION, validation.cases)
    strategies = [s for s in pr.available_strategies(settings, validation.cases) if s.fitted]
    rng = np.random.default_rng(settings.seed)
    data[TEST].labels = pr.read_labels(paths, TEST, data[TEST].cases)
    k = settings.capacity.cases_per_day
    out: dict[str, Any] = {
        "run": run,
        "first_l2_grid": first_grid,
        "l2_grid": list(settings.combiner.l2_grid),
        "first_capacity_grid": [c for c in settings.capacity.grid if c <= FIRST_CAPACITY_CEILING],
        "capacity_grid": list(settings.capacity.grid),
        "capacity": k,
        "strategies": {},
    }
    for s in strategies:
        mask = validation.universes[s.id]
        X, names = pr.feature_matrix(validation.cases[mask], s.features, scenario_ids)
        combiner = pr.fit_combiner(
            X,
            validation.labels.case_label[mask],
            validation.day[mask],
            first_grid,
            names,
            settings.combiner.max_iterations,
        )
        d = data[TEST]
        scores = pr.strategy_scores(
            s, d.cases, combiner, scenario_ids, rng, settings.random_repeats
        )
        curve = pr.capacity_curve(d, scores, d.universes[s.id], settings)
        point = next(p for p in curve["capacity"] if p["cases_per_day"] == k)
        rep = reported["operating_point"][s.id][TEST]
        out["strategies"][s.id] = {
            "first_grid_l2": combiner.l2,
            "reported_l2": reported["combiners"][s.id]["l2"],
            "first_grid_test": {
                key: point.get(key)
                for key in ("recall_transactions", "recall_attempts", "transactions_per_hour")
            },
            "reported_test": {
                key: rep.get(key)
                for key in ("recall_transactions", "recall_attempts", "transactions_per_hour")
            },
        }
    return out


def hyperparameters(paths: DatasetPaths) -> dict[str, Any] | None:
    runs = read_runs(paths)
    probes = [r for name, r in sorted(runs.items()) if name.startswith("hp-")]
    champion = champion_document(paths)
    out: dict[str, Any] = {
        "champion_validation_pr_auc": champion["results"]["main"]["validation"]["pr_auc"],
        "searched": champion["config"]["trials"] > 1
        or not champion["config"].get("initial_params_from"),
        "initial_params_from": champion["config"].get("initial_params_from"),
        "search_trials": [
            {"value": t["value"], "best_iteration": t.get("best_iteration")}
            for t in champion.get("search", [])
        ],
    }
    if probes:
        out["probes"] = [
            {
                "run": r["run"],
                "params": {k: r["params"][k] for k in r["params"] if k in _SPACE_KEYS},
                "rounds": r["rounds"],
                "validation_pr_auc": r["results"][VALIDATION]["pr_auc"],
            }
            for r in probes
        ]
        best = max(out["probes"], key=lambda p: p["validation_pr_auc"] or 0)
        out["best_probe"] = best
    return out


_SPACE_KEYS = (
    "learning_rate",
    "num_leaves",
    "min_child_samples",
    "feature_fraction",
    "bagging_fraction",
    "lambda_l2",
    "scale_pos_weight",
)


def open_items(paths: DatasetPaths, rules: RuleSet, settings: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, compute in (
        ("seeds", lambda: seeds_summary(paths)),
        ("controls", lambda: controls_summary(paths)),
        ("activity_spike", lambda: activity_spike_days(paths)),
        ("stacking", lambda: stacking(paths)),
        ("grids", lambda: grids(paths, settings)),
        ("hyperparameters", lambda: hyperparameters(paths)),
    ):
        out[name] = compute()
        log.info("%s: open item %s done", paths.dataset, name)
    return out
