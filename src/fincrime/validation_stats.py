"""Statistics of the model validation, with numpy only: intervals, weighted ranking metrics,
block and cluster bootstraps, and the population stability index.

Every function works on arrays of one population (a split, a day, a band of scores). A row is
*flagged* at threshold ``t`` when its score is ``>= t``, as in ``fincrime.metrics``.

**Intervals.** Proportions with small counts (recall of a typology with a few dozen attempts,
the laundering rate of a band below a threshold) get Wilson score intervals (Wilson 1927), which
keep their coverage near the nominal level where the normal approximation does not. Metrics of
a whole split (PR-AUC, F1 at a threshold) get bootstrap percentile intervals: rows are
resampled in *blocks* (an hour of the clock by default), not one by one, because laundering
transactions of one attempt arrive together and are not independent draws. Statistics of
laundered dollars are resampled by *cluster* (an attempt, or a single untyped transaction):
a few large transfers carry most of the value.

**Stability.** ``psi`` is the population stability index of a current distribution against a
reference one over the same bins: ``sum((c - r) * ln(c / r))``. A bin empty on one side would
make it infinite; proportions are floored at ``PSI_FLOOR``.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Z95 = 1.959963984540054
PSI_FLOOR = 1e-4
# The usual reading of a PSI (Siddiqi 2006, Credit Risk Scorecards, Wiley): below 0.1 no
# significant shift, 0.1 to 0.25 a moderate shift worth watching, above 0.25 a major shift.
PSI_MODERATE, PSI_MAJOR = 0.1, 0.25


def wilson(k: float, n: float, z: float = Z95) -> tuple[float | None, float | None]:
    """The Wilson score interval of a proportion ``k / n`` (None, None when ``n`` is 0)."""
    if n <= 0:
        return None, None
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def proportion(k: float, n: float) -> dict[str, float | int | None]:
    """``k``, ``n``, the rate and its Wilson interval, as one record."""
    low, high = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "low": low, "high": high}


# Weighted ranking metrics ---------------------------------------------------------------------


@dataclass(frozen=True)
class Sorted:
    """Rows sorted by descending score once, so that many weightings reuse the order."""

    y: np.ndarray  # labels in score order
    group_end: np.ndarray  # index of the last row of each distinct score (ties together)
    order: np.ndarray  # the permutation from the input order

    @classmethod
    def of(cls, y: np.ndarray, s: np.ndarray) -> "Sorted":
        s = np.asarray(s, dtype=np.float64)
        order = np.argsort(-s, kind="stable")
        ss = s[order]
        ends = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1] if len(ss) else np.array([], int)
        return cls(np.asarray(y, dtype=np.int8)[order], ends, order)


def weighted_average_precision(ranked: Sorted, w: np.ndarray | None = None) -> float | None:
    """Average precision with row weights (``w`` in the input order; None: all ones).

    With integer weights it equals ``metrics.average_precision`` on the rows repeated that many
    times, which is what a bootstrap resample is.
    """
    weights = np.ones(len(ranked.y)) if w is None else np.asarray(w, dtype=np.float64)
    ws = weights[ranked.order]
    tp = np.cumsum(ws * ranked.y)[ranked.group_end]
    flagged = np.cumsum(ws)[ranked.group_end]
    positives = tp[-1] if len(tp) else 0.0
    if positives <= 0:
        return None
    gained = np.diff(np.r_[0.0, tp]) / positives
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(flagged > 0, tp / flagged, 0.0)
    return float(np.sum(gained * precision))


def weighted_roc_auc(ranked: Sorted, w: np.ndarray | None = None) -> float | None:
    """ROC-AUC with row weights: the weighted share of (positive, negative) pairs in which the
    positive scores higher, ties counting half."""
    weights = np.ones(len(ranked.y)) if w is None else np.asarray(w, dtype=np.float64)
    ws = weights[ranked.order]
    pos = np.add.reduceat(ws * ranked.y, _starts(ranked)) if len(ws) else np.array([])
    neg = np.add.reduceat(ws * (1 - ranked.y), _starts(ranked)) if len(ws) else np.array([])
    total_pos, total_neg = pos.sum(), neg.sum()
    if total_pos <= 0 or total_neg <= 0:
        return None
    # Groups are in descending score order: a positive beats the negatives of later groups.
    neg_below = total_neg - np.cumsum(neg)
    return float((np.sum(pos * neg_below) + 0.5 * np.sum(pos * neg)) / (total_pos * total_neg))


def _starts(ranked: Sorted) -> np.ndarray:
    return np.r_[0, ranked.group_end[:-1] + 1]


def threshold_counts(
    y: np.ndarray, flagged: np.ndarray, w: np.ndarray | None = None
) -> tuple[float, float, float]:
    """(flagged, true positives, positives) with row weights."""
    weights = np.ones(len(y)) if w is None else w
    yy = y.astype(bool)
    return (
        float(weights[flagged].sum()),
        float(weights[flagged & yy].sum()),
        float(weights[yy].sum()),
    )


def prf(flagged: float, tp: float, positives: float) -> tuple[float | None, ...]:
    """Precision, recall and F1 from counts."""
    precision = tp / flagged if flagged else None
    recall = tp / positives if positives else None
    if precision is None or recall is None:
        return precision, recall, None
    return precision, recall, (2 * precision * recall / (precision + recall) if tp else 0.0)


# Bootstraps -----------------------------------------------------------------------------------


def block_weights(blocks: np.ndarray, rng: np.random.Generator, reps: int) -> Iterator[np.ndarray]:
    """Row weights of ``reps`` block bootstrap resamples, one at a time: every distinct block
    id is drawn with replacement as many times as there are blocks, and its rows weigh the
    times it was drawn."""
    codes, index = np.unique(blocks, return_inverse=True)
    for _ in range(reps):
        drawn = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        yield drawn[index].astype(np.float64)


def interval(values: Sequence[float | None], level: float = 0.95) -> tuple[float | None, ...]:
    """The percentile interval of bootstrap replicates (None replicates are left out)."""
    kept = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(kept) == 0:
        return None, None
    tail = (1 - level) / 2
    return float(np.quantile(kept, tail)), float(np.quantile(kept, 1 - tail))


def bootstrap_split(
    y: np.ndarray,
    s: np.ndarray,
    blocks: np.ndarray,
    thresholds: dict[str, float],
    *,
    reps: int = 500,
    seed: int = 0,
) -> dict[str, list[float | None]]:
    """Block bootstrap replicates of a split's PR-AUC, ROC-AUC and, at each threshold, its
    precision, recall, F1 and flagged rows per 10,000."""
    ranked = Sorted.of(y, s)
    flags = {name: s >= t for name, t in thresholds.items()}
    out: dict[str, list[float | None]] = {"pr_auc": [], "roc_auc": []}
    for name in thresholds:
        for key in ("precision", "recall", "f1", "flagged_per_10k"):
            out[f"{name}:{key}"] = []
    rng = np.random.default_rng(seed)
    for w in block_weights(blocks, rng, reps):
        out["pr_auc"].append(weighted_average_precision(ranked, w))
        out["roc_auc"].append(weighted_roc_auc(ranked, w))
        total = w.sum()
        for name, flag in flags.items():
            f, tp, pos = threshold_counts(y, flag, w)
            p, r, f1 = prf(f, tp, pos)
            out[f"{name}:precision"].append(p)
            out[f"{name}:recall"].append(r)
            out[f"{name}:f1"].append(f1)
            out[f"{name}:flagged_per_10k"].append(10_000 * f / total if total else None)
    return out


def cluster_ratio(
    flagged: np.ndarray,
    value: np.ndarray,
    clusters: np.ndarray,
    *,
    reps: int = 1000,
    seed: int = 0,
) -> dict[str, float | None]:
    """The share of ``value`` on flagged rows, with a cluster bootstrap interval (clusters drawn
    with replacement)."""
    value = np.asarray(value, dtype=np.float64)
    total = value.sum()
    point = float(value[flagged].sum() / total) if total > 0 else None
    codes, index = np.unique(clusters, return_inverse=True)
    hit = np.bincount(index, weights=np.where(flagged, value, 0.0), minlength=len(codes))
    whole = np.bincount(index, weights=value, minlength=len(codes))
    rng = np.random.default_rng(seed)
    reps_out = []
    for _ in range(reps):
        drawn = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        denominator = float((drawn * whole).sum())
        reps_out.append(float((drawn * hit).sum()) / denominator if denominator > 0 else None)
    low, high = interval(reps_out)
    return {"share": point, "low": low, "high": high, "clusters": len(codes)}


# Stability ------------------------------------------------------------------------------------


def psi(reference: np.ndarray, current: np.ndarray, floor: float = PSI_FLOOR) -> float | None:
    """The population stability index of ``current`` bin counts against ``reference`` ones."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.sum() <= 0 or cur.sum() <= 0:
        return None
    r = np.maximum(ref / ref.sum(), floor)
    c = np.maximum(cur / cur.sum(), floor)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_band(value: float | None) -> str | None:
    """``stable``, ``moderate`` or ``major`` by the usual thresholds."""
    if value is None:
        return None
    if value < PSI_MODERATE:
        return "stable"
    return "moderate" if value < PSI_MAJOR else "major"


def quantile_edges(sample: np.ndarray, bins: int = 10) -> np.ndarray:
    """Inner bin edges at the sample's quantiles (NaN left out), duplicates merged: values
    ``< edges[0]`` fall in bin 0, values ``>= edges[-1]`` in the last one."""
    x = np.asarray(sample, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.array([])
    edges = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    return np.unique(edges)


def bin_counts(values: np.ndarray, edges: np.ndarray, categorical: bool = False) -> np.ndarray:
    """Counts per bin, with a last bin for NaN. Categorical values are their own bins
    (``edges`` holds the known codes)."""
    x = np.asarray(values, dtype=np.float64)
    missing = ~np.isfinite(x)
    if categorical:
        index = np.searchsorted(edges, x[~missing])
        known = (index < len(edges)) & (edges[np.minimum(index, len(edges) - 1)] == x[~missing])
        counts = np.bincount(index[known], minlength=len(edges) + 1)[: len(edges) + 1]
        counts[len(edges)] += int((~known).sum())  # an unknown code
        return np.r_[counts, missing.sum()]
    index = np.searchsorted(edges, x[~missing], side="right")
    return np.r_[np.bincount(index, minlength=len(edges) + 1), missing.sum()]


# Prefix check ---------------------------------------------------------------------------------

ROUNDING_TOLERANCE = 1e-2  # relative difference below which a changed value is rounding


def running_sum_feature(name: str) -> bool:
    """Features the batch computes as differences of running dollar sums over a bucket of
    accounts (``fincrime.history``, the pair features): their rounding depends on every row of
    the bucket, so on rows that come later."""
    return "_usd_" in name or "pass_ratio" in name or name.endswith("_usd")


def classify_differences(features: dict[str, Any], rule_ties: bool = False) -> dict[str, Any]:
    """Split the features that differ in a prefix check into:

    * ``rounding``: values that move by at most ``ROUNDING_TOLERANCE`` relative, or features
      computed from running dollar sums (whose rounding error has an absolute size, so it can be
      large relative to a small window sum);
    * ``threshold_ties``: rule features (``*_rule_*``) whose candidate appears on one side only,
      when ``rule_ties`` says that candidates sit exactly on a grid value, where the order of a
      floating-point sum decides whether they pass;
    * ``other``: anything else, which would read later rows.
    """
    rounding, ties = [], []
    for f, v in features.items():
        relative = v.get("max_relative_difference")
        small = relative is not None and relative <= ROUNDING_TOLERANCE
        if (running_sum_feature(f) and not v.get("rows_missing_on_one_side")) or (
            small and not v.get("rows_missing_on_one_side")
        ):
            rounding.append(f)
        elif rule_ties and "_rule_" in f:
            ties.append(f)
    return {
        "tolerance": ROUNDING_TOLERANCE,
        "rounding": sorted(rounding),
        "threshold_ties": sorted(ties),
        "other": sorted(set(features) - set(rounding) - set(ties)),
    }
