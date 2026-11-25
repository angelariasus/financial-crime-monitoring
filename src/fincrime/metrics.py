"""Ranking and threshold metrics of a scored population, with numpy.

Every function takes the labels ``y`` (1 for laundering) and the scores ``s`` of one split; a
row is *flagged* at threshold ``t`` when ``s >= t``. Ties are kept together: a threshold flags
every row with that score, so a budget of ``k`` alerts may flag a few more than ``k`` rows when
scores repeat, and the functions report how many it flagged.
"""

from dataclasses import asdict, dataclass

import numpy as np

PER = 10_000


@dataclass(frozen=True)
class Point:
    """The confusion counts at one threshold, and their ratios."""

    threshold: float
    flagged: int
    true_positives: int
    positives: int
    rows: int

    @property
    def precision(self) -> float | None:
        return self.true_positives / self.flagged if self.flagged else None

    @property
    def recall(self) -> float | None:
        return self.true_positives / self.positives if self.positives else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        return 2 * p * r / (p + r) if p + r else 0.0

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "flagged_per_10k": PER * self.flagged / self.rows if self.rows else None,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def _arrays(y, s) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError("labels and scores differ in length")
    return y, s


def at_threshold(y, s, threshold: float) -> Point:
    y, s = _arrays(y, s)
    flagged = s >= threshold
    return Point(float(threshold), int(flagged.sum()), int(y[flagged].sum()), int(y.sum()), len(y))


def curve(y, s) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Every distinct threshold, highest first, with the rows it flags and its true positives:
    ``(thresholds, flagged, true_positives, positives)``."""
    y, s = _arrays(y, s)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # last row of each distinct score
    tp = np.cumsum(y)[last]
    flagged = last + 1
    return s[last], flagged, tp, int(y.sum())


def pr_curve(y, s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision and recall at every distinct threshold, highest threshold first."""
    thresholds, flagged, tp, positives = curve(y, s)
    precision = tp / flagged
    recall = tp / positives if positives else np.zeros_like(tp, dtype=float)
    return thresholds, precision, recall


def average_precision(y, s) -> float | None:
    """Area under the precision-recall curve as a step function: the mean precision at each
    threshold, weighted by the recall it adds (``sklearn.metrics.average_precision_score``)."""
    thresholds, precision, recall = pr_curve(y, s)
    if len(thresholds) == 0 or recall[-1] == 0:
        return None
    gained = np.diff(np.r_[0.0, recall])
    return float(np.sum(gained * precision))


def roc_auc(y, s) -> float | None:
    """Probability that a random positive scores above a random negative (ties count half)."""
    y, s = _arrays(y, s)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    starts = np.r_[0, np.nonzero(np.diff(sorted_s))[0] + 1]
    ends = np.r_[starts[1:], len(s)]
    mean_rank = (starts + ends + 1) / 2.0  # 1-based average rank of each tie group
    ranks[order] = np.repeat(mean_rank, ends - starts)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def best_f1(y, s) -> Point:
    """The threshold with the highest F1 (the highest such threshold if several tie)."""
    thresholds, flagged, tp, positives = curve(y, s)
    if len(thresholds) == 0:
        raise ValueError("no rows")
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(flagged + positives > 0, 2 * tp / (flagged + positives), 0.0)
    i = int(np.argmax(f1))
    return Point(float(thresholds[i]), int(flagged[i]), int(tp[i]), int(positives), len(y))


def threshold_for_budget(s, k: int) -> float:
    """The score of the ``k``-th highest row: the threshold that flags about ``k`` rows."""
    s = np.asarray(s, dtype=np.float64)
    if len(s) == 0:
        raise ValueError("no rows")
    k = min(max(int(k), 1), len(s))
    return float(np.partition(s, len(s) - k)[len(s) - k])


def precision_at_k(y, s, k: int) -> float | None:
    """Laundering share of the ``k`` highest-scored rows (ties broken by row order)."""
    y, s = _arrays(y, s)
    if k <= 0 or len(y) == 0:
        return None
    top = np.argsort(-s, kind="stable")[: min(k, len(y))]
    return float(y[top].mean())
