"""The ranking and threshold metrics on tiny hand-computed examples."""

import numpy as np
import pytest

from fincrime import metrics

# Sorted by score: 0.9 (+), 0.8 (-), 0.7 (+), 0.6 (-), 0.6 (-), 0.1 (+).
Y = np.array([1, 0, 1, 0, 0, 1])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.1])


def test_precision_recall_curve_keeps_ties_together():
    thresholds, precision, recall = metrics.pr_curve(Y, S)
    assert list(thresholds) == [0.9, 0.8, 0.7, 0.6, 0.1]
    assert np.allclose(precision, [1, 1 / 2, 2 / 3, 2 / 5, 1 / 2])
    assert np.allclose(recall, [1 / 3, 1 / 3, 2 / 3, 2 / 3, 1])


def test_average_precision_is_the_recall_weighted_precision():
    # 1/3 * 1 + 1/3 * 2/3 + 1/3 * 1/2
    assert metrics.average_precision(Y, S) == pytest.approx(13 / 18)
    assert metrics.average_precision(np.zeros(3), np.arange(3)) is None


def test_roc_auc_counts_ties_as_half():
    # Positive-negative pairs won: 0.9 beats 3, 0.7 beats 2, 0.1 beats none.
    assert metrics.roc_auc(Y, S) == pytest.approx(5 / 9)
    assert metrics.roc_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert metrics.roc_auc([1, 1], [0.1, 0.2]) is None


def test_best_f1_takes_the_highest_of_tied_thresholds():
    point = metrics.best_f1(Y, S)
    assert point.threshold == 0.7
    assert (point.flagged, point.true_positives, point.positives) == (3, 2, 3)
    assert point.f1 == pytest.approx(2 / 3)
    assert point.to_dict()["flagged_per_10k"] == pytest.approx(10_000 * 3 / 6)


def test_a_budget_threshold_flags_every_tied_row():
    assert metrics.threshold_for_budget(S, 2) == 0.8
    four = metrics.threshold_for_budget(S, 4)
    assert four == 0.6
    assert metrics.at_threshold(Y, S, four).flagged == 5
    assert metrics.threshold_for_budget(S, 0) == 0.9
    assert metrics.threshold_for_budget(S, 99) == 0.1


def test_precision_at_k():
    assert metrics.precision_at_k(Y, S, 1) == 1.0
    assert metrics.precision_at_k(Y, S, 2) == 0.5
    assert metrics.precision_at_k(Y, S, 3) == pytest.approx(2 / 3)
    assert metrics.precision_at_k(Y, S, 0) is None


def test_point_ratios_without_flags_or_positives():
    point = metrics.at_threshold(Y, S, 2.0)
    assert (point.flagged, point.precision, point.recall, point.f1) == (0, None, 0.0, None)
    assert metrics.at_threshold(np.zeros(3), S[:3], 0.0).recall is None


def test_metrics_agree_with_scikit_learn_on_random_scores():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.05).astype(int)
    s = np.round(rng.random(5_000) + y * 0.3, 2)  # rounded: many ties
    assert metrics.average_precision(y, s) == pytest.approx(sklearn.average_precision_score(y, s))
    assert metrics.roc_auc(y, s) == pytest.approx(sklearn.roc_auc_score(y, s))
