"""The validation's statistics on made-up arrays: intervals, weighted ranking metrics,
bootstraps and the population stability index."""

import numpy as np
import pytest

from fincrime import metrics
from fincrime.validation_stats import (
    PSI_FLOOR,
    Sorted,
    bin_counts,
    block_weights,
    bootstrap_split,
    cluster_ratio,
    interval,
    proportion,
    psi,
    psi_band,
    quantile_edges,
    weighted_average_precision,
    weighted_roc_auc,
    wilson,
)


def test_wilson_interval_matches_the_closed_form():
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    assert wilson(0, 0) == (None, None)
    low, high = wilson(0, 20)
    assert low == 0.0 and 0 < high < 0.2
    record = proportion(3, 4)
    assert record["k"] == 3 and record["n"] == 4 and record["rate"] == 0.75
    assert record["low"] < 0.75 < record["high"]


def made_up_scores(seed=0, n=2_000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(np.int8)
    s = np.round(rng.random(n) + 0.8 * y, 2)  # rounding makes ties
    return y, s


def test_weighted_metrics_equal_the_plain_ones_on_repeated_rows():
    y, s = made_up_scores()
    ranked = Sorted.of(y, s)
    assert weighted_average_precision(ranked) == pytest.approx(metrics.average_precision(y, s))
    assert weighted_roc_auc(ranked) == pytest.approx(metrics.roc_auc(y, s))
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(float)
    repeated_y, repeated_s = np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int))
    assert weighted_average_precision(ranked, w) == pytest.approx(
        metrics.average_precision(repeated_y, repeated_s)
    )
    assert weighted_roc_auc(ranked, w) == pytest.approx(metrics.roc_auc(repeated_y, repeated_s))


def test_block_bootstrap_draws_whole_blocks():
    blocks = np.repeat(np.arange(5), 3)
    for w in block_weights(blocks, np.random.default_rng(0), 20):
        assert w.sum() == len(blocks)  # as many blocks drawn as there are
        assert all(len(set(w[blocks == b])) == 1 for b in range(5))


def test_bootstrap_intervals_cover_the_point_estimate():
    y, s = made_up_scores(n=5_000)
    blocks = np.arange(len(y)) // 100
    reps = bootstrap_split(y, s, blocks, {"half": 0.9}, reps=200, seed=3)
    low, high = interval(reps["pr_auc"])
    assert low < metrics.average_precision(y, s) < high
    point = metrics.at_threshold(y, s, 0.9)
    low, high = interval(reps["half:precision"])
    assert low < point.precision < high
    assert set(reps) >= {"roc_auc", "half:recall", "half:f1", "half:flagged_per_10k"}
    assert interval([None, None]) == (None, None)


def test_cluster_ratio_resamples_clusters():
    flagged = np.array([True, False, True, False])
    value = np.array([10.0, 30.0, 50.0, 10.0])
    clusters = np.array([0, 0, 1, 2])
    out = cluster_ratio(flagged, value, clusters, reps=300, seed=0)
    assert out["share"] == pytest.approx(60 / 100)
    assert out["clusters"] == 3
    assert 0 <= out["low"] <= out["share"] <= out["high"] <= 1


def test_psi_is_zero_for_the_same_distribution_and_grows_with_a_shift():
    ref = np.array([100, 200, 300, 400])
    assert psi(ref, ref * 3) == pytest.approx(0.0)
    shifted = np.array([400, 300, 200, 100])
    p, q = ref / ref.sum(), shifted / shifted.sum()
    assert psi(ref, shifted) == pytest.approx(np.sum((q - p) * np.log(q / p)))
    # An empty bin is floored, not infinite.
    assert np.isfinite(psi(np.array([10, 0]), np.array([5, 5])))
    assert psi(np.array([10, 0]), np.array([10, 0])) == pytest.approx(0.0, abs=PSI_FLOOR)
    assert [psi_band(x) for x in (0.05, 0.2, 0.3, None)] == ["stable", "moderate", "major", None]


def test_bins_keep_missing_values_and_codes_apart():
    x = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 5.0])
    edges = quantile_edges(x, 2)
    assert edges.tolist() == [3.0]
    assert bin_counts(x, edges).tolist() == [2, 3, 1]
    codes = np.array([0.0, 1.0, 1.0, 7.0, np.nan])
    assert bin_counts(codes, np.array([0.0, 1.0, 2.0]), categorical=True).tolist() == [
        1,
        2,
        0,
        1,  # unknown code
        1,  # missing
    ]
    assert len(bin_counts(np.array([]), edges)) == len(edges) + 2
