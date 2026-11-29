"""The Spark facts of the validation on made-up silver rows: identity flags, the high-degree
segment's lookahead and the comparison of two feature tables."""

import json
from datetime import datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime.datasets import DatasetPaths
from fincrime.splits import SplitCutoffs
from tests.conftest import SILVER_TRANSACTIONS_SCHEMA, silver_row

START = datetime(2030, 1, 1)
CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=START,
    validation_start=START + timedelta(days=3),
    test_start=START + timedelta(days=4),
    test_end=START + timedelta(days=5),
    tail_end=START + timedelta(days=6),
    window_end=START + timedelta(days=5),
)


def lake(spark, root, rows):
    paths = DatasetPaths(root, "HI-Small")
    frame = spark.createDataFrame(rows, SILVER_TRANSACTIONS_SCHEMA)
    frame.write.mode("overwrite").parquet(str(paths.silver("transactions")))
    paths.splits_file.parent.mkdir(parents=True, exist_ok=True)
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    return paths


def test_identity_facts_flag_ends_and_pairs_that_laundered_in_train(spark, tmp_path):
    from fincrime.validation_spark import identity_facts

    rows = [
        silver_row("t1", "2030-01-01 10:00", (1, "A"), (1, "B"), laundering=True),
        silver_row("t2", "2030-01-02 10:00", (1, "C"), (1, "D")),
        silver_row("v1", "2030-01-04 10:00", (1, "B"), (1, "A")),  # the pair, reversed
        silver_row("v2", "2030-01-04 11:00", (1, "C"), (1, "A")),
        silver_row("e1", "2030-01-05 10:00", (1, "E"), (1, "F")),  # both new
        silver_row("x1", "2030-01-06 10:00", (1, "D"), (1, "C")),
    ]
    paths = lake(spark, tmp_path / "data", rows)
    out = tmp_path / "facts"
    counts = identity_facts(spark, paths, out)
    facts = {r["transaction_id"]: r.asDict() for r in spark.read.parquet(str(out)).collect()}
    assert set(facts) == {"v1", "v2", "e1", "x1"}  # train is not a fact split
    assert facts["v1"]["sender_bad"] and facts["v1"]["receiver_bad"] and facts["v1"]["pair_bad"]
    assert not facts["v2"]["sender_bad"] and facts["v2"]["receiver_bad"]
    assert not facts["v2"]["pair_bad"] and facts["v2"]["sender_seen"]
    assert not any(facts["e1"][k] for k in ("sender_seen", "receiver_seen", "sender_bad"))
    assert facts["x1"]["sender_seen"] and not facts["x1"]["sender_bad"]
    assert counts["validation"]["rows"] == 2 and counts["validation"]["pair_bad"] == 1


def test_high_degree_facts_find_when_an_account_reached_the_threshold(spark, tmp_path):
    from fincrime.validation_spark import high_degree_facts

    rows = [
        silver_row("h1", "2030-01-01 01:00", (1, "H"), (1, "P1")),
        silver_row("h2", "2030-01-01 02:00", (1, "H"), (1, "P1"), laundering=True),  # same one
        silver_row("h3", "2030-01-01 05:00", (1, "P2"), (1, "H")),
        silver_row("h4", "2030-01-02 05:00", (1, "H"), (1, "P3")),  # the third: threshold
        silver_row("h5", "2030-01-02 06:00", (1, "H"), (1, "P4"), laundering=True),
        silver_row("o1", "2030-01-01 03:00", (1, "Q"), (1, "R")),
        silver_row("v1", "2030-01-04 05:00", (1, "H"), (1, "P9")),  # validation: not counted
    ]
    paths = lake(spark, tmp_path / "data", rows)
    facts = high_degree_facts(spark, paths, minimum=3)
    assert facts["accounts"] == 1
    assert facts["counterparties_in_train"] == [4]
    assert facts["hours_to_threshold"]["min"] == pytest.approx(29.0)
    assert facts["train_rows"] == 6
    assert facts["rows_touching_segment"] == 5
    assert facts["rows_before_threshold"] == 3  # h1, h2, h3: before 2030-01-02 05:00
    assert facts["laundering_before_threshold"] == 1


def test_compare_features_counts_every_differing_value(spark, tmp_path):
    from fincrime.validation_spark import compare_features

    def table(root, values):
        paths = DatasetPaths(root, "HI-Small")
        location = paths.features_table / "split=train"
        location.mkdir(parents=True, exist_ok=True)
        stamps = [START + timedelta(minutes=i) for i in range(len(values))]
        pq.write_table(
            pa.table(
                {
                    "transaction_id": [f"t{i}" for i in range(len(values))],
                    "timestamp": pa.array(stamps, pa.timestamp("us")),
                    "f": pa.array(values, pa.float32()),
                    "g": pa.array([1.0] * len(values), pa.float32()),
                }
            ),
            location / "part-0.parquet",
        )
        return paths

    full = table(tmp_path / "full", [1.0, float("nan"), 3.0, 4.0, 5.0])
    cut = table(tmp_path / "cut", [1.0, float("nan"), 3.5, 4.0])
    document = compare_features(spark, full, cut, START + timedelta(minutes=4), ["f", "g"])
    assert document["rows_compared"] == 4
    assert document["values_compared"] == 8
    assert document["values_different"] == 1  # NaN equals NaN; t2 differs
    assert document["features_different"]["f"]["rows_different"] == 1
    assert document["features_different"]["f"]["max_abs_difference"] == pytest.approx(0.5)
    assert document["features_different"]["f"]["rows_missing_on_one_side"] == 0
    assert "g" not in document["features_different"]
