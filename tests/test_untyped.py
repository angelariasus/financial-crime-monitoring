"""The untyped-laundering detectors on a made-up lake: chosen on validation, test read once."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime import untyped

from .test_validation import made_up_lake


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    """The validation tests' lake, with invented account keys on the silver rows: a few
    accounts send most laundering, and train's launderers launder again later."""
    paths = made_up_lake(tmp_path_factory.mktemp("untyped") / "data")
    silver = paths.silver("transactions")
    table = pq.read_table(silver)
    rng = np.random.default_rng(5)
    n = table.num_rows
    bad = table["is_laundering"].to_numpy(zero_copy_only=False)
    sender = np.where(bad & (rng.random(n) < 0.5), rng.integers(0, 5, n), rng.integers(5, 400, n))
    receiver = rng.integers(0, 400, n)
    table = table.append_column("sender_bank_id", pa.array(np.full(n, 7, dtype=np.int64)))
    table = table.append_column("sender_account", pa.array([f"S{i:03d}" for i in sender]))
    table = table.append_column("receiver_bank_id", pa.array(np.full(n, 8, dtype=np.int64)))
    table = table.append_column("receiver_account", pa.array([f"R{i:03d}" for i in receiver]))
    for old in silver.glob("*.parquet"):
        old.unlink()
    pq.write_table(table, silver / "part-0.parquet")
    return paths


def test_untyped_detectors_are_chosen_on_validation_and_read_test_once(lake, monkeypatch):
    reads: list[str] = []
    original = untyped._batches

    def recording(paths, split, names):
        reads.append(split)
        yield from original(paths, split, names)

    monkeypatch.setattr(untyped, "_batches", recording)
    document = untyped.evaluate_untyped(lake, threads=2)
    assert reads == ["validation", "test"]
    validation, test = document["validation"], document["test"]
    assert validation["untyped"] > 0 and validation["typed_left_out"] > 0
    assert set(validation["detectors"]) == set(untyped.DETECTORS)
    # Rankings are measured at every volume; rules at their own.
    assert set(validation["detectors"]["dedicated"]["volumes"]) == {str(v) for v in untyped.VOLUMES}
    assert "per_10k" in validation["detectors"]["watch_list"]
    assert validation["detectors"]["watch_list"]["hits"] > 0
    # Every decision rests on validation alone.
    reference = validation["champion_all_laundering"]["precision"]
    for name, decision in document["decisions"].items():
        assert decision["reference_precision"] == reference
        assert decision["adopted"] == (
            decision["best_validation_precision"] >= reference
            and decision["at_volume_per_10k"] <= untyped.ADOPTION_MAX_VOLUME
        ), name
    assert test["rows"] > 0
    assert (untyped.untyped_dir(lake) / "untyped.json").exists()


def test_volume_points_and_rule_point():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0] * 1000, dtype=np.int8)
    s = y + np.linspace(0, 0.5, len(y))
    points = untyped.volume_points(y, s)
    assert points["1"]["alerts"] == 1 and points["1"]["precision"] == 1.0
    assert points["100"]["alerts"] == 100 and points["100"]["recall"] == 100 / 2000
    rule = untyped.rule_point(y, y == 1)
    assert rule["precision"] == 1.0 and rule["recall"] == 1.0 and rule["per_10k"] == 2000
