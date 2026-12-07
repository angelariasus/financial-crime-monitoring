"""The streaming scorer on made-up rows: the online state against the batch features, the tie
rule, the producer's payload (no label) and, with a broker, the whole loop through Kafka."""

import json
import os
import random
import socket
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime import history, stream_parity, stream_side
from fincrime.datasets import DatasetPaths
from fincrime.stream_kafka import (
    PRODUCED_HEADER,
    Replay,
    decode,
    encode,
    pacing_offsets,
    replay,
    topic_names,
)
from fincrime.stream_state import (
    Engine,
    FeatureSpec,
    SideTables,
    Transfer,
    _Distinct,
    minute_of,
)

from .test_features import CUTOFFS, lake, made_up_rows, made_up_rules

# The state against the batch features ---------------------------------------------------------


@pytest.fixture(scope="module")
def batch_lake(spark, tmp_path_factory):
    """Batch features and side tables of the made-up rows."""
    from fincrime import features

    ruleset = made_up_rules()
    paths = lake(spark, tmp_path_factory.mktemp("stream") / "data", made_up_rows(), labelled=True)
    features.build_features(spark, paths, ruleset)
    stream_side.prepare_side_tables(spark, paths, ruleset)
    table = pq.read_table(paths.features_table)
    return paths, ruleset, table


def _silver_transfers(paths: DatasetPaths) -> list[Transfer]:
    out = []
    for batch in stream_side.silver_batches(paths, None, None):
        out += stream_side.transfers_of(batch)
    return out


@pytest.mark.parametrize("busy_events", [2, 1_000_000])
def test_online_features_equal_the_batch_features(batch_lake, busy_events):
    """Every feature of every transaction, through both code paths of busy accounts."""
    paths, ruleset, table = batch_lake
    spec = FeatureSpec.read(paths.features_file)
    engine = Engine(spec, stream_side.load_side(paths), ruleset, busy_events=busy_events)
    described = {}
    for transfer in _silver_transfers(paths):
        described[transfer.transaction_id] = engine.describe(transfer).values
    ids = table.column("transaction_id").to_pylist()
    assert set(ids) <= set(described)
    stream = np.asarray([described[i] for i in ids], dtype=np.float32)
    for j, name in enumerate(spec.names):
        batch = table.column(name).to_numpy(zero_copy_only=False).astype(np.float32)
        result = stream_parity.compare(stream[:, j], batch)
        # Dollar sums included: both sides sum them exactly.
        assert result["exact"] == result["rows"], (name, result)
    if busy_events == 2:
        assert engine.stats()["busy_accounts"] > 0


def test_online_dollar_sums_stay_exact_when_the_window_slides():
    """An account with weeks of transfers of very different sizes: once its expired transfers
    are dropped and its running sums restart, the window sums still equal the batch's."""
    engine = Engine.__new__(Engine)
    engine.accounts = [None]
    engine.lengths = list(history.WINDOWS.values())
    engine.longest = engine.lengths[-1]
    engine.busy_events = 1_000_000
    engine.pattern_window = 4320
    rng = np.random.default_rng(11)
    n = 600
    minutes = np.sort(rng.integers(0, 30 * 1440, n))
    outgoing = rng.random(n) < 0.5
    usd = np.where(rng.random(n) < 0.1, rng.uniform(1e9, 1e12, n), rng.uniform(0.01, 50.0, n))
    events = {
        "account": np.zeros(n, dtype=int),
        "minute": minutes,
        "outgoing": outgoing,
        "counterparty": rng.integers(1, 40, n),
        "bank": np.zeros(n, dtype=int),
        "currency": np.zeros(n, dtype=int),
        "usd": usd,
        "ach": np.zeros(n, dtype=bool),
    }
    queries = minutes + 1
    batch = history.account_history(events, {"account": np.zeros(n, dtype=int), "minute": queries})
    names = history.feature_names()
    for i in range(n):
        packed = (int(events["counterparty"][i]) << 32) | (1 if outgoing[i] else 0)
        engine._add_event(0, int(minutes[i]), history.fixed(float(usd[i])), packed)
        if i + 1 < n and minutes[i + 1] == minutes[i]:
            continue
        row = np.asarray(engine._history(0, int(queries[i])), dtype=np.float32)
        for j, name in enumerate(names):
            if "usd" in name or "pass_ratio" in name:
                assert np.array_equal(row[j], batch[name][i], equal_nan=True), (i, name)
    assert engine.accounts[0].start < 64  # the running sums were restarted along the way


def test_side_tables_hold_the_segment_and_the_candidates(batch_lake):
    paths, _, _ = batch_lake
    document = json.loads((paths.stream_side_dir / "side.json").read_text(encoding="utf-8"))
    side = stream_side.load_side(paths)
    assert "9:HUB" in side.hubs and document["hubs"] == len(side.hubs)
    assert document["candidates"] == len(side.candidates[0]) > 0
    assert all(s != "round_amount" for s in side.candidates[0])  # account scenarios only


def test_payload_columns_leave_out_the_label():
    assert "is_laundering" not in stream_side.PAYLOAD_COLUMNS
    assert set(stream_side.PAYLOAD_COLUMNS) == set(Transfer._fields)


# The state machine on hand-made transfers -----------------------------------------------------


def _side(**overrides) -> SideTables:
    values = {
        "rates": {},
        "accounts": ([], np.zeros(0, dtype=np.int64)),
        "hubs": set(),
        "candidates": ([], [], np.zeros(0, dtype=np.int64), np.zeros(0)),
        "snapshot": None,
    }
    values.update(overrides)
    return SideTables(**values)


def _spec() -> FeatureSpec:
    """The feature spec of the made-up rule set, as ``features.json`` would list it."""
    from dataclasses import replace

    from fincrime import history
    from fincrime.scenarios import PAYMENT_FORMATS

    ruleset = made_up_rules()
    spec = FeatureSpec(
        names=(),
        windows=dict(history.WINDOWS),
        pattern_window_min=3 * 1_440,
        payment_formats=PAYMENT_FORMATS,
        currencies=("Euro", "US Dollar"),
        account_scenarios=tuple(s.id for s in ruleset.enabled if s.unit == "account"),
        transaction_scenarios=tuple(s.id for s in ruleset.enabled if s.unit == "transaction"),
    )
    return replace(spec, names=tuple(spec.expected_names()))


def _transfer(tid: str, when: str, sender: str, receiver: str, amount: str = "100.00") -> Transfer:
    return Transfer(
        tid, when, 1, sender, 2, receiver, amount, "US Dollar", amount, "US Dollar", "ACH"
    )


def _engine(**side) -> Engine:
    rates = {}
    for day in range(10):
        rates[("US Dollar", (datetime(2030, 1, 1) + timedelta(days=day)).date())] = 1.0
    return Engine(_spec(), _side(rates=rates, **side), made_up_rules())


def test_transfers_of_the_same_minute_do_not_see_each_other():
    engine = _engine()
    names = list(engine.spec.names)
    out_n = names.index("s_out_n_1h")
    a = engine.describe(_transfer("a", "2030-01-02T10:00", "A", "B"))
    b = engine.describe(_transfer("b", "2030-01-02T10:00", "A", "B"))
    c = engine.describe(_transfer("c", "2030-01-02T10:01", "A", "B"))
    assert a.values[out_n] == b.values[out_n] == 0
    assert c.values[out_n] == 2
    assert b.values[names.index("pair_prior_n")] == 0
    assert c.values[names.index("pair_prior_n")] == 2


def test_a_late_transfer_is_counted_not_applied_before_its_minute():
    engine = _engine()
    engine.describe(_transfer("a", "2030-01-02T10:05", "A", "B"))
    engine.describe(_transfer("b", "2030-01-02T10:01", "A", "B"))
    assert engine.late == 1


def test_candidates_become_visible_at_their_minute():
    minute = minute_of("2030-01-02T00:00")
    engine = _engine(
        candidates=(["fan_out"], ["1:A"], np.array([minute]), np.array([7.0])),
    )
    names = list(engine.spec.names)
    before = engine.describe(_transfer("a", "2030-01-01T23:59", "A", "B"))
    at = engine.describe(_transfer("b", "2030-01-02T00:00", "A", "B"))
    later = engine.describe(_transfer("c", "2030-01-02T00:30", "A", "B"))
    score, age = names.index("s_rule_fan_out_score"), names.index("s_rule_fan_out_age_min")
    assert np.isnan(before.values[score])
    assert at.values[score] == 7.0 and at.values[age] == 0.0
    assert later.values[age] == 30.0


def test_distinct_counts_follow_sliding_windows():
    rng = random.Random(5)
    lengths = [3, 10, 40]
    distinct = _Distinct(len(lengths))
    events: list[tuple[int, int]] = []
    t = 0
    for _ in range(400):
        t += rng.randrange(0, 4)
        counts = distinct.counts(t, lengths)
        for j, w in enumerate(lengths):
            assert counts[j] == len({k for u, k in events if t - w <= u < t})
        for _ in range(rng.randrange(0, 3)):
            key = rng.randrange(0, 12)
            events.append((t, key))
            distinct.add(t, key)
        t += 1


# The producer ------------------------------------------------------------------------------


class _Recorder:
    def __init__(self):
        self.messages = []

    def produce(self, topic, value, key, timestamp, headers, on_delivery):
        self.messages.append((topic, value, key, timestamp, dict(headers)))
        on_delivery(None, None)

    def poll(self, timeout):
        return 0

    def flush(self, timeout):
        return 0


def _silver_with_labels(root: Path) -> DatasetPaths:
    """Made-up silver transactions written with pyarrow, labels included, two days."""
    paths = DatasetPaths(root, "HI-Small")
    rows = []
    start = datetime(2030, 1, 1, 23, 58)
    for i in range(6):
        when = start + timedelta(minutes=i // 2)
        rows.append(
            {
                "transaction_id": f"t{i}",
                "timestamp": when,
                "sender_bank_id": 1,
                "sender_account": f"S{i % 3}",
                "receiver_bank_id": 2,
                "receiver_account": f"R{i % 2}",
                "amount_paid": "10.000000",
                "payment_currency": "US Dollar",
                "amount_received": "10.000000",
                "receiving_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": i % 2 == 0,
                "transaction_date": when.date().isoformat(),
            }
        )
    table = pa.Table.from_pylist(rows)
    table = table.set_column(
        table.schema.get_field_index("amount_paid"),
        "amount_paid",
        table.column("amount_paid").cast(pa.decimal128(22, 6)),
    ).set_column(
        table.schema.get_field_index("amount_received"),
        "amount_received",
        table.column("amount_received").cast(pa.decimal128(22, 6)),
    )
    pq.write_to_dataset(
        table, str(paths.silver("transactions")), partition_cols=["transaction_date"]
    )
    return paths


def test_the_producer_never_sends_the_label(tmp_path):
    paths = _silver_with_labels(tmp_path / "data")
    recorder = _Recorder()
    window = Replay(datetime(2030, 1, 1), datetime(2030, 1, 3))
    result = replay(paths, "unused", "transactions.HI-Small", window, producer=recorder)
    assert result["transfers"] == 6
    for _, value, key, timestamp, headers in recorder.messages:
        payload = json.loads(value)
        assert set(payload) == set(stream_side.PAYLOAD_COLUMNS)
        assert "is_laundering" not in payload and b"laundering" not in value.lower()
        assert timestamp == minute_of(payload["timestamp"]) * 60_000
        assert PRODUCED_HEADER in headers
        assert key == f"1:{payload['sender_account']}".encode()
    times = [m[3] for m in recorder.messages]
    assert times == sorted(times)


def test_paced_replay_spreads_each_minute_and_follows_the_clock(tmp_path):
    paths = _silver_with_labels(tmp_path / "data")
    offsets = pacing_offsets(np.array([10, 10, 11, 13]), 10, 60.0)
    assert list(offsets) == [0.0, 0.5, 1.0, 3.0]
    now = [0.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    window = Replay(datetime(2030, 1, 1), datetime(2030, 1, 3), speedup=60.0)
    replay(paths, "unused", "t", window, producer=_Recorder(), clock=lambda: now[0], sleep=sleep)
    assert round(sum(waits), 6) == 2.5  # three minutes, two transfers in each


def test_payload_round_trip_and_topic_names():
    t = _transfer("x", "2030-01-02T10:00", "A", "B", "12.340000")
    assert decode(encode(t)) == t
    assert topic_names("HI-Small") == ("transactions.HI-Small", "alerts.HI-Small")
    assert topic_names("HI-Small", "paced")[1] == "alerts.HI-Small.paced"


# Parity arithmetic ------------------------------------------------------------------------


def test_compare_counts_exact_close_and_far_values():
    stream = np.array([1.0, np.nan, 2.0, 1e6, 5.0], dtype=np.float32)
    batch = np.array([1.0, np.nan, 2.000001, 1.0001e6, np.nan], dtype=np.float32)
    result = stream_parity.compare(stream, batch)
    assert result["exact"] == 2
    assert result["within_tolerance"] == 3
    assert result["beyond_tolerance"] == 1
    assert result["nan_one_side"] == 1


# Through Kafka -----------------------------------------------------------------------------


def _broker() -> str | None:
    bootstrap = os.environ.get("FINCRIME_KAFKA_BOOTSTRAP")
    if not bootstrap:
        return None
    host, _, port = bootstrap.split(",")[0].rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=2):
            return bootstrap
    except OSError:
        return None


@pytest.mark.skipif(_broker() is None, reason="no Kafka broker ($FINCRIME_KAFKA_BOOTSTRAP)")
def test_scoring_through_kafka_matches_the_batch_scores(batch_lake):
    """Produce the made-up test split, score it online with a small model, compare."""
    import lightgbm as lgb

    from fincrime import stream_kafka as sk

    paths, ruleset, table = batch_lake
    spec = FeatureSpec.read(paths.features_file)
    names = list(spec.names)[:40]
    X = np.column_stack(
        [table.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names]
    )
    y = np.random.default_rng(0).random(len(X)) < 0.3
    booster = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_leaves": 7, "min_data_in_leaf": 5},
        lgb.Dataset(X, label=y, feature_name=names),
        num_boost_round=8,
    )
    run = "tiny"
    (paths.model_files_dir / run).mkdir(parents=True, exist_ok=True)
    booster.save_model(str(paths.model_files_dir / run / "model.txt"))
    scores = booster.predict(X).astype(np.float32)
    paths.model_run_dir(run).mkdir(parents=True, exist_ok=True)
    (paths.model_run_dir(run) / "scores").mkdir(exist_ok=True)
    pq.write_table(
        pa.table({"transaction_id": table.column("transaction_id"), "score_main": scores}),
        paths.model_run_dir(run) / "scores" / "all.parquet",
    )
    threshold = float(np.quantile(scores, 0.8))
    (paths.model_run_dir(run) / "metrics.json").write_text(
        json.dumps({"operating_points": {"main": [{"name": "budget_100", "threshold": threshold}]}})
    )
    paths.latest_model_file.write_text(json.dumps({"run": run}))

    bootstrap = _broker()
    tag = uuid.uuid4().hex[:8]
    transactions, alerts = topic_names(paths.dataset, tag)
    sk.ensure_topics(bootstrap, {transactions: 1, alerts: 3})
    window = Replay(CUTOFFS.test_start, CUTOFFS.tail_end)
    sent = sk.replay(paths, bootstrap, transactions, window)
    settings = sk.ScoreSettings(run=f"it-{tag}", start=CUTOFFS.test_start, tag=tag)
    settings.idle_timeout_s = 3.0
    settings.first_message_timeout_s = 30.0
    document = sk.Scorer(paths, bootstrap, settings, ruleset).run()
    assert document["counts"]["scored"] == sent["transfers"] > 0
    parity = stream_parity.run_parity(paths, settings.run)
    assert parity["summary"]["missing_in_stream"] == 0
    assert parity["scores"]["max_abs_diff"] < 1e-6
    assert parity["summary"]["decision_flips"]["budget_100"] == 0
    assert parity["alerts"]["model"]["stream"] == parity["alerts"]["model"]["both"]
    # Scoring again under the same run resumes past everything committed: nothing is rescored.
    settings.idle_timeout_s = 2.0
    settings.first_message_timeout_s = 3.0
    again = sk.Scorer(paths, bootstrap, settings, ruleset).run()
    assert again["counts"]["restored_transfers"] == sent["transfers"]
    assert again["counts"]["scored"] == 0
