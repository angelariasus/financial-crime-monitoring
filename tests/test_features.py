"""Features of the transaction model on made-up rows: no feature of a transaction may change
when later rows change, no label may be read, and each feature group computes what it says."""

import ast
import inspect
import json
import math
import random
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import yaml

from fincrime import features, fx, graph_features, history
from fincrime.datasets import DatasetPaths
from fincrime.scenarios import DEFAULT_RULES_FILE, parse_rules
from fincrime.splits import SplitCutoffs

from .conftest import SILVER_TRANSACTIONS_SCHEMA, silver_row

CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=datetime(2030, 1, 1),
    validation_start=datetime(2030, 1, 6, 12, 0),
    test_start=datetime(2030, 1, 8),
    test_end=datetime(2030, 1, 10),
    tail_end=datetime(2030, 1, 12),
    window_end=datetime(2030, 1, 10),
)
# Rows after this minute are removed or changed in the second run; it lies in validation.
CUT = datetime(2030, 1, 7, 10, 30)
USD, EUR = "US Dollar", "Euro"


def made_up_rows(seed: int = 7) -> list[tuple]:
    """About 700 invented transfers among 25 accounts over 11 days, with a high-degree payer,
    repeated pairs, transfers of the same minute, a cycle and a scatter-gather."""
    rng = random.Random(seed)
    accounts = [(1 + i % 3, f"A{i:02d}") for i in range(25)]
    rows, n = [], 0

    def add(when, sender, receiver, amount, fmt="ACH", currency=USD, received=None):
        nonlocal n
        n += 1
        rows.append(
            silver_row(
                transaction_id=f"t{n:05d}",
                when=when.strftime("%Y-%m-%d %H:%M"),
                sender=sender,
                receiver=receiver,
                paid=(f"{amount:.2f}", currency),
                received=received,
                payment_format=fmt,
                laundering=rng.random() < 0.05,
            )
        )

    start = datetime(2030, 1, 1)
    for _ in range(640):
        when = start + timedelta(minutes=rng.randrange(0, 11 * 1440))
        sender, receiver = rng.sample(accounts, 2)
        fmt = rng.choice(["ACH", "ACH", "Wire", "Cash", "Cheque"])
        if rng.random() < 0.15:
            add(when, sender, receiver, rng.uniform(10, 5000), fmt, EUR)
        elif rng.random() < 0.05:
            amount = rng.uniform(10, 5000)
            add(when, sender, receiver, amount, fmt, EUR, (f"{amount * 1.1:.2f}", USD))
        else:
            add(when, sender, receiver, round(rng.uniform(10, 20000), 2), fmt)
    for i in range(20):  # self-transfers
        add(start + timedelta(days=i % 11, hours=3), accounts[i], accounts[i], 500, "Reinvestment")
    hub = (9, "HUB")
    payees = accounts + [(4, f"B{i:02d}") for i in range(15)]
    for i, other in enumerate(payees):  # a payer with 40 counterparties in train
        add(start + timedelta(days=i % 5, minutes=37 * i), hub, other, 900)
    for i, other in enumerate(accounts):
        add(start + timedelta(days=7, minutes=11 * i), hub, other, 950)
    # Planted patterns on accounts of their own: a cycle C0 -> C1 -> C2 -> C0 closed after CUT,
    # two transfers of the same minute, and a scatter-gather S0 -> {W0..W3} -> D0.
    c0, c1, c2 = (5, "C0"), (5, "C1"), (6, "C2")
    day7 = datetime(2030, 1, 7, 8, 0)
    add(day7, c0, c1, 9000)
    add(day7 + timedelta(hours=1), c1, c2, 8800)
    add(day7 + timedelta(hours=4), c2, c0, 8600)
    add(datetime(2030, 1, 7, 9, 0), (5, "P0"), (6, "P1"), 51.25)
    add(datetime(2030, 1, 7, 9, 0), (5, "P0"), (6, "P1"), 61.25)
    for i in range(4):
        add(datetime(2030, 1, 6, 15, 0), (7, "S0"), (7, f"W{i}"), 4000)
        add(datetime(2030, 1, 7, 9, 10 + i), (7, f"W{i}"), (8, "D0"), 3900)
    return rows


def altered(rows: list[tuple], seed: int = 3) -> list[tuple]:
    """Change the rows after CUT: drop a third, change the others, add new ones."""
    rng = random.Random(seed)
    kept = [r for r in rows if r[1] <= CUT]
    for r in rows:
        if r[1] <= CUT or rng.random() < 0.33:
            continue
        r = list(r)
        r[6] = r[6] * Decimal(3)
        r[8] = r[8] * Decimal(3)
        r[5] = "A00" if r[5] != "A00" else "A01"
        kept.append(tuple(r))
    for i in range(30):
        when = CUT + timedelta(minutes=1 + 97 * i)
        kept.append(
            silver_row(
                f"x{i:03d}", when.strftime("%Y-%m-%d %H:%M"), (1, "A03"), (2, f"A{i % 9:02d}")
            )
        )
    return kept


def lake(spark, root, rows, *, labelled: bool, rates=None):
    paths = DatasetPaths(root, "HI-Small")
    frame = spark.createDataFrame(rows, SILVER_TRANSACTIONS_SCHEMA)
    if not labelled:
        frame = frame.drop("is_laundering")
    frame.write.mode("overwrite").parquet(str(paths.silver("transactions")))
    if rates is None:
        rates = fx.usd_rates(frame)
    rates.write.mode("overwrite").parquet(str(paths.profile_table("fx_rates")))
    paths.splits_file.parent.mkdir(parents=True, exist_ok=True)
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    return paths


def made_up_rules():
    document = yaml.safe_load(DEFAULT_RULES_FILE.read_text(encoding="utf-8"))
    document["segments"]["high_degree"]["min_counterparties"] = 30
    return parse_rules(document)


@pytest.fixture(scope="module")
def built(spark, tmp_path_factory):
    """Features of the made-up rows, and of the same rows changed after CUT with no labels."""
    ruleset = made_up_rules()
    rows = made_up_rows()
    first = lake(spark, tmp_path_factory.mktemp("original") / "data", rows, labelled=True)
    spec = features.build_features(spark, first, ruleset)
    rates = spark.read.parquet(str(first.profile_table("fx_rates")))
    second = lake(
        spark,
        tmp_path_factory.mktemp("altered") / "data",
        altered(rows),
        labelled=False,
        rates=rates,  # the gold rates are an input, the same in both runs
    )
    features.build_features(spark, second, ruleset)
    return spec, _read(first.features_table), _read(second.features_table)


def _read(path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if frame["timestamp"].dt.tz is not None:
        frame["timestamp"] = frame["timestamp"].dt.tz_convert(None)
    frame["split"] = frame["split"].astype(str)
    return frame


def test_features_before_a_time_ignore_every_later_row(built):
    spec, original, changed = built
    names = spec["features"]
    before = original[original["timestamp"] <= CUT].set_index("transaction_id").sort_index()
    after = changed[changed["timestamp"] <= CUT].set_index("transaction_id").sort_index()
    assert list(before.index) == list(after.index)
    assert len(before) > 300
    pd.testing.assert_frame_equal(before[names], after[names], check_exact=True)
    # The later rows did change something, so the comparison is not vacuous.
    later = original[original["timestamp"] > CUT].set_index("transaction_id")
    common = later.index.intersection(changed.set_index("transaction_id").index)
    assert not later.loc[common, names].equals(
        changed.set_index("transaction_id").loc[common, names]
    )


def test_features_are_built_without_any_label(built):
    """The second run had no label column and no patterns file at all."""
    spec, _, changed = built
    assert spec["label_columns_read"] == []
    assert len(changed) > 0
    assert not {"is_laundering", "typology", "attempt_id"} & set(changed.columns)


@pytest.mark.parametrize("module", [features, history, graph_features])
def test_feature_code_names_no_label(module):
    tree = ast.parse(inspect.getsource(module))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.ClassDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    used = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    } | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    used |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    forbidden = {"is_laundering", "pattern_transactions", "laundering_patterns", "typology"}
    assert not used & forbidden


def test_every_row_gets_the_split_of_its_timestamp(built):
    spec, original, _ = built
    expected = original["timestamp"].map(lambda t: CUTOFFS.split_of(t.to_pydatetime()))
    assert (original["split"] == expected).all()
    assert set(original["split"]) == {"train", "validation", "test", "tail"}
    assert spec["rows"] == original["split"].value_counts().to_dict()


def test_feature_table_matches_the_spec(built):
    spec, original, _ = built
    assert len(spec["features"]) == len(set(spec["features"]))
    assert set(spec["features"]) <= set(original.columns)
    assert sum(len(g) for g in spec["groups"].values()) == len(spec["features"])
    assert (original[spec["features"]].dtypes == np.float32).all()


def test_same_minute_transfers_do_not_see_each_other(built):
    _, original, _ = built
    rows = original.set_index("transaction_id")
    same_minute = rows[rows["amount_usd"].isin([51.25, 61.25])]
    assert len(same_minute) == 2
    assert same_minute["pair_prior_n"].nunique() == 1
    assert same_minute["s_out_n_1h"].nunique() == 1


def test_high_degree_flag_comes_from_train(built):
    _, original, _ = built
    hub_rows = original[original["s_high_degree"] == 1]
    assert len(hub_rows) == 65
    assert (original["r_high_degree"] == 0).all()


def test_scatter_gather_and_cycle_patterns_are_found(built):
    _, original, _ = built
    rows = original.set_index("transaction_id").sort_values("timestamp")
    gather = rows[rows["amount_usd"] == 3900]
    # The k-th gather transfer sees the k - 1 earlier ones from the same origin.
    assert list(gather["sg_gather_n"]) == [0.0, 1.0, 1.0, 1.0]
    closing = rows[rows["amount_usd"] == 8600]
    assert closing["cycle3_n"].iloc[0] == 1.0


# Feature groups on hand-made rows ------------------------------------------------------------


def _rows(spark, *transfers):
    """(id, minute, sender, receiver, usd) -> the columns pair and pattern features read."""
    data = [
        (tid, minute, sender, receiver, sender == receiver, float(usd))
        for tid, minute, sender, receiver, usd in transfers
    ]
    return spark.createDataFrame(
        data,
        "transaction_id string, minute long, sender_id long, receiver_id long, is_self boolean,"
        " amount_usd double",
    )


def test_a_cycle_feature_ignores_edges_after_the_transaction(spark):
    hubs = spark.createDataFrame([], "account_id long")
    rows = _rows(
        spark,
        ("e1", 100, 2, 3, 10),  # r=2 -> w=3
        ("e2", 110, 3, 1, 10),  # w=3 -> s=1
        ("q", 120, 1, 2, 10),  # s=1 -> r=2 closes the cycle 2 -> 3 -> 1 -> 2
        ("e3", 130, 2, 4, 10),  # 2 -> 4 -> 1 only after q
        ("e4", 140, 4, 1, 10),
        ("q2", 150, 1, 2, 10),  # sees both
        ("e5", 155, 5, 1, 10),  # 2 -> 5 -> 1 out of time order: 5 -> 1 before 2 -> 5
        ("e6", 156, 2, 5, 10),
        ("q3", 160, 1, 2, 10),
        ("q4", 130 + features.PATTERN_WINDOW_MIN, 1, 2, 10),  # e1 and e2 have left the window
    )
    out = features.pattern_features(rows, hubs).toPandas().set_index("transaction_id")
    assert out.loc["q", "cycle3_n"] == 1
    assert out.loc["q2", "cycle3_n"] == 2
    assert out.loc["q3", "cycle3_n"] == 2
    assert out.loc["q4", "cycle3_n"] == 1  # e3 -> e4 still inside, e1 -> e2 not
    assert out.loc["e1", "cycle3_n"] == 0
    assert out.loc["q2", "cycle2_n"] == 0
    assert out.loc["e3", "cycle2_n"] == 0


def test_pair_features_count_earlier_transfers_both_ways(spark):
    rows = _rows(
        spark,
        ("a", 10, 1, 2, 5),
        ("b", 10, 1, 2, 7),  # same minute as a: neither sees the other
        ("c", 20, 2, 1, 3),
        ("d", 30, 1, 2, 1),
        ("s", 40, 1, 1, 1),
    )
    out = features.pair_features(rows).toPandas().set_index("transaction_id")
    assert list(out.loc[["a", "b", "c", "d"], "pair_prior_n"]) == [0, 0, 0, 2]
    assert out.loc["a", "pair_prior_usd"] == 0
    assert out.loc["d", "pair_prior_usd"] == 12
    assert out.loc["d", "pair_gap_min"] == 20
    assert out.loc["c", "pair_reverse_n"] == 2
    assert out.loc["d", "pair_reverse_n"] == 1
    assert out.loc["d", "pair_reverse_gap_min"] == 10
    assert np.isnan(out.loc["a", "pair_gap_min"])
    assert np.isnan(out.loc["s", "pair_reverse_n"])


def test_rule_candidates_count_from_the_end_of_their_evaluation_point(spark):
    ruleset = made_up_rules()
    key = "1:A01"
    candidates = spark.createDataFrame(
        [
            # Last transfer 09:00, evaluated at midnight: usable from 01-03 00:00 only.
            ("fan_out", key, None, datetime(2030, 1, 2, 9), datetime(2030, 1, 3), 7.0),
            ("cycle", key, None, datetime(2030, 1, 2, 9), datetime(2030, 1, 2, 9, 1), 900.0),
            ("ach_new_payee", None, "t1", datetime(2030, 1, 2, 9), datetime(2030, 1, 2, 9), 1.0),
        ],
        "scenario_id string, account_key string, transaction_id string, alert_time timestamp,"
        " window_end timestamp, score double",
    )
    minute = lambda d: int(d.timestamp() // 60)  # noqa: E731
    queries = spark.createDataFrame(
        [
            ("t1", minute(datetime(2030, 1, 2, 10)), 0),
            ("t2", minute(datetime(2030, 1, 3, 0, 0)), 0),
        ],
        "transaction_id string, minute long, receiver_id long",
    ).withColumn("sender_id", features.F.xxhash64(features.F.lit(key)))
    per_account, per_transaction, _, _ = features.rule_features(candidates, queries, ruleset)
    acct = per_account.toPandas().set_index("minute").sort_index()
    sender = acct[acct["account"] != 0]
    assert np.isnan(sender.iloc[0]["rule_fan_out_score"])
    assert np.isnan(sender.iloc[0]["rule_cycle_score"])
    assert sender.iloc[1]["rule_fan_out_score"] == 7.0
    assert sender.iloc[1]["rule_fan_out_age_min"] == 0.0
    assert sender.iloc[1]["rule_cycle_score"] == 900.0
    flags = per_transaction.toPandas().set_index("transaction_id")
    assert flags.loc["t1", "rule_ach_new_payee"] == 1.0
    assert flags.loc["t2", "rule_ach_new_payee"] == 0.0


def test_history_matches_a_direct_count():
    rng = np.random.default_rng(1)
    n = 300
    events = {
        "account": rng.integers(0, 4, n),
        "minute": rng.integers(0, 3000, n),
        "outgoing": rng.random(n) < 0.5,
        "counterparty": rng.integers(0, 6, n),
        "bank": rng.integers(0, 3, n),
        "currency": rng.integers(0, 3, n),
        "usd": rng.integers(1, 100, n).astype(float),
        "ach": rng.random(n) < 0.3,
    }
    queries = {"account": rng.integers(0, 5, 200), "minute": rng.integers(0, 3200, 200)}
    out = history.account_history(events, queries)
    for i in range(200):
        a, t = queries["account"][i], queries["minute"][i]
        past = (events["account"] == a) & (events["minute"] < t)
        for name, length in history.WINDOWS.items():
            seen = past & (events["minute"] >= t - length)
            sent, got = seen & events["outgoing"], seen & ~events["outgoing"]
            in_usd = events["usd"][got].sum()
            expected = {
                "out_n": sent.sum(),
                "in_n": got.sum(),
                "out_usd": events["usd"][sent].sum(),
                "in_usd": in_usd,
                "out_cp": len(set(events["counterparty"][sent])),
                "in_cp": len(set(events["counterparty"][got])),
                "banks": len(set(events["bank"][seen])),
                "ccys": len(set(events["currency"][seen])),
                "ach_share": events["ach"][seen].mean() if seen.any() else np.nan,
                "pass_ratio": events["usd"][sent].sum() / in_usd if in_usd else np.nan,
            }
            for feature, value in expected.items():
                assert np.isclose(out[f"{feature}_{name}"][i], value, equal_nan=True), feature
        assert out["prior_n"][i] == past.sum()
        gap = t - events["minute"][past].max() if past.any() else np.nan
        assert np.isclose(out["gap_min"][i], gap, equal_nan=True)


def test_history_dollar_sums_are_exact_and_ignore_other_rows():
    """A window sum is the exact sum rounded once, and no row of another account or of a later
    minute moves it (a floating-point running sum over the bucket would lose the cents)."""
    quiet = {
        "account": np.full(6, 7),
        "minute": np.array([0, 10, 20, 30, 40, 50]),
        "outgoing": np.array([True, False, True, True, False, True]),
        "counterparty": np.arange(6),
        "bank": np.zeros(6, dtype=int),
        "currency": np.zeros(6, dtype=int),
        "usd": np.array([0.1, 0.2, 0.3, 1e-3, 0.7, 2.25]),
        "ach": np.zeros(6, dtype=bool),
    }
    queries = {"account": np.full(3, 7), "minute": np.array([35, 45, 60])}
    alone = history.account_history(quiet, queries)
    # An account that sorts first in the bucket, with huge transfers before and after.
    loud = {k: np.concatenate([np.asarray(v)[:2], np.asarray(v)]) for k, v in quiet.items()}
    loud["account"] = np.concatenate([np.full(2, 3), quiet["account"]])
    loud["minute"] = np.concatenate([np.array([5, 900]), quiet["minute"]])
    loud["usd"] = np.concatenate([np.array([3e15, 7e16]), quiet["usd"]])
    shuffled = np.random.default_rng(4).permutation(len(loud["account"]))
    crowded = history.account_history({k: v[shuffled] for k, v in loud.items()}, queries)
    for name in history.feature_names():
        np.testing.assert_array_equal(alone[name], crowded[name], err_msg=name)
    assert alone["out_usd_1h"][2] == np.float32(math.fsum([0.1, 0.3, 1e-3, 2.25]))
    assert alone["in_usd_1h"][1] == np.float32(math.fsum([0.2, 0.7]))


def test_fixed_point_dollars_round_trip_and_prior_sums():
    amounts = np.array([0.01, 1234.5678, 9.487666102359071e-05, 4.0854446080e10])
    assert all(history.unfixed(history.fixed(a)) == a for a in amounts[[0, 1, 3]])
    values = history.fixed_array(amounts)
    assert list(values) == [history.fixed(a) for a in amounts]
    assert list(history.unfixed_array(values)) == [history.unfixed(v) for v in values]
    high, low = history.split_fixed(values[3])
    assert (high << history.FIXED_POINT_BITS) | low == values[3]
    total = history.prior_sums(
        np.array([1, 1, 2, 1, 1]),
        np.array([0, 1, 1, 1, 5]),
        np.array([1e16, 0.5, 3.0, 0.25, 9.0]),
        np.array([1, 1, 2, 3, 1]),
        np.array([1, 2, 2, 0, 5]),
    )
    expected = [1e16, math.fsum([1e16, 0.5, 0.25]), 3.0, 0.0, math.fsum([1e16, 0.75])]
    assert list(total) == expected


def test_snapshot_metrics_of_a_small_graph():
    # 1 -> 2, 1 -> 3, 2 -> 1 (twice), 2 -> 3, 3 -> 4, a loop at 5 and a separate pair 6 -> 7.
    nodes, m = graph_features.snapshot_metrics(
        np.array([1, 1, 2, 2, 2, 3, 5, 6]), np.array([2, 3, 1, 1, 3, 4, 5, 7])
    )
    at = {int(node): i for i, node in enumerate(nodes)}
    assert 5 not in at
    assert m["g_out_deg"][at[1]] == 2 and m["g_in_deg"][at[1]] == 1
    assert m["g_mutual"][at[1]] == 1 and m["g_mutual"][at[3]] == 0
    assert m["g_wcc_size"][at[4]] == 4 and m["g_wcc_size"][at[7]] == 2
    assert m["g_core"][at[1]] == 2 and m["g_core"][at[4]] == 1 and m["g_core"][at[6]] == 1
    assert np.isclose(m["g_pagerank"].sum(), len(nodes))
    assert m["g_nbr_in_deg"][at[1]] == 1.5  # its payees: 2 has one payer, 3 has two
    assert np.isnan(m["g_nbr_out_deg"][at[6]])


def test_snapshot_edges_stop_before_the_snapshot_day():
    day = np.array([0, 1, 2, 3])
    src, dst = graph_features.snapshot_edges(day, np.arange(4), np.arange(4) + 10, 3, 2)
    assert list(src) == [1, 2]
    assert list(dst) == [11, 12]
