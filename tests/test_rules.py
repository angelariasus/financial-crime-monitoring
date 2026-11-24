"""The scenario types on made-up transactions: each has a case that must alert and cases that
must not. Every run drops the label column first, so a scenario that read it would fail."""

import ast
import inspect
from datetime import datetime

import pytest

from fincrime import rules
from fincrime.scenarios import parse_rules
from fincrime.splits import SplitCutoffs

# Train before 01-05, validation to 01-07 12:00 (a split ending inside a day), test to 01-09.
CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=datetime(2030, 1, 1),
    validation_start=datetime(2030, 1, 5),
    test_start=datetime(2030, 1, 7, 12, 0),
    test_end=datetime(2030, 1, 9),
    tail_end=datetime(2030, 1, 10),
    window_end=datetime(2030, 1, 9),
)
EUR = "Euro"
USD = "US Dollar"


def tx(tid, when, sender, receiver, amount="100.00", currency=USD, fmt="ACH", received=None):
    return dict(
        transaction_id=tid,
        when=f"2030-01-{when}",
        sender=sender,
        receiver=receiver,
        paid=(amount, currency),
        received=received,
        payment_format=fmt,
    )


def scenario(sid, kind, parameters, tuning, *, unit="account", lookback=3):
    return {
        "id": sid,
        "name": sid,
        "description": "made up",
        "type": kind,
        "typologies": ["untyped"],
        "unit": unit,
        "lookback_days": lookback,
        "severity": "low",
        "parameters": parameters,
        "tuning": tuning,
    }


def rule_set(*scenarios, high_degree=1000):
    return parse_rules(
        {
            "version": 1,
            "segments": {"high_degree": {"min_counterparties": high_degree}},
            "tuning": {"budget_alerts_per_10k": 10},
            "scenarios": list(scenarios),
        }
    )


@pytest.fixture
def run(spark, silver_transactions):
    """Candidates of every scenario of a rule set, by scenario id, on unlabelled rows."""

    def go(rows, *scenarios, high_degree=1000, splits=("validation", "test")):
        ruleset = rule_set(*scenarios, high_degree=high_degree)
        unlabelled = silver_transactions(*rows).drop("is_laundering")
        ctx = rules.build_context(spark, unlabelled, CUTOFFS, ruleset, splits)
        found = {s.id: rules.candidates(ctx, s).collect() for s in ruleset.scenarios}
        ctx.rows.unpersist()
        return found

    return go


A, B, C, D, E = (1, "A"), (2, "B"), (3, "C"), (4, "D"), (5, "E")


def by_subject(found):
    return {(r.account_key or r.transaction_id, r.split, r.window_end): r for r in found}


def test_evaluation_points_are_day_ends_cut_at_split_ends():
    points = rules.eval_points(CUTOFFS, ["validation", "test"])
    assert [(p.split, p.day.day, p.new_from.hour, p.end) for p in points] == [
        ("validation", 5, 0, datetime(2030, 1, 6)),
        ("validation", 6, 0, datetime(2030, 1, 7)),
        ("validation", 7, 0, datetime(2030, 1, 7, 12)),
        ("test", 7, 12, datetime(2030, 1, 8)),
        ("test", 8, 0, datetime(2030, 1, 9)),
    ]
    with pytest.raises(rules.RulesError, match="not in this dataset"):
        rules.eval_points(CUTOFFS, ["holdout"])


def test_structuring_counts_transfers_just_below_the_threshold(run, spark):
    structuring = scenario(
        "structuring",
        "structuring",
        {"reporting_threshold_usd": 10000, "margin": 0.1, "min_transfers": 3},
        {"parameter": "min_transfers", "grid": [2, 3]},
    )
    found = run(
        [
            tx("s1", "05 09:00", A, B, "9500.00"),
            tx("s2", "05 10:00", A, C, "9600.00"),
            tx("s3", "06 10:00", A, D, "9999.99"),
            tx("s4", "06 11:00", A, B, "500.00"),  # not in the band, not linked
            # The negative: below the band, and at the threshold itself.
            tx("n1", "05 09:00", E, B, "8000.00"),
            tx("n2", "05 10:00", E, C, "10000.00"),
            tx("n3", "06 10:00", E, D, "10000.00"),
        ],
        structuring,
    )["structuring"]
    assert sorted((r.account_key, r.score, tuple(r.transaction_ids)) for r in found) == [
        ("1:A", 2.0, ("s1", "s2")),
        ("1:A", 3.0, ("s1", "s2", "s3")),
    ]
    # At the configured threshold only the three-transfer window is an alert.
    ruleset = rule_set(structuring)
    frame = spark.createDataFrame(
        [("structuring", r.score) for r in found], "scenario_id string, score double"
    )
    assert [r.score for r in rules.alerts_of(frame, ruleset).collect()] == [3.0]


def test_fan_out_and_fan_in_count_distinct_counterparties_and_skip_high_degree(run):
    hub = (9, "H")
    fan_out = scenario(
        "fan_out",
        "fan",
        {"direction": "out", "min_counterparties": 4},
        {"parameter": "min_counterparties", "grid": [3, 4]},
    )
    fan_in = scenario(
        "fan_in",
        "fan",
        {"direction": "in", "min_counterparties": 3},
        {"parameter": "min_counterparties", "grid": [3, 4]},
    )
    rows = [tx(f"h{i}", "02 10:00", hub, (8, f"X{i}")) for i in range(4)]  # train: 4 payees
    rows += [tx(f"y{i}", "05 10:00", hub, (8, f"Y{i}")) for i in range(3)]
    rows += [tx("a1", "05 10:00", A, B), tx("a2", "05 11:00", A, C), tx("a3", "05 12:00", A, D)]
    rows += [tx("a4", "06 10:00", A, E)]
    rows += [tx(f"q{i}", "05 10:00", (6, "Q"), B) for i in range(3)]  # one payee, three times
    rows += [tx(f"r{i}", "06 10:00", (7, f"S{i}"), (7, "R")) for i in range(3)]
    found = run(rows, fan_out, fan_in, high_degree=4)
    out = sorted((r.account_key, r.score, len(r.transaction_ids)) for r in found["fan_out"])
    assert out == [("1:A", 3.0, 3), ("1:A", 4.0, 4)]
    assert [(r.account_key, r.score) for r in found["fan_in"]] == [("7:R", 3.0)]


def test_pass_through_needs_most_of_the_inflow_out_soon_after_it(run):
    pass_through = scenario(
        "pass_through",
        "pass_through",
        {"min_inflow_usd": 5000, "min_pass_ratio": 0.8, "max_pass_ratio": 1.1, "max_hours": 24},
        {"parameter": "max_hours", "grid": [4, 24]},
        lookback=2,
    )
    x, y = (8, "X"), (8, "Y")
    p, q, r, s = (1, "P"), (1, "Q"), (1, "R"), (1, "S")
    found = run(
        [
            tx("p_in", "05 10:00", x, p, "10000.00"),
            tx("p_out", "05 14:00", p, y, "9500.00"),
            tx("q_in", "05 10:00", x, q, "10000.00"),  # only a fifth leaves
            tx("q_out", "05 12:00", q, y, "2000.00"),
            tx("r_out", "05 08:00", r, y, "9500.00"),  # leaves before it arrives
            tx("r_in", "05 10:00", x, r, "10000.00"),
            tx("s_in", "05 10:00", x, s, "10000.00"),  # leaves 34 hours later
            tx("s_out", "06 20:00", s, y, "9800.00"),
        ],
        pass_through,
    )["pass_through"]
    assert [(c.account_key, c.score, c.transaction_ids) for c in found] == [
        ("1:P", 4.0, ["p_in", "p_out"])
    ]
    assert found[0].metrics["pass_ratio"] == pytest.approx(0.95)


def test_cycles_must_follow_time_order_and_close_within_the_window(run):
    cycle = scenario(
        "cycle",
        "cycle",
        {"min_hops": 2, "max_hops": 3, "min_hop_usd": 1000},
        {"parameter": "min_hop_usd", "grid": [0, 1000]},
    )
    g, h = (6, "G"), (7, "H")
    found = run(
        [
            tx("c1", "05 10:00", A, B, "5000.00"),
            tx("c2", "05 12:00", B, C, "5000.00"),
            tx("c3", "06 09:00", C, A, "4000.00"),
            # D -> E -> F -> D, but each transfer happens before the previous one.
            tx("r1", "05 09:00", (8, "F"), D),
            tx("r2", "06 09:00", E, (8, "F")),
            tx("r3", "07 09:00", D, E),
            # G -> H -> G: two rotations respect time order; one cycle.
            tx("g1", "05 10:00", g, h, "2000.00"),
            tx("g2", "05 11:00", h, g, "3000.00"),
            tx("g3", "05 13:00", g, h, "2000.00"),
            # Returns after more than lookback_days.
            tx("i1", "05 10:00", (9, "I"), (9, "J")),
            tx("i2", "08 23:00", (9, "J"), (9, "I")),
        ],
        cycle,
    )["cycle"]
    cycles = {r.account_key: r for r in found}
    assert set(cycles) == {"1:A", "6:G"}
    a = cycles["1:A"]
    assert (a.split, a.score, a.transaction_ids, a.metrics["hops"]) == (
        "validation",
        4000.0,
        ["c1", "c2", "c3"],
        3.0,
    )
    assert (a.window_start, a.alert_time) == (datetime(2030, 1, 5, 10), datetime(2030, 1, 6, 9))
    assert (cycles["6:G"].score, cycles["6:G"].transaction_ids) == (3000.0, ["g1", "g2", "g3"])


def test_round_amount_and_transaction_risk_alert_on_single_transfers(run):
    round_amount = scenario(
        "round_amount",
        "round_amount",
        {"round_unit": 100, "min_amount_usd": 1000},
        {"parameter": "min_amount_usd", "grid": [0, 1000]},
        unit="transaction",
        lookback=0,
    )
    risk = {
        "payment_formats": ["ACH"],
        "route": "cross_bank",
        "min_amount_usd": 10000,
    }
    tuning = {"parameter": "min_amount_usd", "grid": [10000, 20000]}
    large = scenario("large_ach", "transaction_risk", risk, tuning, unit="transaction", lookback=0)
    new_payee = scenario(
        "new_payee",
        "transaction_risk",
        {**risk, "new_counterparty_only": True},
        tuning,
        unit="transaction",
        lookback=0,
    )
    k, same_bank, l_, n = (1, "K"), (1, "M"), (2, "L"), (2, "N")
    found = run(
        [
            tx("round", "05 09:00", A, (1, "B"), "5000.00", fmt="Wire"),
            tx("not_round", "05 09:30", A, (1, "B"), "5000.50", fmt="Wire"),
            tx("cheque", "05 09:00", k, l_, "20000.37", fmt="Cheque"),
            tx("ach", "05 10:00", k, l_, "20000.37"),  # cross-bank, but K paid L before
            tx("same_bank", "05 11:00", k, same_bank, "20000.37"),
            tx("small", "05 12:00", k, (2, "Z"), "900.37"),
            tx("first", "06 10:00", k, n, "15000.37"),
        ],
        round_amount,
        large,
        new_payee,
    )
    assert [(r.transaction_id, r.score) for r in found["round_amount"]] == [("round", 5000.0)]
    assert sorted(r.transaction_id for r in found["large_ach"]) == ["ach", "first"]
    assert [r.transaction_id for r in found["new_payee"]] == ["first"]
    assert found["new_payee"][0].transaction_ids == ["first"]
    assert found["new_payee"][0].account_key is None


def test_activity_change_compares_a_day_with_the_accounts_own_history(run):
    spike = scenario(
        "spike",
        "activity_change",
        {"side": "out", "min_current_usd": 10000, "baseline_floor_usd": 1000, "min_ratio": 10},
        {"parameter": "min_ratio", "grid": [5, 10]},
        lookback=4,
    )
    s, t, u, x = (1, "S"), (1, "T"), (1, "U"), (8, "X")
    rows = [tx(f"s{d}", f"0{d} 10:00", s, x, "100.00") for d in range(1, 5)]
    rows += [tx(f"t{d}", f"0{d} 10:00", t, x, "40000.00") for d in range(1, 5)]
    rows += [
        tx("s_day", "05 10:00", s, x, "50000.00"),
        tx("t_day", "05 10:00", t, x, "50000.00"),  # usual for T
        tx("u_day", "05 10:00", u, x, "9000.00"),  # below the minimum
    ]
    found = run(rows, spike)["spike"]
    assert [(r.account_key, r.score, r.transaction_ids) for r in found] == [
        ("1:S", 50.0, ["s_day"])
    ]
    assert (found[0].metrics["baseline_daily_usd"], found[0].metrics["history_days"]) == (100, 4)


def test_currency_change_needs_an_outflow_in_a_currency_not_received(run):
    change = scenario(
        "conversion",
        "currency_change",
        {"min_converted_usd": 5000},
        {"parameter": "min_converted_usd", "grid": [1000, 5000]},
        lookback=2,
    )
    w, v, c, d = (2, "W"), (3, "V"), (1, "C"), (1, "D")
    found = run(
        [
            # Prices the euro at 2 dollars.
            tx("fx", "02 10:00", (9, "Z1"), (9, "Z2"), "1000.00", received=("500.00", EUR)),
            tx("c_in", "05 10:00", w, c, "5000.00", EUR),
            tx("c_out", "05 15:00", c, v, "9000.00"),
            tx("d_in", "05 10:00", w, d, "5000.00", EUR),
            tx("d_out", "05 15:00", d, v, "4000.00", EUR),
        ],
        change,
    )["conversion"]
    assert [(r.account_key, r.score, r.transaction_ids) for r in found] == [
        ("1:C", 9000.0, ["c_in", "c_out"])
    ]
    assert found[0].metrics["in_usd"] == pytest.approx(10000)


def test_windows_stop_at_the_lookback_and_at_the_end_of_the_split(run):
    fan_out = scenario(
        "fan_out",
        "fan",
        {"direction": "out", "min_counterparties": 2},
        {"parameter": "min_counterparties", "grid": [2, 3]},
        lookback=2,
    )
    found = run(
        [
            tx("old", "05 10:00", A, B),  # outside the two-day window of 01-07
            tx("v1", "07 10:00", A, C),
            tx("v2", "07 11:00", A, D),
            tx("t1", "07 14:00", A, E),  # test: after validation ends at 12:00
        ],
        fan_out,
    )["fan_out"]
    found = by_subject(found)
    validation = found[("1:A", "validation", datetime(2030, 1, 7, 12))]
    test = found[("1:A", "test", datetime(2030, 1, 8))]
    assert (validation.score, validation.transaction_ids) == (2.0, ["v1", "v2"])
    assert (test.score, test.transaction_ids) == (3.0, ["t1", "v1", "v2"])
    assert validation.window_start == test.window_start == datetime(2030, 1, 6)
    # 01-05 alone has one counterparty; nothing new happens on 01-06 or 01-08.
    assert len(found) == 2


def test_alert_generation_reads_no_label():
    assert "is_laundering" not in rules.INPUT_COLUMNS
    tree = ast.parse(inspect.getsource(rules))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.ClassDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    words = {"is_laundering", "pattern_transactions", "laundering_patterns", "typology"}
    used = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        if id(node) not in docstrings
    } | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not {w for w in used if any(word in w for word in words)}


def test_prepared_rows_have_no_label_and_no_self_transfers(spark, silver_transactions):
    rows = silver_transactions(
        dict(transaction_id="t1", sender=A, receiver=B, laundering=True),
        dict(transaction_id="t2", sender=A, receiver=A),
    )
    prepared = rules.prepare(rows)
    assert "is_laundering" not in prepared.columns
    assert [r.transaction_id for r in prepared.collect()] == ["t1"]
