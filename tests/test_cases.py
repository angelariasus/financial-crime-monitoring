"""Alert cases on made-up rows: aggregation, triggers, labels and no later data in a case."""

import ast
import inspect
from datetime import date, datetime

import pandas as pd
import pytest
import yaml

from fincrime import cases
from fincrime.scenarios import DEFAULT_RULES_FILE, parse_rules
from fincrime.splits import SplitCutoffs
from tests.conftest import PATTERN_TRANSACTIONS_SCHEMA, SILVER_TRANSACTIONS_SCHEMA, silver_row

CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=datetime(2030, 1, 1),
    validation_start=datetime(2030, 1, 3, 12, 0),
    test_start=datetime(2030, 1, 5),
    test_end=datetime(2030, 1, 7),
    tail_end=datetime(2030, 1, 8),
    window_end=datetime(2030, 1, 7),
)
CANDIDATE_SCHEMA = (
    "split string, scenario_id string, alert_id string, account_key string,"
    " transaction_id string, window_start timestamp, window_end timestamp,"
    " alert_time timestamp, score double, metrics map<string,double>"
)
THRESHOLD = 0.5
HUB = (9, "HUB")


def stamp(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M")


def made_up_rows():
    """Accounts at bank 1 and a hub at bank 9; days 2030-01-03 (validation from noon) to
    2030-01-07 (tail)."""
    rows = [
        # train: context only
        silver_row("t00", "2030-01-02 10:00", (1, "A"), (1, "B")),
        # validation, 2030-01-03 afternoon
        silver_row("v01", "2030-01-03 13:00", (1, "A"), (1, "B"), ("900.00", "US Dollar")),
        silver_row("v02", "2030-01-03 14:00", (1, "C"), (1, "A"), ("50.00", "US Dollar")),
        silver_row("v03", "2030-01-03 15:00", (1, "A"), (1, "A"), ("10.00", "US Dollar")),
        silver_row(
            "v04", "2030-01-03 16:00", HUB, (1, "D"), ("70.00", "US Dollar"), laundering=True
        ),
        # validation, 2030-01-04
        silver_row("v05", "2030-01-04 09:00", (1, "B"), (1, "E"), laundering=True),
        silver_row("v06", "2030-01-04 10:00", (1, "E"), (1, "F")),
        silver_row("v07", "2030-01-04 11:00", (1, "G"), (1, "H")),
        # test
        silver_row("s01", "2030-01-05 09:00", (1, "A"), (1, "C"), laundering=True),
        silver_row("s02", "2030-01-06 09:00", (1, "D"), (1, "E")),
        # tail
        silver_row("x01", "2030-01-07 09:00", (1, "E"), (1, "A"), laundering=True),
    ]
    # The hub pays many accounts in train.
    rows += [silver_row(f"h{i:02d}", "2030-01-01 08:00", HUB, (2, f"P{i:02d}")) for i in range(40)]
    return rows


def made_up_candidates():
    return [
        # fan_in on B at 2030-01-04 (score 8: an alert), and a weaker one on E (below the line)
        (
            "validation",
            "fan_in",
            "c1",
            "1:B",
            None,
            stamp("2030-01-01 00:00"),
            stamp("2030-01-05 00:00"),
            stamp("2030-01-04 09:00"),
            8.0,
            {"counterparties": 8.0},
        ),
        (
            "validation",
            "fan_in",
            "c2",
            "1:E",
            None,
            stamp("2030-01-01 00:00"),
            stamp("2030-01-05 00:00"),
            stamp("2030-01-04 10:00"),
            4.0,
            {"counterparties": 4.0},
        ),
        # a transaction alert on v07 (G to H): both ends get it
        (
            "validation",
            "ach_new_payee",
            "c3",
            None,
            "v07",
            stamp("2030-01-04 11:00"),
            stamp("2030-01-04 11:01"),
            stamp("2030-01-04 11:00"),
            10_000.0,
            {"amount_usd": 10_000.0},
        ),
        # test: fan_in on D
        (
            "test",
            "fan_in",
            "c4",
            "1:D",
            None,
            stamp("2030-01-03 00:00"),
            stamp("2030-01-07 00:00"),
            stamp("2030-01-06 09:00"),
            20.0,
            {"counterparties": 20.0},
        ),
    ]


SCORES = {
    "t00": 0.1,
    "v01": 0.9,
    "v02": 0.2,
    "v03": 0.1,
    "v04": 0.3,
    "v05": 0.7,
    "v06": 0.1,
    "v07": 0.2,
    "s01": 0.8,
    "s02": 0.1,
    "x01": 0.9,
}


def made_up_rules():
    """The scenarios file, with a high-degree segment small enough for the made-up hub."""
    document = yaml.safe_load(DEFAULT_RULES_FILE.read_text(encoding="utf-8"))
    document["segments"]["high_degree"]["min_counterparties"] = 30
    return parse_rules(document)


def build(spark, rows, candidates, scores, screening=None):
    frame = spark.createDataFrame(list(rows), SILVER_TRANSACTIONS_SCHEMA)
    rates = spark.createDataFrame(
        [("US Dollar", d.date(), 1.0) for d in pd.date_range("2030-01-01", "2030-01-08")],
        "currency string, transaction_date date, usd_per_unit double",
    )
    prepared = cases.prepare(frame, rates)
    ruleset = made_up_rules()
    hubs = cases.rules.high_degree_accounts(
        cases.rules.prepare(frame, rates), CUTOFFS, ruleset.segments.high_degree.min_counterparties
    )
    built = cases.build_cases(
        prepared,
        CUTOFFS,
        candidates=spark.createDataFrame(candidates, CANDIDATE_SCHEMA),
        scores=spark.createDataFrame(
            list(scores.items()), "transaction_id string, score_model double"
        ),
        hubs=hubs,
        ruleset=ruleset,
        model_threshold=THRESHOLD,
        top_transactions=3,
        screening=screening,
    )
    return frame, prepared, hubs, built


@pytest.fixture(scope="module")
def made_up(spark):
    screening = spark.createDataFrame(
        [("1:H", 0.9, True, "SDN", 123, "A LISTED NAME", True)],
        "account_key string, screening_score double, screening_alert boolean,"
        " screening_list string, screening_uid long, screening_matched_name string,"
        " screening_screened boolean",
    )
    frame, prepared, hubs, built = build(
        spark, made_up_rows(), made_up_candidates(), SCORES, screening
    )
    table = built.toPandas().set_index(["split", "account_key", "review_day"]).sort_index()
    return {"frame": frame, "prepared": prepared, "hubs": hubs, "built": built, "table": table}


def case(table, split, account, day):
    return table.loc[(split, account, date.fromisoformat(day))]


def test_a_case_is_an_account_on_a_review_day_with_both_ends_of_its_transfers(made_up):
    t = made_up["table"]
    a = case(t, "validation", "1:A", "2030-01-03")
    # v01 sent, v02 received, v03 a self-transfer counted once.
    assert (a["transactions"], a["sent"], a["received"]) == (3, 2, 1)
    assert a["usd_sent"] == pytest.approx(910.0)
    assert a["usd_received"] == pytest.approx(50.0)
    assert a["counterparties"] == 3  # B, C and itself
    assert a["model_max"] == pytest.approx(0.9)
    assert a["model_flagged"] == 1
    assert a["trigger_model"] and not a["trigger_rules"]
    top = [x["transaction_id"] for x in a["model_top_transactions"]]
    assert top == ["v01", "v02", "v03"]
    assert a["model_top3_mean"] == pytest.approx((0.9 + 0.2 + 0.1) / 3)
    # B received v01 (0.9) the same day: its own case.
    b = case(t, "validation", "1:B", "2030-01-03")
    assert b["trigger_model"] and b["transactions"] == 1
    # The review time is the end of the day, or the split's end.
    assert a["review_time"] == datetime(2030, 1, 4)
    s = case(t, "test", "1:D", "2030-01-06")
    assert s["review_time"] == datetime(2030, 1, 7)


def test_high_degree_accounts_are_never_case_subjects(made_up):
    t = made_up["table"]
    assert "9:HUB" not in set(t.index.get_level_values("account_key"))
    assert made_up["hubs"].count() == 1


def test_rule_signals_strength_alerts_and_both_ends_of_transaction_alerts(made_up):
    t = made_up["table"]
    b = case(t, "validation", "1:B", "2030-01-04")
    # fan_in grid [3, 4, 5, 6, 8, ...] (12 values): a score of 8 passes 5 of them.
    assert b["rule_fan_in"] == pytest.approx(5 / 12)
    assert (b["rule_alerts"], b["rule_scenarios"], b["rule_severity"]) == (1, 1, 2)
    assert b["trigger_rules"]
    assert [h["alert_id"] for h in b["rule_hits"]] == ["c1"]
    # E's candidate is below the line: a signal, not a trigger; E is a case through v05 (0.7).
    e = case(t, "validation", "1:E", "2030-01-04")
    assert e["rule_fan_in"] == pytest.approx(2 / 12)
    assert e["rule_alerts"] == 0 and not e["trigger_rules"] and e["trigger_model"]
    for account in ("1:G", "1:H"):
        row = case(t, "validation", account, "2030-01-04")
        assert row["rule_alerts"] == 1 and row["rule_ach_new_payee"] > 0


def test_screening_hit_opens_one_case_on_the_first_active_day(made_up):
    t = made_up["table"]
    h = case(t, "validation", "1:H", "2030-01-04")
    assert h["screening_alert"] and h["trigger_screening"]
    assert h["screening_list"] == "SDN"
    assert not case(t, "validation", "1:A", "2030-01-03")["screening_screened"]


def test_untriggered_account_days_are_not_cases(made_up):
    t = made_up["table"]
    keys = set(t.index)
    # F received v06 (0.1) and has no alert: no case. C's case of 2030-01-03 (v02, 0.2) neither.
    assert ("validation", "1:F", date(2030, 1, 4)) not in keys
    assert ("validation", "1:C", date(2030, 1, 3)) not in keys
    # A train transaction is never a case.
    assert "train" not in set(t.index.get_level_values("split"))
    assert t["case_id"].is_unique


def test_labels_link_laundering_to_the_cases_of_both_ends(spark, made_up):
    patterns = spark.createDataFrame([("v05", 1, "FAN-OUT")], PATTERN_TRANSACTIONS_SCHEMA)
    tables = cases.case_labels(
        made_up["prepared"],
        made_up["frame"].select("transaction_id", "is_laundering"),
        patterns,
        CUTOFFS,
        made_up["built"],
        made_up["hubs"],
    )
    laundering = tables["laundering"].toPandas().set_index("transaction_id")
    assert set(laundering.index) == {"v04", "v05", "s01", "x01"}
    assert laundering.loc["v05", "typed"] and not laundering.loc["v04", "typed"]
    # v04 is from the hub to D: reachable through D, which has no case that day.
    assert laundering.loc["v04", "reachable"]
    links = tables["links"].toPandas()
    ids = made_up["built"].select("case_id", "account_key", "review_day").toPandas()
    linked = links.merge(ids, on="case_id")
    assert set(zip(linked["transaction_id"], linked["account_key"], strict=True)) == {
        ("v05", "1:B"),
        ("v05", "1:E"),
        ("s01", "1:A"),
        ("s01", "1:C"),
        ("x01", "1:A"),
        ("x01", "1:E"),
    }
    labelled = tables["cases"].toPandas().merge(ids, on="case_id")
    positive = labelled[labelled["is_laundering"]]
    assert len(positive) == 6
    attempts = tables["attempts"].toPandas()
    assert attempts[["transaction_id", "typology"]].values.tolist() == [["v05", "FAN-OUT"]]


def test_cases_before_a_day_ignore_every_later_row_candidate_and_score(spark, made_up):
    """Change everything from 2030-01-05 on: no case of an earlier review day moves."""
    cut = datetime(2030, 1, 5)
    rows = [r for r in made_up_rows() if r[1] < cut]
    rows += [
        silver_row("n01", "2030-01-05 08:00", (1, "A"), (1, "B"), ("99999.00", "US Dollar")),
        silver_row("n02", "2030-01-06 08:00", (1, "E"), (1, "G")),
        silver_row("n03", "2030-01-07 08:00", (1, "B"), (1, "A")),
    ]
    candidates = [c for c in made_up_candidates() if c[7] < cut]
    candidates.append(
        (
            "test",
            "fan_in",
            "c9",
            "1:A",
            None,
            stamp("2030-01-02 00:00"),
            stamp("2030-01-06 00:00"),
            stamp("2030-01-05 08:00"),
            40.0,
            {"counterparties": 40.0},
        )
    )
    scores = {k: v for k, v in SCORES.items() if not k.startswith(("s", "x"))}
    scores.update({"n01": 0.99, "n02": 0.99, "n03": 0.99})
    _, _, _, altered = build(spark, rows, candidates, scores)
    _, _, _, original = build(spark, made_up_rows(), made_up_candidates(), SCORES)

    def part(frame, later: bool):
        condition = frame["review_day"] >= cut.date()
        table = frame.where(condition if later else ~condition).toPandas()
        return table.sort_values("case_id").reset_index(drop=True)

    a, b = part(original, False), part(altered, False)
    assert len(a) > 5
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    # The later inputs did change the later cases, so the comparison is not vacuous.
    assert set(part(original, True)["case_id"]) != set(part(altered, True)["case_id"])


def test_case_code_names_no_label():
    """The case table is built without the label: the source reads it only in case_labels."""
    tree = ast.parse(inspect.getsource(cases))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "case_labels":
            source = ast.get_source_segment(inspect.getsource(cases), node) or ""
            body = "\n".join(
                line for line in source.splitlines() if not line.strip().startswith(('"', "#"))
            )
            if node.name in ("run_cases",):
                continue  # passes the label columns to case_labels only
            assert "is_laundering" not in body, node.name
            assert "typology" not in body, node.name
