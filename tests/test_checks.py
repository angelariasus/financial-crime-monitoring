from datetime import date, datetime
from decimal import Decimal

import pytest

from fincrime import checks

COLUMNS = (
    "transaction_id string, timestamp timestamp, sender_bank_id int, sender_account string, "
    "receiver_bank_id int, receiver_account string, amount_paid decimal(22,6), "
    "payment_currency string, amount_received decimal(22,6), receiving_currency string, "
    "payment_format string, is_laundering boolean, transaction_date date"
)


def transaction(tid, day=1, amount="10.00", laundering=False, receiver=("10000A020", 70)):
    stamp = datetime(2030, 1, day, 12, 0)
    return (
        tid,
        stamp,
        70,
        "10000A010",
        receiver[1],
        receiver[0],
        Decimal(amount),
        "Euro",
        Decimal(amount),
        "Euro",
        "ACH",
        laundering,
        date(2030, 1, day),
    )


@pytest.fixture
def accounts(spark):
    return spark.createDataFrame(
        [(70, "10000A010", "20000B010"), (70, "10000A020", "20000B020")],
        "bank_id int, account string, entity_id string",
    )


def test_row_counts_require_equal_layers():
    assert checks.row_counts("t", raw=3, bronze=3, silver=3).passed
    failed = checks.row_counts("t", raw=3, bronze=3, silver=2)
    assert (failed.passed, failed.status) == (False, "fail")


def test_no_nulls_names_the_columns_with_nulls(spark):
    df = spark.createDataFrame([(1, None), (None, None)], "a int, b string")
    result = checks.no_nulls("t", df, ("a", "b"))
    assert not result.passed
    assert result.value == {"a": 1, "b": 2}


def test_unique_key_counts_duplicate_keys(spark, accounts):
    assert checks.unique_key("accounts", accounts, ("bank_id", "account")).passed
    result = checks.unique_key("accounts", accounts, ("bank_id",))
    assert (result.passed, result.value) == (False, 1)


def test_positive_amounts_rejects_zero_and_negative(spark):
    df = spark.createDataFrame(
        [transaction("a"), transaction("b", amount="0"), transaction("c", amount="-1")], COLUMNS
    )
    result = checks.positive_amounts(df)
    assert (result.passed, result.value) == (False, 2)


def test_references_resolve_on_bank_and_account_together(spark, accounts):
    # Account 10000A020 exists, but at bank 70, not at bank 71.
    df = spark.createDataFrame(
        [transaction("a"), transaction("b", receiver=("10000A020", 71))], COLUMNS
    )
    result = checks.transactions_reference_accounts(df, accounts)
    assert not result.passed
    assert result.value == {"sender": 0, "receiver": 1}


def test_prevalence_warns_when_far_from_the_published_rate(spark):
    rows = [transaction(str(i), laundering=i < 2) for i in range(10)]
    df = spark.createDataFrame(rows, COLUMNS)
    close = checks.laundering_prevalence(df, documented_one_in=5)
    far = checks.laundering_prevalence(df, documented_one_in=50)
    assert (close.status, close.value["one_in"]) == ("ok", 5.0)
    assert far.status == "warn"
    assert far.severity == "info"


def test_documented_period_counts_rows_after_the_window(spark):
    rows = [transaction("a", day=1), transaction("b", day=3), transaction("c", 4, laundering=True)]
    result = checks.documented_period(spark.createDataFrame(rows, COLUMNS), documented_days=3)
    assert result.status == "warn"
    assert result.value["rows_after_window"] == 1
    assert result.value["laundering_after_window"] == 1
    assert result.value["window_end_exclusive"] == "2030-01-04"


def test_pattern_rows_labelled_licit_fail(spark):
    transactions = spark.createDataFrame(
        [transaction("a", laundering=True), transaction("b")], COLUMNS
    )
    resolved = spark.createDataFrame(
        [("a", 1, "STACK"), ("b", 1, "STACK")],
        "transaction_id string, attempt_id int, typology string",
    )
    result = checks.pattern_transactions_are_laundering(resolved, transactions)
    assert (result.passed, result.value) == (False, 1)


def test_report_fails_only_on_hard_checks(tmp_path):
    info = checks.CheckResult("i", "info", False, 1, "")
    hard = checks.CheckResult("h", "hard", True, 0, "")
    report = checks.QualityReport("HI-Small", [info, hard])
    assert report.passed
    report.checks.append(checks.CheckResult("h2", "hard", False, 3, ""))
    assert not report.passed
    report.write(tmp_path / "q" / "report.json")
    text = (tmp_path / "q" / "report.json").read_text(encoding="utf-8")
    assert '"status": "warn"' in text
    assert '"status": "fail"' in text


@pytest.mark.parametrize(
    ("content", "expected"),
    [(b"h\n1\n2\n", 2), (b"h\n1\n2", 2), (b"h\n", 0), (b"", 0)],
)
def test_count_raw_records(tmp_path, content, expected):
    path = tmp_path / "f.csv"
    path.write_bytes(content)
    assert checks.count_raw_records(path) == expected
