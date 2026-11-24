from decimal import Decimal

import pytest
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from fincrime import transforms
from fincrime.schemas import TRANSACTIONS_BRONZE, TRANSACTIONS_RAW_COLUMNS

ROW = (
    "2030/01/01 00:05",
    "070",
    "10000A010",
    "0070",
    "10000A020",
    "100.00",
    "US Dollar",
    "100.00",
    "US Dollar",
    "ACH",
    "0",
)


def bronze(spark, *rows):
    return spark.createDataFrame(list(rows), schema=TRANSACTIONS_BRONZE)


def variant(**changes):
    values = dict(zip(TRANSACTIONS_RAW_COLUMNS, ROW, strict=True))
    values.update(changes)
    return tuple(values[c] for c in TRANSACTIONS_RAW_COLUMNS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("010", 10),
        ("0010", 10),
        ("10", 10),
        ("03208", 3208),
        ("331579", 331579),
        (" 0070 ", 70),
        ("000", 0),
        ("", None),
        ("12a", None),
        ("-12", None),
        ("1234567890", None),
        (None, None),
    ],
)
def test_bank_id_ignores_zero_padding_and_rejects_non_digits(spark, raw, expected):
    df = spark.createDataFrame([(raw,)], schema=StructType([StructField("b", StringType())]))
    assert df.select(transforms.bank_id(F.col("b")).alias("id")).first()["id"] == expected


def test_typed_transaction_has_sender_and_receiver_from_the_two_account_columns(spark):
    row = transforms.build_transactions(bronze(spark, ROW)).first()

    assert (row.sender_bank_id, row.sender_account) == (70, "10000A010")
    assert (row.receiver_bank_id, row.receiver_account) == (70, "10000A020")
    assert row.amount_paid == Decimal("100.000000")
    assert row.is_laundering is False
    assert str(row.timestamp) == "2030-01-01 00:05:00"
    assert str(row.transaction_date) == "2030-01-01"


def test_unparseable_values_become_nulls_for_the_checks_to_count(spark):
    bad = variant(timestamp="2030-01-01 00:05", amount_paid="1,000.00", is_laundering="yes")
    row = transforms.build_transactions(bronze(spark, bad)).first()
    assert row.timestamp is None
    assert row.amount_paid is None
    assert row.is_laundering is None


def ids(df):
    return sorted(r.transaction_id for r in df.select("transaction_id").collect())


def test_transaction_id_is_stable_across_row_order_and_partitioning(spark):
    rows = [variant(timestamp=f"2030/01/01 00:{m:02d}") for m in range(20)]
    first = transforms.with_transaction_id(bronze(spark, *rows))
    second = transforms.with_transaction_id(bronze(spark, *reversed(rows)).repartition(7))

    mapping_first = {r.timestamp: r.transaction_id for r in first.collect()}
    mapping_second = {r.timestamp: r.transaction_id for r in second.collect()}
    assert mapping_first == mapping_second
    assert len(set(mapping_first.values())) == 20
    assert all(len(i) == 24 for i in mapping_first.values())


def test_identical_rows_get_distinct_ids(spark):
    df = transforms.with_transaction_id(bronze(spark, ROW, ROW, ROW))
    assert len(set(ids(df))) == 3


def test_bank_padding_does_not_change_the_id(spark):
    padded = transforms.with_transaction_id(bronze(spark, ROW))
    other = transforms.with_transaction_id(bronze(spark, variant(from_bank="00070", to_bank="70")))
    assert ids(padded) == ids(other)


def test_any_published_field_changes_the_id(spark):
    base = ids(transforms.with_transaction_id(bronze(spark, ROW)))
    for column, value in (("amount_paid", "100.01"), ("payment_format", "Wire")):
        assert (
            ids(transforms.with_transaction_id(bronze(spark, variant(**{column: value})))) != base
        )


def test_laundering_copy_of_a_repeated_row_keeps_the_first_occurrence(spark):
    laundering = variant(is_laundering="1")
    alone = ids(transforms.with_transaction_id(bronze(spark, laundering)))
    together = transforms.with_transaction_id(bronze(spark, ROW, laundering))
    flagged = [r.transaction_id for r in together.collect() if r.is_laundering == "1"]
    assert flagged == alone


def pattern_bronze(spark, *rows):
    from fincrime.ingest import PATTERNS_BRONZE

    return spark.createDataFrame(list(rows), schema=PATTERNS_BRONZE)


def test_pattern_rows_get_the_id_of_the_matching_transaction(spark):
    laundering = variant(is_laundering="1")
    other = variant(is_laundering="1", amount_paid="5.00", amount_received="5.00")
    transactions = transforms.build_transactions(bronze(spark, ROW, laundering, laundering, other))
    patterns = transforms.build_laundering_patterns(
        pattern_bronze(
            spark,
            (1, "STACK", None, 1, *laundering),
            (1, "STACK", None, 2, *variant(is_laundering="1", from_bank="0000070")),
            (2, "CYCLE", "Max 2 hops", 1, *other),
        )
    )
    resolved = transforms.resolve_pattern_transactions(patterns, transactions)

    by_attempt = {(r.attempt_id, r.transaction_id) for r in resolved.collect()}
    laundering_ids = {r.transaction_id for r in transactions.where("is_laundering").collect()}
    assert resolved.count() == 3
    assert {i for _, i in by_attempt} == laundering_ids
    # The two identical listed transfers map to the two identical laundering rows.
    assert len({i for a, i in by_attempt if a == 1}) == 2


def test_banks_take_country_from_placeholder_names_only(spark):
    from fincrime.schemas import ACCOUNTS_BRONZE

    accounts = spark.createDataFrame(
        [
            ("Atlantis Bank #12", "70", "10000A010", "20000B010", "Corporation #101"),
            ("Atlantis Bank #12", "70", "10000A020", "20000B020", "Sole Proprietorship #102"),
            ("Crytpo Bank #3", "1234", "10000A030", "20000B030", "Individual #103"),
            ("Bank of Nowhere", "4321", "10000A040", "20000B020", "Sole Proprietorship #102"),
        ],
        schema=ACCOUNTS_BRONZE,
    )
    banks = {r.bank_id: r for r in transforms.build_banks(accounts).collect()}
    entities = {r.entity_id: r.entity_type for r in transforms.build_entities(accounts).collect()}

    assert set(banks) == {70, 1234, 4321}
    assert (banks[70].bank_country, banks[70].is_crypto_bank) == ("Atlantis", False)
    assert (banks[1234].bank_country, banks[1234].is_crypto_bank) == (None, True)
    assert (banks[4321].bank_country, banks[4321].is_crypto_bank) == (None, False)
    assert entities == {
        "20000B010": "Corporation",
        "20000B020": "Sole Proprietorship",
        "20000B030": "Individual",
    }
