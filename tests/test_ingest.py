import pytest
from py4j.protocol import Py4JJavaError
from pyspark.errors import PySparkException

from fincrime.checks import run_checks
from fincrime.datasets import SILVER_TABLES
from fincrime.ingest import MissingRawFilesError, ingest
from fincrime.schemas import HeaderMismatchError


def silver(spark, paths, table):
    return spark.read.parquet(str(paths.silver(table)))


def test_ingest_writes_every_silver_table_from_the_raw_files(spark, make_dataset):
    paths = make_dataset()
    ingest(spark, paths)

    counts = {table: silver(spark, paths, table).count() for table in SILVER_TABLES}
    assert counts == {
        "transactions": 7,
        "accounts": 5,
        "banks": 4,
        "entities": 4,
        "laundering_patterns": 3,
        "pattern_transactions": 3,
    }
    transactions = silver(spark, paths, "transactions")
    assert transactions.select("transaction_id").distinct().count() == 7
    assert sorted(r.transaction_date.isoformat() for r in transactions.collect()) == [
        "2030-01-01",
        "2030-01-01",
        "2030-01-01",
        "2030-01-02",
        "2030-01-02",
        "2030-01-03",
        "2030-01-03",
    ]
    assert paths.silver("transactions").joinpath("transaction_date=2030-01-02").is_dir()


def test_the_two_account_columns_become_sender_and_receiver(spark, make_dataset):
    paths = make_dataset()
    ingest(spark, paths)

    bitcoin = silver(spark, paths, "transactions").where("payment_format = 'Bitcoin'").first()
    assert (bitcoin.sender_bank_id, bitcoin.sender_account) == (1234, "10000A030")
    assert (bitcoin.receiver_bank_id, bitcoin.receiver_account) == (4322, "10000A010")


def test_patterns_resolve_to_their_transactions_and_typologies(spark, make_dataset):
    paths = make_dataset()
    ingest(spark, paths)

    resolved = silver(spark, paths, "pattern_transactions")
    transactions = silver(spark, paths, "transactions")
    joined = resolved.join(transactions, "transaction_id").collect()
    assert sorted((r.typology, r.payment_format) for r in joined) == [
        ("FAN-OUT", "Bitcoin"),
        ("FAN-OUT", "Wire"),
        ("STACK", "ACH"),
    ]
    patterns = silver(spark, paths, "laundering_patterns").orderBy("attempt_id", "position")
    assert [(r.attempt_id, r.typology, r.detail, r.position) for r in patterns.collect()] == [
        (1, "FAN-OUT", "Max 2-degree Fan-Out", 1),
        (1, "FAN-OUT", "Max 2-degree Fan-Out", 2),
        (2, "STACK", None, 1),
    ]


def test_rerunning_overwrites_with_identical_output(spark, make_dataset):
    paths = make_dataset()
    ingest(spark, paths)
    first = sorted(silver(spark, paths, "transactions").collect())
    ingest(spark, paths)
    second = sorted(silver(spark, paths, "transactions").collect())
    assert first == second
    assert silver(spark, paths, "pattern_transactions").count() == 3


def test_header_must_match_the_published_one(spark, make_dataset, sample):
    renamed = sample.transactions_header.replace("Account,To Bank,Account", "Account,To Bank,Acct")
    paths = make_dataset(transactions_header=renamed)
    with pytest.raises(HeaderMismatchError, match=r"HI-Small_Trans\.csv"):
        ingest(spark, paths)


def test_a_row_with_missing_fields_fails_the_ingestion(spark, make_dataset, sample):
    paths = make_dataset(transactions=(*sample.transactions, "2030/01/04 10:00,070,10000A010"))
    # FAILFAST: the short row aborts the job instead of becoming a row padded with nulls.
    with pytest.raises((PySparkException, Py4JJavaError), match="MALFORMED_CSV_RECORD"):
        ingest(spark, paths)


def test_missing_raw_files_name_the_download_command(spark, make_dataset):
    paths = make_dataset()
    paths.patterns_txt.unlink()
    with pytest.raises(MissingRawFilesError, match="fincrime download --dataset HI-Small"):
        ingest(spark, paths)


def checks_by_name(report):
    return {c.name: c for c in report.checks}


def test_checks_pass_on_a_clean_dataset_and_measure_its_properties(spark, make_dataset):
    paths = make_dataset()
    ingest(spark, paths)
    report = run_checks(spark, paths)
    checks = checks_by_name(report)

    assert report.passed, [c.message for c in report.hard_failures]
    assert checks["row_count.transactions"].value == {"raw": 7, "bronze": 7, "silver": 7}
    assert checks["references.patterns_transactions"].value == {
        "pattern_rows": 3,
        "matched": 3,
        "unmatched": 0,
    }
    assert checks["patterns.laundering_coverage"].value["in_no_pattern"] == 1
    assert checks["duplicates.transaction_content"].value == 1
    assert checks["keys.account_number_shared"].value == 1
    assert checks["keys.bank_id_spellings"].value == {"spellings": 5, "banks": 4}
    assert checks["prevalence.laundering"].value["laundering"] == 4
    # Every made-up transaction falls inside a ten-day window.
    assert checks["period.documented_window"].status == "ok"

    report.write(paths.quality_report)
    assert '"passed": true' in paths.quality_report.read_text(encoding="utf-8")


def test_an_unknown_account_and_an_unlisted_pattern_row_fail_hard_checks(
    spark, make_dataset, sample
):
    stranger = "2030/01/03 14:00,070,10000A010,09999,10000A099,1.00,Euro,1.00,Euro,ACH,0"
    patterns = sample.patterns + (
        "\nBEGIN LAUNDERING ATTEMPT - CYCLE:  Max 1 hops\n"
        "2030/01/03 15:00,070,10000A010,070,10000A020,2.00,Euro,2.00,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
    )
    paths = make_dataset(transactions=(*sample.transactions, stranger), patterns=patterns)
    ingest(spark, paths)
    report = run_checks(spark, paths)

    failed = {c.name for c in report.hard_failures}
    assert failed == {"references.transactions_accounts", "references.patterns_transactions"}
    assert checks_by_name(report)["references.transactions_accounts"].value == {
        "sender": 0,
        "receiver": 1,
    }
