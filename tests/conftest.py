"""Shared fixtures: a local SparkSession and a tiny made-up dataset in the published format.

Every value below is invented (banks, accounts, entities, amounts, dates); only the layout of
the files follows the AMLworld release.
"""

from pathlib import Path

import pytest

from fincrime.datasets import DatasetPaths

TRANSACTIONS_HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
ACCOUNTS_HEADER = "Bank Name,Bank ID,Account Number,Entity ID,Entity Name"

# Bank 70 is written as 070 and 0070, bank 1234 as 01234 and (in the patterns) 001234. Account
# number 10000A010 exists at bank 70 and at bank 4322. Row 3 repeats row 1 field for field.
TRANSACTION_ROWS = (
    "2030/01/01 00:05,070,10000A010,0070,10000A020,100.00,US Dollar,100.00,US Dollar,ACH,0",
    "2030/01/01 01:00,01234,10000A030,04322,10000A010,0.250000,Bitcoin,0.250000,Bitcoin,Bitcoin,1",
    "2030/01/01 00:05,070,10000A010,0070,10000A020,100.00,US Dollar,100.00,US Dollar,ACH,0",
    "2030/01/02 09:30,04321,10000A040,070,10000A010,5000.00,Euro,5400.00,US Dollar,Wire,1",
    "2030/01/02 10:00,070,10000A010,070,10000A010,2500.00,US Dollar,2500.00,US Dollar,"
    "Reinvestment,0",
    "2030/01/03 12:00,0070,10000A020,04321,10000A040,75.10,Euro,75.10,Euro,Cheque,1",
    "2030/01/03 13:00,04321,10000A040,01234,10000A030,80.00,Euro,80.00,Euro,ACH,1",
)

ACCOUNT_ROWS = (
    "Atlantis Bank #12,70,10000A010,20000B010,Corporation #101",
    "Atlantis Bank #12,70,10000A020,20000B020,Sole Proprietorship #102",
    "Crytpo Bank #3,1234,10000A030,20000B030,Individual #103",
    "Bank of Nowhere,4321,10000A040,20000B020,Sole Proprietorship #102",
    "Bank of Nowhere,4322,10000A010,20000B040,Partnership #104",
)

PATTERNS_TEXT = """\
BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out
2030/01/01 01:00,001234,10000A030,04322,10000A010,0.250000,Bitcoin,0.250000,Bitcoin,Bitcoin,1
2030/01/02 09:30,04321,10000A040,070,10000A010,5000.00,Euro,5400.00,US Dollar,Wire,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - STACK
2030/01/03 13:00,04321,10000A040,01234,10000A030,80.00,Euro,80.00,Euro,ACH,1
END LAUNDERING ATTEMPT - STACK
"""


def write_dataset(
    data_dir: Path,
    *,
    dataset: str = "HI-Small",
    transactions: tuple[str, ...] = TRANSACTION_ROWS,
    accounts: tuple[str, ...] = ACCOUNT_ROWS,
    patterns: str = PATTERNS_TEXT,
    transactions_header: str = TRANSACTIONS_HEADER,
) -> DatasetPaths:
    paths = DatasetPaths(data_dir, dataset)
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.transactions_csv.write_text(
        "\n".join((transactions_header, *transactions)) + "\n", encoding="utf-8"
    )
    paths.accounts_csv.write_text("\n".join((ACCOUNTS_HEADER, *accounts)) + "\n", encoding="utf-8")
    paths.patterns_txt.write_text(patterns, encoding="utf-8")
    return paths


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("fincrime-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def sample():
    """The made-up rows, for tests that build variants of the dataset."""

    class Sample:
        transactions = TRANSACTION_ROWS
        accounts = ACCOUNT_ROWS
        patterns = PATTERNS_TEXT
        transactions_header = TRANSACTIONS_HEADER

    return Sample


@pytest.fixture
def make_dataset(tmp_path):
    def make(**overrides) -> DatasetPaths:
        return write_dataset(tmp_path / "data", **overrides)

    return make
