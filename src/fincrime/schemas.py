"""Explicit schemas of the raw files and the silver tables; nothing is inferred."""

from pyspark.sql.types import StringType, StructField, StructType

# The published header of *_Trans.csv. Two columns share the name "Account": the first is the
# sender's account, the second the receiver's. Spark would read them as an ambiguous pair, so the
# header is checked against this exact list and the columns are then named by position.
TRANSACTIONS_HEADER = (
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
)
TRANSACTIONS_RAW_COLUMNS = (
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
)

ACCOUNTS_HEADER = ("Bank Name", "Bank ID", "Account Number", "Entity ID", "Entity Name")
ACCOUNTS_RAW_COLUMNS = ("bank_name", "bank_id", "account", "entity_id", "entity_name")

# Bronze keeps every field as the text that was published, so that a value which does not parse
# is counted by the quality checks instead of silently becoming null at read time.
TRANSACTIONS_BRONZE = StructType(
    [StructField(name, StringType(), nullable=True) for name in TRANSACTIONS_RAW_COLUMNS]
)
ACCOUNTS_BRONZE = StructType(
    [StructField(name, StringType(), nullable=True) for name in ACCOUNTS_RAW_COLUMNS]
)

TIMESTAMP_FORMAT = "yyyy/MM/dd HH:mm"
# Amounts carry two decimals, and six for Bitcoin. The largest in HI-Small is about 1.05e12,
# so 16 integer digits leave room for the larger simulations.
AMOUNT_PRECISION, AMOUNT_SCALE = 22, 6


class HeaderMismatchError(ValueError):
    """A raw file's header is not the one the schema was written for."""


def check_header(line: str, expected: tuple[str, ...], source: str) -> None:
    found = tuple(field.strip() for field in line.rstrip("\r\n").split(","))
    if found != expected:
        raise HeaderMismatchError(f"{source}: expected header {expected}, found {found}")
