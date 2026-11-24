"""Bronze to silver: typing, naming and keys of the AMLworld tables.

Keys used everywhere downstream:

* ``bank_id`` (int). The transactions file writes bank identifiers zero-padded, and not always
  to the same width (``033389`` and ``0033389`` are both bank 33389); the accounts file writes
  them unpadded (``331579``). Every padding of a bank resolves to one account-file bank once read
  as a number, so the integer is the join key.
* ``(bank_id, account)``. An account number alone is not unique: the same number exists at
  different banks, in the accounts file and in the transactions. An account is identified by
  its bank and its number together.
* ``account_key``: the same pair as one string, ``<bank_id>:<account>`` (``70:10000A010``), for
  where a single column is needed, above all as the node of the transaction graph. It is built
  only by ``account_key`` and ``party_key``.
* ``transaction_id`` (see ``with_transaction_id``).
"""

from typing import Literal

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType

from fincrime.schemas import AMOUNT_PRECISION, AMOUNT_SCALE, TIMESTAMP_FORMAT

_SEPARATOR = "\x1f"  # ASCII unit separator: cannot occur in the published fields
_ID_HEX_CHARS = 24  # 96 bits: collisions are negligible even at 180 M rows (and are checked)

# Spellings of the crypto-exchange "country" used in bank names; the data spell it "Crytpo".
_CRYPTO_PREFIXES = ("Crypto", "Crytpo")


def bank_id(raw: Column) -> Column:
    """Read a zero-padded or unpadded bank identifier as an integer; anything else is null."""
    trimmed = F.trim(raw)
    return F.when(trimmed.rlike(r"^[0-9]{1,9}$"), trimmed.try_cast("int"))


def account_key(bank: Column, account: Column) -> Column:
    """The single-column key of an account: ``<bank_id>:<account>``, the bank id unpadded.

    Account numbers contain only letters and digits, so the colon cannot be ambiguous; the bank
    id is the integer, so every padding of a bank gives the same key.
    """
    return F.concat_ws(":", bank.cast("int").cast("string"), account)


def party_key(side: Literal["sender", "receiver"]) -> Column:
    """``account_key`` of a silver transaction's sender or receiver."""
    return account_key(F.col(f"{side}_bank_id"), F.col(f"{side}_account"))


def amount(raw: Column) -> Column:
    return F.trim(raw).try_cast(DecimalType(AMOUNT_PRECISION, AMOUNT_SCALE))


def laundering_flag(raw: Column) -> Column:
    trimmed = F.trim(raw)
    return F.when(trimmed == "1", F.lit(True)).when(trimmed == "0", F.lit(False))


def _identity_fields(df: DataFrame) -> list[Column]:
    """The fields that say what happened, in a canonical text form.

    The label is left out: it is an annotation of the transaction, not part of it. Bank ids are
    written without padding so that the same transfer has the same identity wherever it is
    listed; every other field is the published text.
    """
    return [
        F.trim(df["timestamp"]),
        F.coalesce(bank_id(df["from_bank"]).cast("string"), F.trim(df["from_bank"])),
        F.trim(df["from_account"]),
        F.coalesce(bank_id(df["to_bank"]).cast("string"), F.trim(df["to_bank"])),
        F.trim(df["to_account"]),
        F.trim(df["amount_received"]),
        F.trim(df["receiving_currency"]),
        F.trim(df["amount_paid"]),
        F.trim(df["payment_currency"]),
        F.trim(df["payment_format"]),
    ]


def with_transaction_id(df: DataFrame, *order: Column) -> DataFrame:
    """Add ``transaction_id`` to raw transaction records (bronze columns, as text).

    The raw file has no identifier, and a row number would change with the file's order or the
    way Spark splits it. The id is therefore derived from the content: a SHA-256 of the identity
    fields plus an occurrence number that tells apart rows with identical content (the data
    contain a few). Occurrences are numbered laundering rows first, then by ``order``, so
    re-running the ingestion on the same file gives every transaction the same id.

    Applied to the rows of the patterns file with the same rule, a listed transaction gets the
    id of the matching row in the transactions file; listing two identical laundering transfers
    maps them to two distinct transactions.
    """
    content = F.sha2(F.concat_ws(_SEPARATOR, *_identity_fields(df)), 256)
    ranked = df.withColumn("_content", content).withColumn(
        "_occurrence",
        F.row_number().over(
            Window.partitionBy("_content").orderBy(
                laundering_flag(df["is_laundering"]).desc_nulls_last(), *order
            )
        )
        - 1,
    )
    transaction_id = F.substring(
        F.sha2(
            F.concat_ws(_SEPARATOR, F.col("_content"), F.col("_occurrence").cast("string")), 256
        ),
        1,
        _ID_HEX_CHARS,
    )
    return ranked.withColumn("transaction_id", transaction_id).drop("_content", "_occurrence")


def typed_transaction_columns(df: DataFrame) -> list[Column]:
    """The silver transaction fields typed from the bronze text columns."""
    return [
        F.try_to_timestamp(F.trim(df["timestamp"]), F.lit(TIMESTAMP_FORMAT)).alias("timestamp"),
        bank_id(df["from_bank"]).alias("sender_bank_id"),
        F.trim(df["from_account"]).alias("sender_account"),
        bank_id(df["to_bank"]).alias("receiver_bank_id"),
        F.trim(df["to_account"]).alias("receiver_account"),
        amount(df["amount_paid"]).alias("amount_paid"),
        F.trim(df["payment_currency"]).alias("payment_currency"),
        amount(df["amount_received"]).alias("amount_received"),
        F.trim(df["receiving_currency"]).alias("receiving_currency"),
        F.trim(df["payment_format"]).alias("payment_format"),
        laundering_flag(df["is_laundering"]).alias("is_laundering"),
    ]


def build_transactions(bronze: DataFrame) -> DataFrame:
    """Silver transactions: one row per raw row, typed, with its id and date."""
    with_id = with_transaction_id(bronze)
    return with_id.select("transaction_id", *typed_transaction_columns(with_id)).withColumn(
        "transaction_date", F.to_date("timestamp")
    )


def build_accounts(bronze: DataFrame) -> DataFrame:
    return bronze.select(
        bank_id(bronze["bank_id"]).alias("bank_id"),
        F.trim(bronze["account"]).alias("account"),
        F.trim(bronze["entity_id"]).alias("entity_id"),
    )


def build_banks(bronze: DataFrame) -> DataFrame:
    """One row per bank of the accounts file, with the country its placeholder name gives.

    Most banks are named ``<Country> Bank #<n>``; some carry ordinary bank names (``Bank of
    ...``), shared by several bank ids, and those have no country. Crypto exchanges are named as
    if ``Crytpo`` were a country: they get no country and ``is_crypto_bank``.
    """
    prefix = F.regexp_extract(F.col("bank_name"), r"^(.+) Bank #[0-9]+$", 1)
    is_crypto = prefix.isin(*_CRYPTO_PREFIXES)
    return (
        bronze.select(
            bank_id(bronze["bank_id"]).alias("bank_id"),
            F.trim(bronze["bank_name"]).alias("bank_name"),
        )
        .distinct()
        .withColumn("bank_country", F.when((prefix != "") & ~is_crypto, prefix))
        .withColumn("is_crypto_bank", is_crypto)
    )


def build_entities(bronze: DataFrame) -> DataFrame:
    """One row per entity, with the type its placeholder name gives (``Corporation #33520``)."""
    entity_type = F.regexp_extract(F.col("entity_name"), r"^(.+?) #[0-9]+$", 1)
    return (
        bronze.select(
            F.trim(bronze["entity_id"]).alias("entity_id"),
            F.trim(bronze["entity_name"]).alias("entity_name"),
        )
        .distinct()
        .withColumn("entity_type", F.when(entity_type != "", entity_type))
    )


def build_laundering_patterns(bronze: DataFrame) -> DataFrame:
    """Silver pattern rows: attempt, typology and the typed transaction with its id."""
    with_id = with_transaction_id(bronze, F.col("attempt_id"), F.col("position"))
    return with_id.select(
        "attempt_id",
        "typology",
        "detail",
        "position",
        "transaction_id",
        *typed_transaction_columns(with_id),
    )


def resolve_pattern_transactions(patterns: DataFrame, transactions: DataFrame) -> DataFrame:
    """Map every transaction listed in a pattern to its attempt and typology.

    Only rows whose id exists in ``transactions`` are kept; the quality checks count the rest.
    """
    ids = transactions.select("transaction_id")
    return patterns.select("transaction_id", "attempt_id", "typology").join(
        ids, on="transaction_id", how="left_semi"
    )
