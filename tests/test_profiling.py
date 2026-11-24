import json
from datetime import date

import pytest
from pyspark.sql import functions as F

from fincrime import fx, profiling

WINDOW_END = date(2030, 1, 11)


@pytest.fixture
def banks(spark):
    return spark.createDataFrame(
        [
            (1, "Atlantis Bank #1", "Atlantis", False),
            (2, "Utopia Bank #2", "Utopia", False),
            (3, "Crytpo Bank #3", None, True),
        ],
        "bank_id int, bank_name string, bank_country string, is_crypto_bank boolean",
    )


@pytest.fixture
def hand_built(silver_transactions, pattern_transactions, banks):
    """A fan-out and a cycle, one untyped laundering transfer and two licit ones.

    Fan-out (attempt 1): A at bank 1 pays B (bank 2), C (bank 1) and D (crypto bank 3) over
    5.5 hours, in dollars. Cycle (attempt 2): X (bank 1) pays Y (bank 2) in euros, Y pays Z (bank
    2) in euros, Z pays X back in dollars, over 2 hours. A licit transfer fixes the euro at 1.2
    dollars.
    """
    a, b, c, d = (1, "A"), (2, "B"), (1, "C"), (3, "D")
    x, y, z = (1, "X"), (2, "Y"), (2, "Z")
    transactions = silver_transactions(
        dict(transaction_id="f1", when="2030-01-02 10:00", sender=a, receiver=b,
             paid=("1000.00", "US Dollar"), laundering=True),
        dict(transaction_id="f2", when="2030-01-02 12:00", sender=a, receiver=c,
             paid=("2000.00", "US Dollar"), laundering=True),
        dict(transaction_id="f3", when="2030-01-02 15:30", sender=a, receiver=d,
             paid=("3000.00", "US Dollar"), payment_format="Bitcoin", laundering=True),
        dict(transaction_id="c1", when="2030-01-03 09:00", sender=x, receiver=y,
             paid=("100.00", "Euro"), laundering=True),
        dict(transaction_id="c2", when="2030-01-03 10:00", sender=y, receiver=z,
             paid=("90.00", "Euro"), laundering=True),
        dict(transaction_id="c3", when="2030-01-03 11:00", sender=z, receiver=x,
             paid=("100.00", "US Dollar"), laundering=True),
        dict(transaction_id="u1", when="2030-01-04 08:00", sender=b, receiver=c,
             paid=("5.00", "US Dollar"), laundering=True),
        dict(transaction_id="l1", when="2030-01-01 08:00", sender=c, receiver=c,
             paid=("120.00", "US Dollar"), received=("100.00", "Euro")),
        dict(transaction_id="l2", when="2030-01-12 08:00", sender=b, receiver=a,
             paid=("50000.00", "US Dollar"), payment_format="Wire"),
    )  # fmt: skip
    patterns = pattern_transactions(
        ("f1", 1, "FAN-OUT"),
        ("f2", 1, "FAN-OUT"),
        ("f3", 1, "FAN-OUT"),
        ("c1", 2, "CYCLE"),
        ("c2", 2, "CYCLE"),
        ("c3", 2, "CYCLE"),
    )
    rates = fx.usd_rates(transactions)
    enriched = profiling.enrich(transactions, banks, patterns, rates, WINDOW_END)
    return enriched, patterns


def test_enrich_labels_transactions_and_prices_them_in_dollars(hand_built):
    rows = {r.transaction_id: r for r in hand_built[0].collect()}
    assert {k: r.label for k, r in rows.items()} == {
        "f1": "typed", "f2": "typed", "f3": "typed", "c1": "typed", "c2": "typed",
        "c3": "typed", "u1": "untyped", "l1": "licit", "l2": "licit",
    }  # fmt: skip
    assert rows["c1"].amount_usd == pytest.approx(120.0)
    assert (rows["l1"].is_self, rows["l1"].cross_currency) == (True, True)
    assert (rows["f3"].receiver_group, rows["f3"].crypto_involved) == ("Crypto", True)
    assert (rows["f1"].sender_group, rows["f1"].same_bank) == ("Atlantis", False)
    assert not rows["l2"].in_window


def test_attempts_measure_size_accounts_banks_and_time(hand_built):
    enriched, patterns = hand_built
    attempts = {
        r.attempt_id: r for r in profiling.attempts(enriched, patterns, WINDOW_END).collect()
    }
    fan_out, cycle = attempts[1], attempts[2]
    assert (fan_out.typology, fan_out.transactions, fan_out.accounts, fan_out.banks) == (
        "FAN-OUT", 3, 4, 3,
    )  # fmt: skip
    assert fan_out.duration_hours == pytest.approx(5.5)
    assert fan_out.amount_usd == pytest.approx(6000.0)
    assert fan_out.cross_bank_share == pytest.approx(2 / 3)
    assert (fan_out.payment_formats, fan_out.currencies) == (2, 1)
    assert (cycle.accounts, cycle.banks, cycle.currencies) == (3, 2, 2)
    assert cycle.duration_hours == pytest.approx(2.0)
    assert cycle.amount_usd == pytest.approx(120 + 108 + 100)
    assert not cycle.ends_after_window


def test_typology_profile_summarises_attempts_and_hops(hand_built):
    enriched, patterns = hand_built
    attempt_table = profiling.attempts(enriched, patterns, WINDOW_END)
    rows = {
        r.typology: r for r in profiling.typologies(enriched, patterns, attempt_table).collect()
    }
    assert set(rows) == {"CYCLE", "FAN-OUT"}
    fan_out = rows["FAN-OUT"]
    assert (fan_out.attempts, fan_out.transactions, fan_out.transactions_per_attempt_max) == (
        1,
        3,
        3,
    )
    assert fan_out.cross_bank_hop_share == pytest.approx(2 / 3)
    assert fan_out.crypto_share == pytest.approx(1 / 3)
    assert fan_out.usd_p10_p50_p90[1] == pytest.approx(2000.0)
    # The cycle changes currency between hops, never within one.
    assert rows["CYCLE"].cross_currency_share == 0
    assert rows["CYCLE"].multi_currency_attempt_share == 1

    formats = profiling.typology_payment_format(enriched, patterns).collect()
    assert sorted((r.typology, r.payment_format, r.transactions) for r in formats) == [
        ("CYCLE", "ACH", 3),
        ("FAN-OUT", "ACH", 2),
        ("FAN-OUT", "Bitcoin", 1),
    ]


def test_label_kinds_compare_licit_typed_and_untyped(hand_built):
    rows = {r.label: r for r in profiling.label_kinds(hand_built[0]).collect()}
    assert {k: r.transactions for k, r in rows.items()} == {"licit": 2, "typed": 6, "untyped": 1}
    assert rows["licit"].self_share == 0.5
    assert rows["licit"].in_window_share == 0.5


@pytest.mark.parametrize(
    ("usd", "band"),
    [(0.5, "< 10"), (9.99, "< 10"), (10.0, "10-100"), (2500.0, "1K-10K"), (3e9, ">= 10M")],
)
def test_amount_bands_are_decades_of_dollars(spark, usd, band):
    df = spark.createDataFrame([(usd,)], "amount_usd double")
    index = df.select(profiling.amount_band_index(F.col("amount_usd")).alias("i")).first().i
    assert profiling.AMOUNT_BANDS[index] == band


def test_entity_size_bands(spark):
    stats = spark.createDataFrame(
        [("e1", "Corporation", 1, 0, 0, 0), ("e2", "Corporation", 4, 0, 0, 0),
         ("e3", "Country", 1500, 9, 9, 1)],
        "entity_id string, entity_type string, accounts long, sent long, received long, "
        "laundering_accounts long",
    )  # fmt: skip
    rows = profiling.entity_size(stats).collect()
    assert [(r.entity_type, r.accounts_band, r.entities) for r in rows] == [
        ("Corporation", "1", 1),
        ("Corporation", "3-5", 1),
        ("Country", ">= 1000", 1),
    ]


def test_profile_job_writes_every_table_and_the_summary(profiled_dataset):
    paths = profiled_dataset
    for table in profiling.PROFILE_TABLES:
        assert paths.profile_table(table).is_dir(), table
    summary = json.loads(paths.profile_summary.read_text(encoding="utf-8"))
    assert (summary["transactions"], summary["laundering"]) == (7, 4)
    assert (summary["typed_laundering"], summary["untyped_laundering"]) == (3, 1)
    assert summary["attempts"]["by_typology"] == {"FAN-OUT": 1, "STACK": 1}
    assert summary["period"]["tail_transactions"] == 0
    graph = summary["graph"]
    # Five accounts, all linked: one component.
    assert (graph["active_accounts"], graph["components"], graph["largest_component"]) == (5, 1, 5)
    assert summary["self_transfers"]["transactions"] == 1
    # The made-up Bitcoin transfer has no path to dollars.
    assert summary["fx"]["unpriced_transactions"] == 1
