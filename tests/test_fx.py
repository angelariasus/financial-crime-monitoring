from datetime import date

import pytest

from fincrime import fx

DAY1, DAY2 = date(2030, 1, 1), date(2030, 1, 2)
# Euro pairs on day 1 only: 117.18 USD for 100 EUR, and a small, noisily rounded 1.20 USD for
# 1 EUR. Weighted by size, the rate is 118.38 / 101.
EURO_RATE = 118.38 / 101


@pytest.fixture
def transactions(silver_transactions):
    return silver_transactions(
        dict(
            transaction_id="t1",
            when="2030-01-01 09:00",
            paid=("117.18", "US Dollar"),
            received=("100.00", "Euro"),
        ),
        dict(
            transaction_id="t2",
            when="2030-01-01 10:00",
            paid=("1.00", "Euro"),
            received=("1.20", "US Dollar"),
        ),
        dict(transaction_id="t3", when="2030-01-02 09:00", paid=("50.00", "Euro")),
        dict(
            transaction_id="t4",
            when="2030-01-02 10:00",
            paid=("1000.00", "Yen"),
            received=("8.00", "Euro"),
        ),
        dict(transaction_id="t5", when="2030-01-02 11:00", paid=("10.00", "Ruble")),
    )


def rates_by_key(transactions):
    return {(r.currency, r.transaction_date): r for r in fx.usd_rates(transactions).collect()}


def test_daily_rate_is_the_amount_weighted_ratio_of_dollar_pairs(transactions):
    rates = rates_by_key(transactions)
    euro = rates[("Euro", DAY1)]
    assert euro.source == "daily"
    assert euro.pairs == 2
    assert euro.usd_per_unit == pytest.approx(EURO_RATE)
    assert rates[("US Dollar", DAY1)].usd_per_unit == 1.0
    assert rates[("US Dollar", DAY2)].source == "usd"


def test_a_day_without_dollar_pairs_falls_back_to_the_period_rate(transactions):
    euro = rates_by_key(transactions)[("Euro", DAY2)]
    assert euro.source == "period"
    assert euro.usd_per_unit == pytest.approx(EURO_RATE)


def test_a_currency_never_paired_with_dollars_is_triangulated(transactions):
    rates = rates_by_key(transactions)
    # 1000 Yen bought 8 Euro, and a Euro is worth EURO_RATE dollars.
    for day in (DAY1, DAY2):
        assert rates[("Yen", day)].source == "triangulated"
        assert rates[("Yen", day)].usd_per_unit == pytest.approx(8 * EURO_RATE / 1000)


def test_a_currency_with_no_path_to_dollars_has_no_rate(transactions):
    ruble = rates_by_key(transactions)[("Ruble", DAY2)]
    assert (ruble.source, ruble.usd_per_unit) == ("none", None)


def test_amount_usd_converts_the_amount_paid_at_its_days_rate(transactions):
    rates = fx.usd_rates(transactions)
    usd = {
        r.transaction_id: r.amount_usd for r in fx.with_amount_usd(transactions, rates).collect()
    }
    assert usd["t1"] == pytest.approx(117.18)
    assert usd["t2"] == pytest.approx(EURO_RATE)
    assert usd["t3"] == pytest.approx(50 * EURO_RATE)
    assert usd["t4"] == pytest.approx(8 * EURO_RATE)
    assert usd["t5"] is None
