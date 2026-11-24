from datetime import datetime, timedelta

import pytest
from pyspark.sql import functions as F

from fincrime import cli, splits
from fincrime.splits import MinuteCount, cutoffs_from_counts

START = datetime(2030, 1, 1)
WINDOW_END = datetime(2030, 1, 11)


def minutes(*counts, start=START, laundering=None):
    """One MinuteCount per value, a minute apart from ``start``."""
    flags = laundering or [0] * len(counts)
    return [
        MinuteCount(start + timedelta(minutes=i), n, flags[i], flags[i])
        for i, n in enumerate(counts)
    ]


def test_timestamp_cutoffs_split_60_20_20_by_transaction_count():
    cutoffs = cutoffs_from_counts(minutes(*[1] * 10), dataset="HI-Small", window_end=WINDOW_END)
    # Six rows before 00:06 and eight before 00:08.
    assert cutoffs.validation_start == START + timedelta(minutes=6)
    assert cutoffs.test_start == START + timedelta(minutes=8)
    assert cutoffs.test_end == START + timedelta(minutes=10)
    assert cutoffs.tail_end is None


def test_a_cutoff_lands_on_the_nearest_timestamp_when_minutes_are_uneven():
    # 100 rows: 50 at 00:00, then 1 per minute. 60 rows lie before 00:11, 80 before 00:31.
    counts = minutes(50, *[1] * 50)
    cutoffs = cutoffs_from_counts(counts, dataset="HI-Small", window_end=None)
    assert cutoffs.validation_start == START + timedelta(minutes=11)
    assert cutoffs.test_start == START + timedelta(minutes=31)


def with_tail():
    """1,000 rows in the documented period, 1 per minute, then 10 rows after it."""
    body = minutes(*[1] * 1000, laundering=[1 if i % 100 == 0 else 0 for i in range(1000)])
    tail = minutes(*[1] * 10, start=WINDOW_END + timedelta(hours=3), laundering=[1] * 10)
    return body + tail


@pytest.mark.parametrize("policy", ["separate", "drop"])
def test_the_tail_is_left_out_of_the_cutoffs_unless_kept_in_test(policy):
    counts = with_tail()
    cutoffs = cutoffs_from_counts(
        counts, dataset="HI-Small", window_end=WINDOW_END, tail_policy=policy
    )
    assert cutoffs.validation_start == START + timedelta(minutes=600)
    assert cutoffs.test_start == START + timedelta(minutes=800)
    assert cutoffs.test_end == WINDOW_END
    last = counts[-1].timestamp
    if policy == "separate":
        assert cutoffs.tail_end == last + timedelta(minutes=1)
        assert cutoffs.split_of(last) == "tail"
    else:
        assert cutoffs.tail_end is None
        assert cutoffs.split_of(last) is None


def test_keeping_the_tail_in_test_moves_the_cutoffs_and_raises_test_prevalence():
    counts = with_tail()
    kept = cutoffs_from_counts(
        counts, dataset="HI-Small", window_end=WINDOW_END, tail_policy="test"
    )
    apart = cutoffs_from_counts(counts, dataset="HI-Small", window_end=WINDOW_END)
    # 1,010 rows: 606 before validation and 808 before test.
    assert kept.validation_start == START + timedelta(minutes=606)
    assert kept.test_start == START + timedelta(minutes=808)
    assert kept.test_end == counts[-1].timestamp + timedelta(minutes=1)

    kept_test, apart_test = splits.tally(counts, kept)["test"], splits.tally(counts, apart)["test"]
    assert (apart_test["transactions"], apart_test["laundering"]) == (200, 2)
    assert (kept_test["transactions"], kept_test["laundering"]) == (202, 11)
    assert kept_test["prevalence"] > 5 * apart_test["prevalence"]
    assert splits.tally(counts, apart)["tail"]["laundering"] == 10


def test_dropped_tail_rows_are_tallied_as_excluded():
    tallied = splits.tally(
        with_tail(),
        cutoffs_from_counts(
            with_tail(), dataset="HI-Small", window_end=WINDOW_END, tail_policy="drop"
        ),
    )
    assert set(tallied) == {"train", "validation", "test", "excluded"}
    assert tallied["excluded"]["transactions"] == 10


def test_day_boundaries_pick_the_days_closest_to_the_fractions():
    # Day totals 3, 3, 2, 1, 1: days 1-2 are 60%, day 3 20%, days 4-5 20%.
    counts = [
        MinuteCount(START + timedelta(days=day, hours=hour), 1)
        for day, total in enumerate((3, 3, 2, 1, 1))
        for hour in range(total)
    ]
    cutoffs = cutoffs_from_counts(counts, dataset="HI-Small", window_end=None, boundary="day")
    assert cutoffs.validation_start == START + timedelta(days=2)
    assert cutoffs.test_start == START + timedelta(days=3)


def test_invalid_options_and_too_little_data_are_rejected():
    counts = minutes(1, 1, 1, 1)
    with pytest.raises(ValueError, match="tail policy"):
        cutoffs_from_counts(counts, dataset="HI-Small", window_end=None, tail_policy="keep")
    with pytest.raises(ValueError, match="fractions"):
        cutoffs_from_counts(counts, dataset="HI-Small", window_end=None, fractions=(0.5, 0.5))
    with pytest.raises(splits.SplitError):
        cutoffs_from_counts(minutes(1, 1), dataset="HI-Small", window_end=None)


def test_timestamps_reach_python_and_come_back_as_published_wall_clock_times(spark):
    # The cut-offs are computed in Python from collected timestamps and sent back as literals;
    # neither direction may shift them by the machine's time zone.
    stamp = spark.sql("SELECT to_timestamp('2030-01-11 00:00', 'yyyy-MM-dd HH:mm') AS t").first().t
    assert stamp == datetime(2030, 1, 11)
    assert splits.window_end_of("HI-Small", datetime(2030, 1, 1, 0, 5)) == stamp
    back = spark.range(1).select(F.date_format(F.lit(stamp), "yyyy-MM-dd HH:mm").alias("s"))
    assert back.first().s == "2030-01-11 00:00"


def test_cutoffs_survive_a_round_trip_through_json():
    cutoffs = cutoffs_from_counts(with_tail(), dataset="HI-Small", window_end=WINDOW_END)
    assert splits.SplitCutoffs.from_dict(cutoffs.to_dict()) == cutoffs


def test_the_cli_offers_the_same_split_options_as_the_module():
    assert cli.TAIL_POLICIES == splits.TAIL_POLICIES
    assert cli.BOUNDARIES == splits.BOUNDARIES
    assert (cli.TAIL_POLICIES[0], cli.BOUNDARIES[0]) == (
        splits.DEFAULT_TAIL_POLICY,
        splits.DEFAULT_BOUNDARY,
    )


# Units of evaluation -------------------------------------------------------------------------

CUTOFFS = splits.SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=datetime(2030, 1, 1),
    validation_start=datetime(2030, 1, 2),
    test_start=datetime(2030, 1, 3),
    test_end=datetime(2030, 1, 4),
    tail_end=datetime(2030, 1, 5),
    window_end=datetime(2030, 1, 4),
)


@pytest.fixture
def scored(silver_transactions):
    """Made-up transactions over four days with a detector's ``flagged`` column."""
    a, b, c = (1, "A"), (1, "B"), (2, "C")
    rows = silver_transactions(
        dict(transaction_id="t1", when="2030-01-01 10:00", sender=a, receiver=b, laundering=True),
        dict(transaction_id="t2", when="2030-01-01 11:00", sender=b, receiver=c),
        dict(transaction_id="t3", when="2030-01-02 10:00", sender=b, receiver=c, laundering=True),
        dict(transaction_id="t4", when="2030-01-02 11:00", sender=c, receiver=c),
        dict(transaction_id="t5", when="2030-01-03 10:00", sender=a, receiver=c, laundering=True),
        dict(transaction_id="t6", when="2030-01-04 10:00", sender=c, receiver=a, laundering=True),
    )
    return rows.withColumn("flagged", F.col("transaction_id").isin("t3", "t4"))


def test_split_column_matches_split_of(scored):
    rows = scored.withColumn("split", CUTOFFS.split_column()).collect()
    assert {r.transaction_id: r.split for r in rows} == {
        "t1": "train",
        "t2": "train",
        "t3": "validation",
        "t4": "validation",
        "t5": "test",
        "t6": "tail",
    }
    assert all(CUTOFFS.split_of(r.timestamp) == r.split for r in rows)


def test_transaction_labels(scored):
    labels = splits.transaction_labels(scored, CUTOFFS, flag="flagged").collect()
    assert sorted((r.split, r.transaction_id, r.is_laundering, r.flagged) for r in labels)[:2] == [
        ("tail", "t6", True, False),
        ("test", "t5", True, False),
    ]
    assert len(labels) == 6


def test_an_account_is_laundering_in_a_split_if_it_sent_or_received_laundering_there(scored):
    labels = {
        (r.split, r.account_key): r
        for r in splits.account_labels(scored, CUTOFFS, flag="flagged").collect()
    }
    # Train: A sent and B received t1; C only received the licit t2.
    assert labels[("train", "1:A")].is_laundering
    assert labels[("train", "1:B")].is_laundering
    assert not labels[("train", "2:C")].is_laundering
    # Validation: C received t3 (laundering, flagged) and paid itself in t4, counted once.
    c = labels[("validation", "2:C")]
    assert (c.is_laundering, c.transactions, c.laundering_transactions, c.flagged) == (
        True,
        2,
        1,
        True,
    )
    assert ("validation", "1:A") not in labels
    assert not labels[("test", "1:A")].flagged


def test_an_attempt_is_detected_in_a_split_when_one_of_its_transactions_there_is_flagged(
    scored, pattern_transactions
):
    patterns = pattern_transactions(("t1", 1, "STACK"), ("t3", 1, "STACK"), ("t5", 2, "CYCLE"))
    labels = {
        (r.split, r.attempt_id): r
        for r in splits.attempt_labels(scored, patterns, CUTOFFS, flag="flagged").collect()
    }
    assert set(labels) == {("train", 1), ("validation", 1), ("test", 2)}
    assert (labels[("train", 1)].detected, labels[("validation", 1)].detected) == (False, True)
    assert labels[("train", 1)].splits == 2
    assert (labels[("test", 2)].typology, labels[("test", 2)].splits) == ("CYCLE", 1)


def test_split_summary_reports_prevalence_and_typology_mix(scored, pattern_transactions):
    patterns = pattern_transactions(("t1", 1, "STACK"), ("t3", 1, "STACK"), ("t5", 2, "CYCLE"))
    summary = {s["split"]: s for s in splits.summarize_splits(scored, patterns, CUTOFFS)}
    assert list(summary) == ["train", "validation", "test", "tail"]
    train = summary["train"]
    assert (train["transactions"], train["laundering"], train["prevalence"]) == (2, 1, 0.5)
    assert (train["typed_laundering"], train["untyped_laundering"]) == (1, 0)
    assert (train["accounts"], train["laundering_accounts"]) == (3, 2)
    assert train["attempts_by_typology"] == {"STACK": 1}
    assert train["attempts_also_in_another_split"] == 1
    assert summary["test"]["attempts_by_typology"] == {"CYCLE": 1}
    assert summary["tail"]["untyped_laundering"] == 1
