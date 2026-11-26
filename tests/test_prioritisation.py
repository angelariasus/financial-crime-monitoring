"""Prioritisation on made-up cases: capacity, metrics, the combiner, the queue and its reasons."""

import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from fincrime import prioritisation, queue_settings, reasons
from fincrime.datasets import DatasetPaths
from fincrime.prioritisation import (
    SplitData,
    SplitLabels,
    capacity_per_point,
    fit_combiner,
    fit_logistic,
    outcome,
    rank_within_day,
    reviewed_mask,
)
from fincrime.queue_settings import SettingsError, load_settings
from fincrime.scenarios import load_rules

# Settings ------------------------------------------------------------------------------------


def settings_document(**changes):
    document = yaml.safe_load(queue_settings.DEFAULT_SETTINGS_FILE.read_text(encoding="utf-8"))
    for key, value in changes.items():
        document[key] = value
    return document


def test_the_settings_file_is_valid():
    settings = load_settings()
    assert settings.queue_strategy in {s.id for s in settings.strategies}
    assert settings.capacity.cases_per_day in settings.capacity.grid


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"capacity": {"cases_per_day": 7}}, "not one of the grid"),
        ({"queue_strategy": "combined_gnn"}, "ablation"),
        ({"queue_strategy": "nobody"}, "not a strategy"),
        (
            {
                "strategies": [
                    {
                        "id": "both",
                        "description": "x",
                        "triggers": ["rules"],
                        "features": ["rules"],
                        "score": "random",
                    }
                ],
                "queue_strategy": "both",
            },
            "either features or score",
        ),
    ],
)
def test_invalid_settings_are_rejected_with_the_field(tmp_path, change, message):
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings_document(**change)), encoding="utf-8")
    with pytest.raises(SettingsError, match=message):
        load_settings(path)


def test_minutes_per_case_are_capped():
    minutes = load_settings().capacity.minutes
    assert minutes.of(0) == minutes.base
    assert minutes.of(10) == pytest.approx(minutes.base + 10 * minutes.per_transaction)
    assert minutes.of(10_000) == minutes.max


# Capacity ------------------------------------------------------------------------------------


def test_capacity_is_proportional_to_the_hours_of_a_review_point():
    assert capacity_per_point(100, [24, 10, 2.5, 0]).tolist() == [100, 42, 11, 0]


def test_cases_are_ranked_within_their_day_with_ties_by_row_order():
    day = np.array([0, 0, 0, 1, 1, 0])
    score = np.array([0.5, 0.9, 0.5, 0.1, 0.3, 0.2])
    mask = np.array([True, True, True, True, True, False])
    assert rank_within_day(day, score, mask).tolist() == [1, 0, 2, 1, 0, -1]
    reviewed = reviewed_mask(rank_within_day(day, score, mask), day, np.array([2, 1]))
    assert reviewed.tolist() == [True, True, False, False, True, False]


def hand_example() -> SplitData:
    """Two days, five cases; three laundering transactions, two attempts and one untyped.

    case:      c0      c1      c2      c3      c4
    day:       0       0       0       1       1
    account:   A       B       C       A       D
    holds:     t0, t1  t1      -       t2      -
    minutes:   30      60      15      45      15
    t0 (100 USD, attempt 0, FAN-OUT), t1 (300 USD, attempt 1, CYCLE), t2 (600 USD, untyped).
    t1 runs from A to B, so it is in c0 and c1.
    """
    cases = pd.DataFrame({"case_id": [f"c{i}" for i in range(5)]})
    laundering = pd.DataFrame(
        {
            "transaction_id": ["t0", "t1", "t2"],
            "sender_key": ["A", "A", "A"],
            "receiver_key": ["X", "B", "Y"],
            "amount_usd": [100.0, 300.0, 600.0],
            "typed": [True, True, False],
        }
    )
    labels = SplitLabels(
        case_label=np.array([True, True, False, True, False]),
        laundering=laundering,
        link_case=np.array([0, 0, 1, 3]),
        link_tx=np.array([0, 1, 1, 2]),
        attempt_tx=np.array([0, 1]),
        attempt_id=np.array([0, 1]),
        attempt_typology=["FAN-OUT", "CYCLE"],
    )
    return SplitData(
        split="test",
        cases=cases,
        day=np.array([0, 0, 0, 1, 1]),
        hours=[24.0, 24.0],
        minutes=np.array([30.0, 60.0, 15.0, 45.0, 15.0]),
        account=np.array([0, 1, 2, 0, 3]),
        labels=labels,
    )


def test_capacity_metrics_on_a_hand_computed_example():
    data = hand_example()
    # Review c1 and c4: t1 is reached (through B), nothing else.
    result = outcome(data, np.array([False, True, False, False, True]))
    assert result["reviewed"] == 2
    assert result["laundering_cases"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["laundering_transactions"] == 1
    assert result["recall_transactions"] == pytest.approx(1 / 3)
    assert result["laundering_usd"] == pytest.approx(300.0)
    assert result["recall_usd"] == pytest.approx(0.3)
    # Laundering accounts: A, X, B, Y (the ends); B is reached.
    assert result["accounts_reached"] == 1
    assert result["recall_accounts"] == pytest.approx(1 / 4)
    assert result["recall_attempts"] == pytest.approx(0.5)
    assert result["typology_recall"]["CYCLE"] == 1.0
    assert result["typology_recall"]["FAN-OUT"] == 0.0
    assert result["typology_recall"]["STACK"] is None
    assert result["recall_untyped"] == 0.0
    assert result["hours"] == pytest.approx(75 / 60)
    assert result["transactions_per_hour"] == pytest.approx(1 / (75 / 60))
    assert result["usd_per_hour"] == pytest.approx(300 / (75 / 60))
    # Review c0 and c3: every transaction, both attempts, account A only (counted once).
    result = outcome(data, np.array([True, False, False, True, False]))
    assert result["recall_transactions"] == 1.0
    assert result["recall_untyped"] == 1.0
    assert result["recall_attempts"] == 1.0
    assert result["accounts_reached"] == 1
    assert result["laundering_cases_per_hour"] == pytest.approx(2 / (75 / 60))


def test_capacity_curve_ranks_per_day_and_has_a_ceiling():
    data = hand_example()
    settings = queue_settings.Settings.model_validate(
        settings_document(capacity={"cases_per_day": 1, "grid": [1, 2]})
    )
    universe = np.ones(5, dtype=bool)
    score = np.array([0.9, 0.1, 0.5, 0.2, 0.8])
    curve = prioritisation.capacity_curve(data, [score], universe, settings)
    one, two = curve["capacity"]
    # One a day: c0 and c4. Two a day: c0, c2, c4 and c3.
    assert one["reviewed"] == 2 and one["recall_transactions"] == pytest.approx(2 / 3)
    assert two["reviewed"] == 4 and two["recall_transactions"] == 1.0
    assert curve["ceiling"]["reviewed"] == 5
    # Random order averaged over repeats lies between the extremes.
    rng = np.random.default_rng(0)
    random = prioritisation.capacity_curve(
        data, [rng.random(5) for _ in range(50)], universe, settings
    )
    assert 0 < random["capacity"][0]["recall_transactions"] < 1


def test_dollar_concentration_of_a_split():
    amounts = pd.Series([1.0] * 198 + [100.0, 700.0])
    share = prioritisation.usd_concentration(amounts)
    assert share["top_1"] == pytest.approx(700 / 998)
    assert share["top_10"] == pytest.approx(808 / 998)
    assert share["top_1_percent"] == pytest.approx(800 / 998)
    assert prioritisation.usd_concentration(pd.Series([], dtype=float))["top_1"] is None


# The combiner --------------------------------------------------------------------------------


def test_logistic_fit_reaches_the_penalised_optimum():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 3))
    y = (X @ np.array([2.0, -1.0, 0.0]) + rng.normal(size=400) > 1).astype(int)
    l2 = 0.01
    w, b = fit_logistic(X, y, l2)
    p = 1 / (1 + np.exp(-(X @ w + b)))
    gradient = np.r_[np.mean(p - y), X.T @ (p - y) / len(y) + l2 * w]
    assert np.abs(gradient).max() < 1e-6
    assert w[0] > 0 > w[1]


def test_combiner_is_fitted_on_its_days_and_picks_a_penalty():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 2))
    y = (X[:, 0] + 0.5 * rng.normal(size=600) > 1.2).astype(int)
    days = np.repeat([0, 1, 2], 200)
    combiner = fit_combiner(X, y, days, [0.001, 0.1, 10.0], ["a", "b"])
    assert combiner.l2 in (0.001, 0.1)
    assert len(combiner.search) == 3 and combiner.fitted_on["days"] == 3
    assert combiner.weights[0] > abs(combiner.weights[1])
    contributions = combiner.contributions(X[:5])
    assert np.allclose(contributions.sum(axis=1) + combiner.intercept, combiner.log_odds(X[:5]))


# End to end on a made-up gold ----------------------------------------------------------------

SCENARIOS = ["fan_in", "cycle"]
POINTS = {
    "validation": [("2030-01-03", 12.0), ("2030-01-04", 24.0), ("2030-01-05", 24.0)],
    "test": [("2030-01-06", 24.0), ("2030-01-07", 24.0)],
    "tail": [("2030-01-08", 24.0)],
}
PER_DAY = 40


def _write(table: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(table, preserve_index=False), path)


def made_up_settings() -> queue_settings.Settings:
    return queue_settings.Settings.model_validate(
        settings_document(
            capacity={"cases_per_day": 5, "grid": [2, 5, 10]},
            reasons={"cases_per_day": 4, "transactions_per_case": 2, "shap_features": 2},
            random_repeats=3,
        )
    )


def made_up_gold(root, flip: bool = False) -> DatasetPaths:
    """Cases, labels, a summary, a feature table and a small LightGBM model, all invented.
    With ``flip``, every test and tail label is inverted."""
    import lightgbm as lgb

    paths = DatasetPaths(root, "HI-Small")
    rng = np.random.default_rng(7)
    settings = made_up_settings()
    feature_names = ["amount_usd", "s_out_n_1h", "payment_format"]
    model = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_leaves": 4, "min_data_in_leaf": 5},
        lgb.Dataset(
            rng.normal(size=(200, 3)),
            label=rng.integers(0, 2, 200),
            feature_name=feature_names,
        ),
        num_boost_round=5,
    )
    model_dir = paths.model_files_dir / "m1"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_dir / "model.txt"))
    points = {}
    for split, days in POINTS.items():
        points[split] = [
            {
                "day": day,
                "from": f"{day}T00:00:00",
                "to": f"{day}T23:59:00",
                "hours": hours,
            }
            for day, hours in days
        ]
        rows, labels, laundering, links, attempts, features = [], [], [], [], [], []
        for day, _ in days:
            for i in range(PER_DAY):
                cid = f"{split[:2]}{day[-2:]}{i:03d}"
                score = float(rng.random())
                positive = bool(rng.random() < score**2)
                if flip and split != "validation":
                    positive = not positive
                tid = f"T{cid}"
                rows.append(
                    {
                        "case_id": cid,
                        "account_key": f"1:{cid}",
                        "review_day": date.fromisoformat(day),
                        "review_time": datetime.fromisoformat(day) + timedelta(days=1),
                        "trigger_rules": bool(i % 2),
                        "trigger_model": score > 0.3,
                        "trigger_screening": i == 0,
                        "transactions": int(rng.integers(1, 20)),
                        "sent": 1,
                        "received": 0,
                        "usd_sent": float(rng.random() * 1e4),
                        "usd_received": 0.0,
                        "counterparties": 1,
                        "rule_alerts": int(i % 2),
                        "rule_scenarios": int(i % 2),
                        "rule_severity": 2 * int(i % 2),
                        "rule_fan_in": float(i % 2) * rng.random(),
                        "rule_cycle": 0.0,
                        "model_max": score,
                        "model_top3_mean": score / 2,
                        "model_flagged": int(score > 0.3),
                        "screening_screened": i < 3,
                        "screening_alert": i == 0,
                        "screening_score": 0.7 if i < 3 else None,
                        "screening_list": "SDN" if i == 0 else None,
                        "screening_uid": 42 if i == 0 else None,
                        "rule_hits": [
                            {
                                "scenario_id": "fan_in",
                                "alert_id": f"a{cid}",
                                "level": 5,
                                "strength": 0.4,
                                "score": 8.0,
                                "alert": True,
                                "window_start": datetime.fromisoformat(day),
                                "window_end": datetime.fromisoformat(day) + timedelta(days=1),
                                "metrics": "{}",
                            }
                        ]
                        if i % 2
                        else [],
                        "model_top_transactions": [
                            {
                                "score": score,
                                "transaction_id": tid,
                                "direction": "sent",
                                "counterparty": "1:Z",
                                "amount_usd": 100.0,
                                "timestamp": datetime.fromisoformat(day),
                            }
                        ],
                    }
                )
                features.append(
                    {"transaction_id": tid, **dict(zip(feature_names, rng.random(3), strict=True))}
                )
                lid = f"L{cid}"
                labels.append(
                    {
                        "case_id": cid,
                        "is_laundering": positive,
                        "laundering_transactions": int(positive),
                        "laundering_usd": 50.0 if positive else 0.0,
                    }
                )
                if positive:
                    laundering.append(
                        {
                            "transaction_id": lid,
                            "review_day": date.fromisoformat(day),
                            "sender_key": f"1:{cid}",
                            "receiver_key": "1:Z",
                            "amount_usd": 50.0,
                            "typed": bool(i % 3),
                            "reachable": True,
                        }
                    )
                    links.append({"case_id": cid, "transaction_id": lid})
                    if i % 3:
                        attempts.append(
                            {"transaction_id": lid, "attempt_id": i % 5, "typology": "FAN-IN"}
                        )
        part = f"split={split}/part-0.parquet"
        _write(pd.DataFrame(rows), paths.cases_table("cases") / part)
        _write(pd.DataFrame(labels), paths.cases_table("labels") / "cases" / part)
        _write(pd.DataFrame(laundering), paths.cases_table("labels") / "laundering" / part)
        _write(pd.DataFrame(links), paths.cases_table("labels") / "links" / part)
        if attempts:
            _write(pd.DataFrame(attempts), paths.cases_table("labels") / "attempts" / part)
        _write(pd.DataFrame(features), paths.features_table / part)
    summary = {
        "dataset": "HI-Small",
        "settings_digest": settings.case_digest(),
        "model_run": "m1",
        "gnn_run": None,
        "model_operating_point": "budget_100",
        "model_threshold": 0.3,
        "screening": True,
        "screening_trigger": True,
        "high_degree_accounts": 0,
        "high_degree_min_counterparties": 500,
        "scenarios": SCENARIOS,
        "review_points": points,
        "splits": {
            s: {"transactions": 1000, "by_triggers": {"rules": 30, "model": 40, "screening": 2}}
            for s in POINTS
        },
        "timings_s": {},
    }
    paths.cases_summary.write_text(json.dumps(summary), encoding="utf-8")
    return paths


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    settings, ruleset = made_up_settings(), load_rules()
    first = made_up_gold(tmp_path_factory.mktemp("real") / "data")
    flipped = made_up_gold(tmp_path_factory.mktemp("flipped") / "data", flip=True)
    a = prioritisation.run_prioritisation(first, settings, ruleset, run_name="r1")
    b = prioritisation.run_prioritisation(flipped, settings, ruleset, run_name="r1")
    return first, flipped, a, b


def test_flipping_test_and_tail_labels_changes_neither_the_combiners_nor_the_queue(two_runs):
    first, flipped, a, b = two_runs
    assert a["combiners"] == b["combiners"]
    assert set(a["combiners"]) == {"rules", "combined", "combined_screening"}
    for split in ("validation", "test", "tail"):
        qa = pd.read_parquet(first.prioritisation_run_dir("r1") / "queue" / f"{split}.parquet")
        qb = pd.read_parquet(flipped.prioritisation_run_dir("r1") / "queue" / f"{split}.parquet")
        pd.testing.assert_frame_equal(qa, qb)
    # The measurement does see the flipped labels.
    assert a["results"]["combined"]["validation"] == b["results"]["combined"]["validation"]
    assert a["results"]["combined"]["test"] != b["results"]["combined"]["test"]


def test_labels_are_read_validation_first_then_test_and_tail(two_runs):
    _, _, a, _ = two_runs
    assert a["read_order"] == ["labels:validation", "fit", "labels:test", "labels:tail"]


def test_the_gnn_ablation_is_skipped_without_gnn_scores(two_runs):
    _, _, a, _ = two_runs
    ids = {s["id"] for s in a["strategies"]}
    assert "combined_gnn" not in ids and {"random", "model", "combined"} <= ids


def test_the_queue_has_ranks_capacity_and_reasons(two_runs):
    first, _, a, _ = two_runs
    queue = pd.read_parquet(first.prioritisation_run_dir("r1") / "queue" / "test.parquet")
    assert queue["case_id"].is_unique
    for _, day in queue.groupby("review_day"):
        assert day["rank"].tolist() == list(range(1, len(day) + 1))
        assert day["priority"].is_monotonic_decreasing
        assert day["within_capacity"].sum() == 5
        assert day["explained"].sum() == 4
    explained = queue[queue["explained"]]
    kinds = {r["kind"] for items in explained["reasons"] for r in items}
    assert {"priority", "model"} <= kinds
    screened = explained[explained["screening_alert"]]
    for items in screened["reasons"]:
        assert any(r["kind"] == "screening" for r in items)
    assert queue.loc[~queue["explained"], "reasons"].map(len).eq(0).all()
    assert "is_laundering" not in queue.columns
    # Every computed SHAP row reproduces the model's own score of the transaction.
    info = a["reasons"]["by_split"]["test"]
    assert info["computed"] == info["transactions"] > 0


def test_operating_point_is_the_configured_capacity(two_runs):
    _, _, a, _ = two_runs
    point = a["operating_point"]["combined_screening"]["test"]
    assert point["cases_per_day"] == 5
    assert point["reviewed"] == 10
    ceiling = a["results"]["combined_screening"]["test"]["ceiling"]
    assert ceiling["recall_transactions"] >= point["recall_transactions"]


def test_the_report_renders_aggregates_only(two_runs, tmp_path):
    from fincrime.prioritisation_report import (
        PRIORITISATION_FIGURES,
        render_prioritisation_report,
    )

    first, _, _, _ = two_runs
    written = render_prioritisation_report(first.data_dir, ["HI-Small"], tmp_path)
    names = {p.name for p in written}
    assert {f"{f}.png" for f in PRIORITISATION_FIGURES} | {"prioritisation.md"} == names
    text = (tmp_path / "prioritisation.md").read_text(encoding="utf-8")
    assert "CDLA-Sharing-1.0" in text and "assumptions" in text
    queue = pd.read_parquet(first.prioritisation_run_dir("r1") / "queue" / "test.parquet")
    assert not any(case_id in text for case_id in queue["case_id"])
    assert not any(account in text for account in queue["account_key"])


def test_a_stale_case_table_is_refused(tmp_path):
    paths = made_up_gold(tmp_path / "data")
    document = settings_document(triggers={"model_operating_point": "budget_50"})
    other = queue_settings.Settings.model_validate(document)
    with pytest.raises(prioritisation.PrioritisationError, match="other trigger settings"):
        prioritisation.run_prioritisation(paths, other, load_rules())


# Reasons -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("s_out_cp_24h", "sender's distinct accounts paid in the last 24 hours"),
        ("r_ach_share_1h", "receiver's share of ACH transfers in the last 1 hour"),
        ("s_g_wcc_size", "sender's size of its connected component in the 7-day graph"),
        ("r_rule_fan_in_score", "score of the latest fan_in candidate on the receiver"),
        ("rule_ach_new_payee", "transaction is a candidate of the ach_new_payee rule"),
        ("payment_format", "payment format"),
        ("pair_reverse_n", "earlier transfers from receiver to sender"),
        ("s_gap_min", "sender's minutes since its previous transfer"),
    ],
)
def test_features_have_readable_names(name, text):
    assert reasons.describe_feature(name) == text


def test_feature_values_are_shown_by_kind():
    codes = {"payment_format": ["ACH", "Wire"]}
    assert reasons.format_value("payment_format", 1.0, codes) == "Wire"
    assert reasons.format_value("s_out_usd_1h", 12345.6, codes) == "$12,346"
    assert reasons.format_value("cross_bank", 1.0, codes) == "yes"
    assert reasons.format_value("s_out_n_1h", 3.0, codes) == "3"
    assert reasons.format_value("s_out_n_1h", float("nan"), codes) == "undefined"
    assert reasons.format_value("pair_gap_min", np.float32("nan"), codes) == "none earlier"
    assert reasons.format_value("s_pass_ratio_1h", np.float32(0.123456), codes) == "0.123"
    assert reasons.number(12840.4) == "12,840"


def test_rule_screening_and_priority_reasons():
    ruleset = load_rules()
    hits = [
        {
            "scenario_id": "fan_in",
            "score": 34.0,
            "alert": True,
            "window_start": datetime(2030, 1, 1),
            "window_end": datetime(2030, 1, 5),
        },
        {"scenario_id": "cycle", "score": 10.0, "alert": False},
    ]
    (rule,) = reasons.rule_reasons(hits, ruleset)
    assert rule["code"] == "fan_in"
    assert rule["text"].startswith("Fan-in from many counterparties: min_counterparties 34")
    assert "alert threshold: at least 6" in rule["text"]
    screened = {
        "screening_alert": True,
        "screening_list": "SDN",
        "screening_uid": 7.0,
        "screening_score": 0.7,
    }
    (hit,) = reasons.screening_reason(screened, 0.66)
    assert "SDN entry 7" in hit["text"] and "0.66" in hit["text"]
    assert reasons.screening_reason({"screening_alert": False}, 0.66) == []
    priority = reasons.priority_reasons({"a": 1.5, "b": -2.0, "c": 0.5}, {"a": "A"}, k=3)
    assert [p["code"] for p in priority] == ["a", "c"]
    text = reasons.summary_text([*priority, rule, hit])
    assert text.splitlines()[0] == "Priority raised by: A (+1.50), c (+0.50)"


def test_shap_values_reuse_the_champion_and_compute_the_rest(tmp_path):
    paths = made_up_gold(tmp_path / "data")
    queue = pd.read_parquet(paths.features_table / "split=test" / "part-0.parquet")
    ids = queue["transaction_id"].tolist()[:6]
    shap_dir = paths.model_run_dir("m1") / "shap_test"
    cache = tmp_path / "cache.parquet"
    first, values, info = reasons.shap_values(paths, "m1", "test", ids, cache)
    assert info == {
        "transactions": 6,
        "reused_from_model_run": 0,
        "computed": 6,
        "computed_now": 6,
    }
    # The champion's SHAP file is read first when it has a transaction.
    stored = first.iloc[:2].copy()
    stored.loc[:, "score"] = 0.123
    shap_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pandas(stored.reset_index(), preserve_index=False),
        shap_dir / "part-00000.parquet",
    )
    again, _, info = reasons.shap_values(paths, "m1", "test", ids, tmp_path / "other.parquet")
    assert info["reused_from_model_run"] == 2 and info["computed_now"] == 4
    assert again.loc[stored.index[0], "score"] == pytest.approx(0.123)
    # Contributions plus the bias give the raw score: the champion is used as it is.
    row = first.iloc[0]
    raw = sum(row[c] for c in first.columns if c.startswith("shap_"))
    assert 1 / (1 + np.exp(-raw)) == pytest.approx(row["score"], rel=1e-4)
    # A rerun takes everything from the cache.
    _, _, info = reasons.shap_values(paths, "m1", "test", ids, cache)
    assert info["computed_now"] == 0 and info["computed"] == 4
    assert len(values) == 6
