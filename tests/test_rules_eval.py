"""Evaluation of the rules on a tiny hand-labelled example, and the threshold allocation."""

import json
from datetime import datetime

import pandas as pd
import pytest

from fincrime import cli, rules, rules_eval, rules_report, scenarios
from fincrime.datasets import DatasetPaths
from fincrime.scenarios import parse_rules
from fincrime.splits import SplitCutoffs

CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=datetime(2030, 1, 1),
    validation_start=datetime(2030, 1, 5),
    test_start=datetime(2030, 1, 8),
    test_end=datetime(2030, 1, 10),
    tail_end=datetime(2030, 1, 11),
    window_end=datetime(2030, 1, 10),
)


# Allocation ----------------------------------------------------------------------------------


def test_the_budget_goes_first_to_the_most_attempts_per_alert():
    # cheap: 1 alert at level 2 finds attempt a1; 3 alerts at level 1 add a2.
    # costly: 4 alerts at level 1 find a1, a3 and a4.
    alerts_at = {"cheap": [3, 1], "costly": [4, 2]}
    attempts = {"cheap": {"a1": 2, "a2": 1}, "costly": {"a1": 1, "a3": 1, "a4": 1}}
    laundering = {"cheap": {}, "costly": {}}

    def allocate(budget):
        return rules_eval.allocate(budget, alerts_at, attempts, laundering)

    assert allocate(0.5) == {"cheap": None, "costly": None}
    assert allocate(1) == {"cheap": 2, "costly": None}
    # Then cheap at level 1 and costly at level 1 both find new attempts at 1 per 2 alerts;
    # the cheaper move goes first, and costly no longer fits in 5. The greedy rule is not
    # optimal: cheap at level 2 with costly at level 1 would find 3 attempts for 5 alerts.
    assert allocate(5) == {"cheap": 1, "costly": None}
    assert allocate(10) == {"cheap": 1, "costly": 1}


def test_without_new_attempts_the_budget_goes_by_laundering_transactions():
    alerts_at = {"untyped": [2, 1], "nothing": [1, 1]}
    attempts = {"untyped": {}, "nothing": {}}
    laundering = {"untyped": {"t1": 1, "t2": 2}, "nothing": {}}
    assert rules_eval.allocate(5, alerts_at, attempts, laundering) == {
        "untyped": 1,
        "nothing": None,
    }


def tx(level, typology, flagged, laundering):
    return dict(split="v", group="s", level=level, typology=typology, flagged=flagged,
                laundering=laundering)  # fmt: skip


def test_point_metrics_from_level_histograms():
    hist = {
        "transactions": [
            # level 2: 2 flagged, 1 laundering (typed); level 1 adds 3, 1 laundering (untyped).
            tx(2, "CYCLE", 1, 1),
            tx(2, None, 1, 0),
            tx(1, "untyped", 1, 1),
            tx(1, None, 2, 0),
        ],
        "accounts": [{"split": "v", "group": "s", "level": 1, "flagged": 4, "laundering": 2}],
        "attempts": [{"split": "v", "group": "s", "level": 2, "typology": "CYCLE", "detected": 1}],
        "alerts": [
            {"split": "v", "group": "s", "level": 2, "alerts": 1, "productive": 1},
            {"split": "v", "group": "s", "level": 1, "alerts": 3, "productive": 1},
        ],
        "subjects": [{"split": "v", "group": "s", "level": 1, "accounts": 2}],
    }
    totals = rules_eval.Totals(
        transactions={"v": 20_000},
        laundering={"v": 4},
        laundering_by_typology={"v": {"CYCLE": 2, "untyped": 2}},
        laundering_accounts={"v": 5},
        attempts_by_typology={"v": {"CYCLE": 2}},
    )
    strict, by_typology = rules_eval.point_metrics(hist, totals, "v", "s", 2)
    assert (strict["alerts"], strict["alerts_per_10k"], strict["alert_precision"]) == (1, 0.5, 1)
    assert (strict["transaction_precision"], strict["transaction_recall"]) == (0.5, 0.25)
    assert strict["transaction_f1"] == pytest.approx(1 / 3)
    assert (strict["attempt_recall"], strict["untyped_transaction_recall"]) == (0.5, 0)
    assert (strict["flagged_accounts"], strict["alerted_accounts"]) == (0, 0)
    loose, _ = rules_eval.point_metrics(hist, totals, "v", "s", 1)
    assert (loose["flagged_transactions"], loose["flagged_laundering"]) == (5, 2)
    assert (loose["account_precision"], loose["account_recall"]) == (0.5, 0.4)
    assert (loose["alerts"], loose["alert_precision"]) == (4, 0.5)
    cycle = next(r for r in by_typology if r["typology"] == "CYCLE")
    assert (cycle["attempt_recall"], cycle["transaction_recall"]) == (0.5, 0.5)


# The commands end to end ---------------------------------------------------------------------

A, B, C = (1, "A"), (2, "B"), (3, "C")
D, E, F, G = (4, "D"), (5, "E"), (6, "F"), (7, "G")


def row(tid, when, sender, receiver, amount, fmt="ACH", laundering=False):
    return dict(
        transaction_id=tid,
        when=f"2030-01-{when}",
        sender=sender,
        receiver=receiver,
        paid=(amount, "US Dollar"),
        payment_format=fmt,
        laundering=laundering,
    )


RULES = {
    "version": 1,
    "segments": {"high_degree": {"min_counterparties": 1000}},
    # 7 validation transactions: 5,000 per 10,000 is a budget of 3.5 alerts.
    "tuning": {"budget_alerts_per_10k": 5000},
    "scenarios": [
        {
            "id": "cycle",
            "name": "Cycle",
            "description": "made up",
            "type": "cycle",
            "typologies": ["CYCLE"],
            "unit": "account",
            "lookback_days": 3,
            "severity": "high",
            "parameters": {"min_hops": 2, "max_hops": 3, "min_hop_usd": 1000},
            "tuning": {"parameter": "min_hop_usd", "grid": [0, 1000]},
        },
        {
            "id": "large_ach",
            "name": "Large ACH",
            "description": "made up",
            "type": "transaction_risk",
            "typologies": ["untyped"],
            "unit": "transaction",
            "lookback_days": 0,
            "severity": "low",
            "parameters": {
                "payment_formats": ["ACH"],
                "route": "cross_bank",
                "min_amount_usd": 40000,
            },
            "tuning": {"parameter": "min_amount_usd", "grid": [10000, 40000]},
        },
    ],
}


@pytest.fixture
def evaluated(spark, tmp_path, silver_transactions, pattern_transactions):
    """A tiny lake, the rules run on it, and their evaluation."""
    paths = DatasetPaths(tmp_path / "data", "HI-Small")
    transactions = silver_transactions(
        row("x1", "02 10:00", (8, "X"), (8, "Y"), "100.00"),  # train
        # Validation: a cycle (attempt 1), two large ACH transfers (one untyped laundering),
        # a small transfer of attempt 2 no rule sees, and a licit cheque.
        row("v1", "05 10:00", A, B, "5000.00", laundering=True),
        row("v2", "05 12:00", B, C, "5000.00", laundering=True),
        row("v3", "06 09:00", C, A, "5000.00", laundering=True),
        row("v4", "06 10:00", D, E, "50000.00"),
        row("v5", "06 11:00", F, G, "30000.00", laundering=True),
        row("v6", "06 12:00", (9, "H"), (9, "I"), "200.00", laundering=True),
        row("v7", "07 12:00", (9, "J"), (9, "K"), "100.00", fmt="Cheque"),
        # Test: one large licit ACH transfer.
        row("t1", "08 10:00", D, E, "60000.00"),
        row("t2", "09 10:00", (9, "L"), (9, "M"), "1000.00"),
    )
    patterns = pattern_transactions(
        ("v1", 1, "CYCLE"), ("v2", 1, "CYCLE"), ("v3", 1, "CYCLE"), ("v6", 2, "FAN-OUT")
    )
    transactions.write.parquet(str(paths.silver("transactions")))
    patterns.write.parquet(str(paths.silver("pattern_transactions")))
    paths.splits_file.parent.mkdir(parents=True, exist_ok=True)
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    ruleset = parse_rules(RULES)
    run = rules.run_rules(spark, paths, ruleset)
    document = rules_eval.evaluate_rules(spark, paths, ruleset)
    return paths, ruleset, run, document


def test_rules_write_candidates_and_alerts_by_split_and_scenario(evaluated):
    paths, _, run, _ = evaluated
    alerts = pd.read_parquet(paths.alerts_dir)
    candidates = pd.read_parquet(paths.rule_candidates_dir)
    assert set(map(str, candidates["split"])) == {"validation", "test"}
    # Configured: cycle at 1,000 (one), large ACH at 40,000 (v4, t1); v5 is below the line.
    assert sorted(
        zip(alerts["split"].astype(str), alerts["scenario_id"].astype(str), strict=True)
    ) == [
        ("test", "large_ach"),
        ("validation", "cycle"),
        ("validation", "large_ach"),
    ]
    assert len(candidates) == 4
    cycle = alerts[alerts["scenario_id"] == "cycle"].iloc[0]
    assert (cycle["account_key"], list(cycle["transaction_ids"])) == ("1:A", ["v1", "v2", "v3"])
    assert len(set(alerts["alert_id"])) == len(alerts)
    by_split = {s["id"]: s["by_split"] for s in run["scenarios"]}
    assert by_split["large_ach"]["validation"] == {"candidates": 2, "alerts": 1}


def test_rules_eval_scores_a_hand_labelled_example(evaluated):
    paths, _, _, document = evaluated
    # The cycle detects attempt 1 for one alert; large ACH at 10,000 then adds v5 (untyped).
    assert {c["scenario_id"]: c["chosen_value"] for c in document["chosen"]} == {
        "cycle": 1000.0,
        "large_ach": 10000.0,
    }
    tables = rules_eval.load_eval_tables(paths)
    m = tables["metrics"].set_index(["split", "scenario_id", "operating_point"])
    union = m.loc[("validation", "all", "chosen")]
    # Flagged: v1-v5; laundering among them: v1, v2, v3, v5 of v1, v2, v3, v5, v6.
    assert (union["flagged_transactions"], union["flagged_laundering"]) == (5, 4)
    assert union["transaction_precision"] == union["transaction_recall"] == 0.8
    assert union["transaction_f1"] == pytest.approx(0.8)
    assert (union["attempts"], union["attempts_detected"]) == (2, 1)
    assert union["untyped_transaction_recall"] == 1
    assert (union["alerts"], union["alert_precision"]) == (3, pytest.approx(2 / 3))
    # Accounts A-G flagged; A, B, C, F, G of the seven laundering ones (H and I missed).
    assert (union["flagged_accounts"], union["flagged_laundering_accounts"]) == (7, 5)
    assert union["account_recall"] == pytest.approx(5 / 7)
    test = m.loc[("test", "all", "chosen")]
    assert (test["alerts"], test["transaction_precision"]) == (1, 0)
    assert pd.isna(test["transaction_recall"])  # no laundering in test
    sweep = tables["sweep"].set_index(["scenario_id", "value"])
    assert sweep.loc[("large_ach", 10000.0), "alerts"] == 2
    assert sweep.loc[("large_ach", 40000.0), "transaction_precision"] == 0
    assert bool(sweep.loc[("cycle", 1000.0), "chosen"])
    typology = tables["typology_recall"].set_index(
        ["split", "scenario_id", "operating_point", "typology"]
    )
    assert typology.loc[("validation", "all", "chosen", "CYCLE"), "attempt_recall"] == 1
    assert typology.loc[("validation", "all", "chosen", "FAN-OUT"), "attempt_recall"] == 0
    assert rules.tuned_thresholds(paths) == {"cycle": 1000.0, "large_ach": 10000.0}


def test_rules_report_renders_from_the_aggregates(evaluated, tmp_path):
    paths, ruleset, _, _ = evaluated
    docs = tmp_path / "docs"
    written = rules_report.render_rules_report(paths.data_dir, ["HI-Small"], docs, ruleset)
    assert len(written) == len(rules_report.RULE_FIGURES) + 1
    for name in rules_report.RULE_FIGURES:
        assert (docs / "figures" / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    text = (docs / "rules.md").read_text(encoding="utf-8")
    assert text.startswith("# Rules baseline: AMLworld HI-Small")
    assert "CDLA-Sharing-1.0" in text and "`large_ach`" in text
    for name in rules_report.RULE_FIGURES:
        assert f"figures/{name}.png" in text


def test_rules_commands_parse_and_share_the_modules_options():
    assert cli.RULE_SPLITS == rules.RUN_SPLITS
    assert cli.DEFAULT_RULES_FILE == scenarios.DEFAULT_RULES_FILE
    args = cli.build_parser().parse_args(["rules", "--dataset", "HI-Small", "--split", "test"])
    assert (args.split, args.thresholds) == (["test"], "config")
    args = cli.build_parser().parse_args(["rules-report", "--dataset", "HI-Small", "HI-Medium"])
    assert args.dataset == ["HI-Small", "HI-Medium"]
