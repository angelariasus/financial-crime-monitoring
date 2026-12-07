"""Rules of the findings register on made-up aggregates, the register file, the validation
commands and the validation flow."""

from pathlib import Path

import pytest
import yaml
from prefect.testing.utilities import prefect_test_harness

from fincrime import cli, flow
from fincrime.datasets import DatasetPaths
from fincrime.validation_findings import (
    RESOLUTIONS,
    RULES,
    STATUSES,
    findings,
    g,
    prefix,
    resolve,
    seed_spread,
    untyped_gap,
    write_register,
)
from fincrime.validation_report import Validation


def made_up(dataset: str = "HI-Small", **parts) -> Validation:
    v = Validation(dataset, DatasetPaths(Path("data"), dataset))
    v.parts = {"performance": {"detectors": {}}, **parts}
    return v


def cell(k, n):
    return {"k": k, "n": n, "rate": k / n if n else None, "low": 0.0, "high": 1.0}


def test_g_walks_nested_documents():
    doc = {"a": {"b": [1, {"c": 2}]}}
    assert g(doc, "a", "b", 1, "c") == 2
    assert g(doc, "a", "x", default=7) == 7
    assert g(None, "a") is None


def test_an_untyped_recall_under_ten_percent_is_high():
    coverage = {
        "detectors": {
            "champion_best_f1": {"untyped": cell(3, 200)},
            "rules_configured": {"untyped": cell(60, 200)},
        }
    }
    f = untyped_gap([made_up(coverage=coverage)])
    assert f["id"] == "VAL-01" and f["severity"] == "high"
    assert "3/200" in str(f["evidence"])
    coverage["detectors"]["champion_best_f1"]["untyped"] = cell(50, 200)
    assert untyped_gap([made_up(coverage=coverage)])["severity"] == "medium"


def test_a_feature_changed_by_later_rows_is_a_high_finding():
    clean = {
        "prefix": [
            {
                "cut": "2030-01-05T12:00",
                "rates": "full",
                "rows_compared": 10,
                "values_compared": 100,
                "values_different": 0,
                "features_different": {},
            }
        ]
    }
    assert prefix([made_up(leakage=clean)]) is None
    leaky = {
        "prefix": [
            {
                **clean["prefix"][0],
                "values_different": 3,
                "features_different": {"x": {"rows_different": 3}},
            }
        ]
    }
    f = prefix([made_up(leakage=leaky)])
    assert f["severity"] == "high" and f["id"] == "VAL-19"
    # Changes within rounding of a sum are a medium finding, not a leak of later values.
    rounded = {
        "prefix": [
            {
                **leaky["prefix"][0],
                "features_different": {"x": {"rows_different": 3, "max_relative_difference": 1e-4}},
            }
        ]
    }
    f = prefix([made_up(leakage=rounded)])
    assert f["severity"] == "medium" and f["evidence"]
    # A difference with rates recomputed on the cut data is the known lookahead, not a leak.
    known = {"prefix": [{**leaky["prefix"][0], "rates": "prefix"}]}
    assert prefix([made_up(leakage=known)]) is None


def test_differences_within_the_seed_spread_are_flagged():
    seeds = {
        "seeds": {
            "spread": {
                "test_pr_auc": {"n": 5, "mean": 0.55, "sd": 0.02, "min": 0.52, "max": 0.58},
                "test_best_f1": {"n": 5, "mean": 0.6, "sd": 0.02, "min": 0.57, "max": 0.62},
                "validation_pr_auc": {"sd": 0.01},
            }
        }
    }
    v = made_up(open_items=seeds)
    v.champion = {
        "results": {"main": {"test": {"pr_auc": 0.55}}, "no_graph": {"test": {"pr_auc": 0.45}}}
    }
    v.stack = {"results": {"stack": {"test": {"pr_auc": 0.57}}}}
    f = seed_spread([v])
    assert f["severity"] == "medium"
    assert f["evidence"]["differences_within_two_sd"] == ["HI-Small stack"]


def test_rules_do_not_fail_on_missing_parts_and_the_register_round_trips(tmp_path):
    empty = [made_up()]
    for rule in RULES:
        rule(empty)  # every rule tolerates a dataset without that part
    register = findings(
        [made_up(coverage={"detectors": {"champion_best_f1": {"untyped": cell(1, 100)}}})]
    )
    assert [f["id"] for f in register] == ["VAL-01"]
    path = write_register(register, tmp_path / "validation_findings.yaml")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Findings of the independent validation")
    assert "CDLA-Sharing-1.0" in text
    loaded = yaml.safe_load(text)
    assert loaded["findings"][0]["status"] == "open"
    assert set(loaded["findings"][0]) == {
        "id",
        "severity",
        "component",
        "title",
        "datasets",
        "evidence",
        "recommendation",
        "status",
    }


def test_the_register_keeps_the_first_findings_and_rechecks_them_on_current_artefacts():
    leaky = {
        "prefix": [
            {
                "cut": "2030-01-05T12:00",
                "rates": "full",
                "rows_compared": 10,
                "values_compared": 100,
                "values_different": 3,
                "features_different": {"x": {"rows_different": 3, "max_relative_difference": 1e-4}},
            }
        ]
    }
    clean = {"prefix": [{**leaky["prefix"][0], "values_different": 0, "features_different": {}}]}
    first = findings([made_up(leakage=leaky)])
    assert [f["id"] for f in first] == ["VAL-19"]
    register = resolve(first, [made_up(leakage=clean)], first_run=True)
    entry = register[0]
    assert entry["severity"] == "medium" and entry["evidence"] == first[0]["evidence"]
    assert entry["status"] == "fixed"
    assert entry["resolution"]["recheck"] == {"raised": False}
    checks = entry["resolution"]["evidence_after"]["prefix_checks"]
    assert checks["HI-Small cut 2030-01-05T12:00 (full rates)"]["values_different"] == 0
    assert "src/fincrime/history.py" in entry["resolution"]["files"]


def test_every_finding_has_a_resolution_with_a_known_status():
    assert sorted(RESOLUTIONS) == [f"VAL-{i:02d}" for i in range(1, 22)]
    for fid, resolution in RESOLUTIONS.items():
        if not callable(resolution.status):
            assert resolution.status in STATUSES and resolution.status != "open", fid
        assert resolution.action, fid


@pytest.mark.parametrize(
    "command",
    [
        "validate",
        "validate-spark",
        "validate-prefix",
        "validate-runs",
        "validate-transfer",
        "untyped",
        "validation-report",
        "validation-pipeline",
    ],
)
def test_validation_commands_require_a_known_dataset(command, capsys):
    with pytest.raises(SystemExit):
        cli.main([command, "--dataset", "XX-Tiny"])
    assert "invalid choice" in capsys.readouterr().err


def test_validation_command_defaults():
    args = cli.build_parser().parse_args(["validate", "--dataset", "HI-Small"])
    assert args.part == list(cli.VALIDATION_PARTS) and args.reps == 500
    args = cli.build_parser().parse_args(["validate-runs", "--dataset", "HI-Medium"])
    assert args.what == list(cli.VALIDATION_RUN_KINDS) and args.seeds == [1, 2, 3, 4]
    args = cli.build_parser().parse_args(
        ["validate-prefix", "--dataset", "HI-Small", "--cut", "2022-09-09T12:00"]
    )
    assert args.rates == "full" and args.cut.hour == 12
    from fincrime.validation import PARTS
    from fincrime.validation_runs import RUN_KINDS

    assert tuple(cli.VALIDATION_PARTS) == PARTS
    assert tuple(cli.VALIDATION_RUN_KINDS) == RUN_KINDS


def test_validation_flow_runs_every_step_in_order(monkeypatch, tmp_path):
    from fincrime import validation, validation_runs, validation_spark

    calls: list[str] = []
    monkeypatch.setattr(flow, "get_spark", lambda: None)
    monkeypatch.setattr(
        validation_spark,
        "validation_facts",
        lambda spark, paths: calls.append(f"facts:{paths.dataset}") or {"timings_s": {}},
    )
    monkeypatch.setattr(
        validation_spark,
        "prefix_check",
        lambda spark, paths, rules, cut, rates: (
            calls.append(f"prefix:{rates}")
            or {"cut": str(cut), "rates": rates, "values_compared": 1, "values_different": 0}
        ),
    )
    monkeypatch.setattr(
        validation_runs,
        "validate_runs",
        lambda paths, kinds: calls.append(f"runs:{','.join(kinds)}") or {},
    )
    monkeypatch.setattr(
        validation, "validate", lambda paths, parts, rules, settings: calls.append("validate") or {}
    )
    monkeypatch.setattr(
        validation,
        "transfer",
        lambda target, source: (
            calls.append(f"transfer:{target.dataset}") or {"rows": {}, "prevalence": {}}
        ),
    )
    with prefect_test_harness():
        flow.validation_flow(
            ["HI-Small"],
            str(tmp_path),
            transfer=["LI-Small"],
            model_from="HI-Small",
            prefix_cuts={"HI-Small": "2030-01-05T12:00"},
            run_kinds=["seeds"],
        )
    assert calls == [
        "facts:HI-Small",
        "prefix:full",
        "prefix:prefix",
        "runs:seeds",
        "validate",
        "transfer:LI-Small",
    ]
