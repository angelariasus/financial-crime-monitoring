import copy

import pytest

from fincrime import scenarios
from fincrime.scenarios import ScenarioConfigError, load_rules, parse_rules

FAN = {
    "id": "fan_out",
    "name": "Fan-out",
    "description": "Many receivers.",
    "type": "fan",
    "typologies": ["FAN-OUT"],
    "unit": "account",
    "lookback_days": 3,
    "severity": "medium",
    "parameters": {"direction": "out", "min_counterparties": 4},
    "tuning": {"parameter": "min_counterparties", "grid": [3, 4, 5]},
}


def document(*scenario_list, budget=10):
    return {
        "version": 1,
        "segments": {"high_degree": {"min_counterparties": 500}},
        "tuning": {"budget_alerts_per_10k": budget},
        "scenarios": list(scenario_list) or [FAN],
    }


def variant(**changes):
    scenario = copy.deepcopy(FAN)
    for key, value in changes.items():
        if "." in key:
            outer, inner = key.split(".")
            scenario[outer][inner] = value
        else:
            scenario[key] = value
    return scenario


def test_the_repository_scenarios_file_is_valid_and_covers_every_scenario_type():
    rules = load_rules()
    assert {s.type for s in rules.scenarios} == set(scenarios.SCENARIO_TYPES)
    assert len({s.id for s in rules.scenarios}) == len(rules.scenarios)
    for s in rules.scenarios:
        assert s.threshold in s.tuning.grid
        assert s.typologies


def test_a_valid_scenario_exposes_its_threshold_direction_and_permissive_value():
    fan = parse_rules(document()).scenario("fan_out")
    assert (fan.threshold, fan.direction, fan.permissive) == (4, "min", 3)
    assert fan.passes(4) and not fan.passes(3)
    assert fan.at_permissive().parameters.min_counterparties == 3
    assert isinstance(fan.with_threshold(5.0).parameters.min_counterparties, int)


def test_a_max_parameter_is_permissive_at_the_top_of_its_grid():
    tuned = variant(
        id="cycle",
        type="cycle",
        typologies=["CYCLE"],
        parameters={"min_hops": 2, "max_hops": 4, "min_hop_usd": 0},
        tuning={"parameter": "max_hops", "grid": [2, 3, 4]},
    )
    cycle = parse_rules(document(tuned)).scenario("cycle")
    assert (cycle.direction, cycle.permissive, cycle.strictness_order) == ("max", 4, [4, 3, 2])
    assert cycle.passes(3) and not cycle.passes(5)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"type": "teleport"}, "does not match any of the expected tags"),
        ({"parameters.colour": "red"}, "parameters.colour: Extra inputs are not permitted"),
        ({"parameters.min_counterparties": 1}, "greater than or equal to 2"),
        ({"tuning.parameter": "min_amount_usd"}, "is not tunable for fan"),
        ({"tuning.grid": [3, 5, 6]}, "is not one of its tuning grid values"),
        ({"tuning.grid": [5, 4, 3]}, "strictly increasing"),
        ({"tuning.grid": [3, 3.5, 4]}, "whole number"),
        ({"unit": "transaction"}, "alerts on account, not transaction"),
        ({"lookback_days": 0}, "lookback_days >= 1"),
        ({"lookback_days": 30}, "less than or equal to 14"),
        ({"typologies": ["SMURFING"]}, "typologies.0"),
        ({"severity": "urgent"}, "severity"),
        ({"id": "Fan Out"}, "id: String should match pattern"),
    ],
)
def test_invalid_scenarios_are_rejected_with_the_field_named(changes, message):
    with pytest.raises(ScenarioConfigError, match="not a valid rule set") as error:
        parse_rules(document(variant(**changes)))
    assert message in str(error.value)


def test_duplicate_ids_missing_fields_and_bad_cycles_are_rejected():
    with pytest.raises(ScenarioConfigError, match="repeated: fan_out"):
        parse_rules(document(FAN, FAN))
    incomplete = {k: v for k, v in FAN.items() if k != "severity"}
    with pytest.raises(ScenarioConfigError, match="severity: Field required"):
        parse_rules(document(incomplete))
    with pytest.raises(ScenarioConfigError, match="budget_alerts_per_10k"):
        parse_rules(document(budget=0))
    cycle = variant(
        id="cycle",
        type="cycle",
        parameters={"min_hops": 4, "max_hops": 3, "min_hop_usd": 0},
        tuning={"parameter": "min_hop_usd", "grid": [0, 100]},
    )
    with pytest.raises(ScenarioConfigError, match="min_hops must not exceed max_hops"):
        parse_rules(document(cycle))


def test_unreadable_files_are_reported(tmp_path):
    with pytest.raises(ScenarioConfigError, match="not found"):
        load_rules(tmp_path / "missing.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text("scenarios: [unclosed\n", encoding="utf-8")
    with pytest.raises(ScenarioConfigError, match="not valid YAML"):
        load_rules(broken)


def test_thresholds_can_be_replaced_or_switch_a_scenario_off():
    rules = parse_rules(document(FAN, variant(id="fan_in", **{"parameters.direction": "in"})))
    tuned = rules.with_thresholds({"fan_out": 5, "fan_in": None})
    assert tuned.scenario("fan_out").threshold == 5
    assert [s.id for s in tuned.enabled] == ["fan_out"]
    with pytest.raises(ScenarioConfigError, match="not a value of the min_counterparties grid"):
        rules.with_thresholds({"fan_out": 7})
    with pytest.raises(ScenarioConfigError, match="unknown scenarios: nope"):
        rules.with_thresholds({"nope": 1})
