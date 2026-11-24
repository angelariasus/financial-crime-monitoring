"""Rule scenarios as data: the schema of ``config/scenarios.yaml`` and its validation.

A scenario is an instance of a *scenario type* (structuring, fan-in/out, cycle, ...) with its
own thresholds. The type fixes the logic (in ``fincrime.rules``) and the parameters it accepts;
the YAML file fixes the values. Every scenario names:

* ``id``, ``name`` and ``description``;
* ``typologies``: what it targets, AMLworld typology names or ``untyped`` (laundering in no
  listed attempt);
* ``unit``: whether an alert is about an ``account`` or a single ``transaction``;
* ``lookback_days``: how far back it looks (the window for account scenarios, the history for
  an activity change, the longest span of a cycle);
* ``parameters``: its thresholds, checked against the type;
* ``severity``;
* ``tuning``: the one parameter swept when the rules are tuned, and its grid of values; the
  configured value of that parameter must be one of them.

The swept parameter must act as a threshold on one number the scenario computes, its *score*:
an alert is raised when the score is at least the parameter (``min`` parameters) or at most it
(``max`` parameters). The engine computes every candidate at the most permissive value of the
grid and keeps the score, so a sweep is a filter on candidates rather than a rerun, and the
candidates below the configured threshold are kept apart as the below-the-line population.

Changing a threshold, a window or a grid is an edit of the YAML file; ``load_rules`` rejects a
file that does not fit the schema with a message that names the offending field.
"""

from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_RULES_FILE = Path("config/scenarios.yaml")

TYPOLOGIES = (
    "BIPARTITE",
    "CYCLE",
    "FAN-IN",
    "FAN-OUT",
    "GATHER-SCATTER",
    "RANDOM",
    "SCATTER-GATHER",
    "STACK",
)
UNTYPED = "untyped"
PAYMENT_FORMATS = ("ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire")
# Cycles are searched by joining paths one hop at a time; beyond this the search is not bounded
# well enough to be worth it, and no AMLworld cycle attempt is that short-lived anyway.
MAX_CYCLE_HOPS = 8
MAX_LOOKBACK_DAYS = 14

Typology = Literal[
    "BIPARTITE",
    "CYCLE",
    "FAN-IN",
    "FAN-OUT",
    "GATHER-SCATTER",
    "RANDOM",
    "SCATTER-GATHER",
    "STACK",
    "untyped",
]
PaymentFormat = Literal["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
Direction = Literal["min", "max"]


class ScenarioConfigError(ValueError):
    """The scenarios file cannot be read or does not fit the schema."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Tuning(_Strict):
    """The parameter swept on the validation split, and the values tried."""

    parameter: str
    grid: list[float] = Field(min_length=2)

    @field_validator("grid")
    @classmethod
    def _increasing(cls, grid: list[float]) -> list[float]:
        if any(b <= a for a, b in pairwise(grid)):
            raise ValueError("grid values must be strictly increasing")
        return grid


# Parameters of each scenario type ------------------------------------------------------------


class StructuringParameters(_Strict):
    reporting_threshold_usd: float = Field(gt=0)
    margin: float = Field(gt=0, lt=1)
    min_transfers: int = Field(ge=1)
    payment_formats: list[PaymentFormat] | None = None
    exclude_high_degree: bool = True


class PassThroughParameters(_Strict):
    min_inflow_usd: float = Field(ge=0)
    min_pass_ratio: float = Field(gt=0, le=1)
    max_pass_ratio: float = Field(ge=1)
    max_hours: float = Field(gt=0)
    payment_formats: list[PaymentFormat] | None = None
    exclude_high_degree: bool = True


class FanParameters(_Strict):
    direction: Literal["in", "out"]
    min_counterparties: int = Field(ge=2)
    min_amount_usd: float = Field(default=0, ge=0)
    cross_bank_only: bool = False
    payment_formats: list[PaymentFormat] | None = None
    exclude_high_degree: bool = True


class CycleParameters(_Strict):
    min_hops: int = Field(ge=2, le=MAX_CYCLE_HOPS)
    max_hops: int = Field(ge=2, le=MAX_CYCLE_HOPS)
    min_hop_usd: float = Field(ge=0)
    payment_formats: list[PaymentFormat] | None = None

    @model_validator(mode="after")
    def _hops(self) -> "CycleParameters":
        if self.min_hops > self.max_hops:
            raise ValueError("min_hops must not exceed max_hops")
        return self


class RoundAmountParameters(_Strict):
    round_unit: float = Field(gt=0)
    min_amount_usd: float = Field(ge=0)
    payment_formats: list[PaymentFormat] | None = None


class TransactionRiskParameters(_Strict):
    payment_formats: list[PaymentFormat] | None = None
    route: Literal["any", "cross_bank", "same_bank"] = "any"
    sender_segment: Literal["any", "high_degree", "regular"] = "any"
    new_counterparty_only: bool = False
    min_amount_usd: float = Field(ge=0)


class ActivityChangeParameters(_Strict):
    side: Literal["in", "out"]
    min_current_usd: float = Field(ge=0)
    baseline_floor_usd: float = Field(gt=0)
    min_ratio: float = Field(gt=0)
    exclude_high_degree: bool = True


class CurrencyChangeParameters(_Strict):
    min_converted_usd: float = Field(ge=0)
    payment_formats: list[PaymentFormat] | None = None
    exclude_high_degree: bool = True


# Scenarios -----------------------------------------------------------------------------------


class _Scenario(_Strict):
    """Fields common to every scenario; subclasses fix the type and its parameters."""

    # Units the type can alert on, its tunable parameters (name -> direction) and the smallest
    # lookback it accepts.
    UNITS: ClassVar[tuple[str, ...]] = ("account",)
    TUNABLE: ClassVar[Mapping[str, Direction]] = {}
    MIN_LOOKBACK: ClassVar[int] = 1

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=48)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    typologies: list[Typology] = Field(min_length=1)
    unit: Literal["account", "transaction"]
    lookback_days: int = Field(ge=0, le=MAX_LOOKBACK_DAYS)
    severity: Literal["low", "medium", "high"]
    enabled: bool = True
    parameters: Any
    tuning: Tuning

    @model_validator(mode="after")
    def _consistent(self) -> "_Scenario":
        kind = getattr(self, "type", "?")
        if self.unit not in self.UNITS:
            raise ValueError(
                f"a {kind} scenario alerts on {' or '.join(self.UNITS)}, not {self.unit}"
            )
        if self.lookback_days < self.MIN_LOOKBACK:
            raise ValueError(f"a {kind} scenario needs lookback_days >= {self.MIN_LOOKBACK}")
        if self.tuning.parameter not in self.TUNABLE:
            raise ValueError(
                f"tuning.parameter {self.tuning.parameter!r} is not tunable for {kind};"
                f" choose one of {sorted(self.TUNABLE)}"
            )
        if isinstance(getattr(self.parameters, self.tuning.parameter), int) and not all(
            float(v).is_integer() for v in self.tuning.grid
        ):
            raise ValueError(f"{self.tuning.parameter} is a whole number; so must its grid be")
        if self.threshold not in self.tuning.grid:
            raise ValueError(
                f"{self.tuning.parameter} = {self.threshold:g} is not one of its tuning grid"
                f" values {[float(v) for v in self.tuning.grid]}"
            )
        return self

    @property
    def threshold(self) -> float:
        """The configured value of the tuned parameter."""
        return float(getattr(self.parameters, self.tuning.parameter))

    @property
    def direction(self) -> Direction:
        return self.TUNABLE[self.tuning.parameter]

    @property
    def permissive(self) -> float:
        """The grid value that lets the most candidates through."""
        return self.tuning.grid[0] if self.direction == "min" else self.tuning.grid[-1]

    def passes(self, score: float, value: float | None = None) -> bool:
        """Whether a candidate with ``score`` is an alert at ``value`` (default: configured)."""
        value = self.threshold if value is None else value
        return score >= value if self.direction == "min" else score <= value

    @property
    def strictness_order(self) -> list[float]:
        """The grid from the most permissive value to the strictest."""
        grid = [float(v) for v in self.tuning.grid]
        return grid if self.direction == "min" else grid[::-1]

    def with_threshold(self, value: float) -> "_Scenario":
        """The same scenario with the tuned parameter set to ``value`` (a grid value)."""
        if float(value) not in self.tuning.grid:
            raise ScenarioConfigError(
                f"{self.id}: {value:g} is not a value of the {self.tuning.parameter} grid"
            )
        current = getattr(self.parameters, self.tuning.parameter)
        cast = int(value) if isinstance(current, int) and float(value).is_integer() else value
        parameters = self.parameters.model_copy(update={self.tuning.parameter: cast})
        return self.model_copy(update={"parameters": parameters})

    def at_permissive(self) -> "_Scenario":
        return self.with_threshold(self.permissive)


class StructuringScenario(_Scenario):
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_transfers": "min"}
    type: Literal["structuring"]
    parameters: StructuringParameters


class PassThroughScenario(_Scenario):
    TUNABLE: ClassVar[Mapping[str, Direction]] = {
        "max_hours": "max",
        "min_pass_ratio": "min",
        "min_inflow_usd": "min",
    }
    type: Literal["pass_through"]
    parameters: PassThroughParameters


class FanScenario(_Scenario):
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_counterparties": "min"}
    type: Literal["fan"]
    parameters: FanParameters


class CycleScenario(_Scenario):
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_hop_usd": "min", "max_hops": "max"}
    type: Literal["cycle"]
    parameters: CycleParameters


class RoundAmountScenario(_Scenario):
    UNITS: ClassVar[tuple[str, ...]] = ("transaction",)
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_amount_usd": "min"}
    MIN_LOOKBACK: ClassVar[int] = 0
    type: Literal["round_amount"]
    parameters: RoundAmountParameters


class TransactionRiskScenario(_Scenario):
    UNITS: ClassVar[tuple[str, ...]] = ("transaction",)
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_amount_usd": "min"}
    MIN_LOOKBACK: ClassVar[int] = 0
    type: Literal["transaction_risk"]
    parameters: TransactionRiskParameters


class ActivityChangeScenario(_Scenario):
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_ratio": "min", "min_current_usd": "min"}
    type: Literal["activity_change"]
    parameters: ActivityChangeParameters


class CurrencyChangeScenario(_Scenario):
    TUNABLE: ClassVar[Mapping[str, Direction]] = {"min_converted_usd": "min"}
    type: Literal["currency_change"]
    parameters: CurrencyChangeParameters


Scenario = Annotated[
    StructuringScenario
    | PassThroughScenario
    | FanScenario
    | CycleScenario
    | RoundAmountScenario
    | TransactionRiskScenario
    | ActivityChangeScenario
    | CurrencyChangeScenario,
    Field(discriminator="type"),
]
SCENARIO_TYPES = (
    "structuring",
    "pass_through",
    "fan",
    "cycle",
    "round_amount",
    "transaction_risk",
    "activity_change",
    "currency_change",
)


class HighDegree(_Strict):
    """Accounts with at least this many distinct counterparties in the train split."""

    min_counterparties: int = Field(ge=1)


class Segments(_Strict):
    high_degree: HighDegree


class TuningPolicy(_Strict):
    """The alert budget all scenarios share when their thresholds are chosen: alerts per
    10,000 transactions of the validation split."""

    budget_alerts_per_10k: float = Field(gt=0)


class RuleSet(_Strict):
    version: Literal[1]
    segments: Segments
    tuning: TuningPolicy
    scenarios: list[Scenario] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "RuleSet":
        ids = [s.id for s in self.scenarios]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise ValueError(f"scenario ids must be unique; repeated: {', '.join(repeated)}")
        return self

    @property
    def enabled(self) -> list[Any]:
        return [s for s in self.scenarios if s.enabled]

    def scenario(self, scenario_id: str) -> Any:
        for s in self.scenarios:
            if s.id == scenario_id:
                return s
        raise KeyError(scenario_id)

    def with_thresholds(self, thresholds: Mapping[str, float | None]) -> "RuleSet":
        """The rule set with the tuned parameter of the named scenarios replaced; a scenario
        whose threshold is None is switched off."""
        unknown = sorted(set(thresholds) - {s.id for s in self.scenarios})
        if unknown:
            raise ScenarioConfigError(f"thresholds for unknown scenarios: {', '.join(unknown)}")
        scenarios = []
        for s in self.scenarios:
            if s.id not in thresholds:
                scenarios.append(s)
            elif thresholds[s.id] is None:
                scenarios.append(s.model_copy(update={"enabled": False}))
            else:
                scenarios.append(s.with_threshold(thresholds[s.id]))
        return self.model_copy(update={"scenarios": scenarios})


def parse_rules(document: Any, source: str = "<scenarios>") -> RuleSet:
    """Validate an already-parsed document (a mapping) against the schema."""
    try:
        return RuleSet.model_validate(document)
    except ValidationError as error:
        problems = []
        for e in error.errors():
            where = ".".join(str(p) for p in e["loc"]) or "(top level)"
            problems.append(f"  {where}: {e['msg']}")
        message = f"{source} is not a valid rule set:\n" + "\n".join(problems)
        raise ScenarioConfigError(message) from None


def load_rules(path: Path = DEFAULT_RULES_FILE) -> RuleSet:
    """Read and validate a scenarios file."""
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ScenarioConfigError(f"scenarios file not found: {path}") from error
    except yaml.YAMLError as error:
        raise ScenarioConfigError(f"{path} is not valid YAML: {error}") from error
    return parse_rules(document, str(path))
