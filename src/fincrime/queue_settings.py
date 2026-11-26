"""Settings of the case queue: the schema of ``config/prioritisation.yaml`` and its validation.

The file says how detector outputs become cases (``fincrime cases``) and how the cases are
ranked and measured against analyst capacity (``fincrime prioritise``):

* ``triggers``: which signals open a case: a rule alert at the scenarios file's thresholds, a
  transaction scored at or above one of the LightGBM champion's validation operating points,
  a sanctions screening hit;
* ``capacity``: the analyst capacity in cases per day, the grid of capacities of the workload
  curves, and the minutes a case takes. **These are assumptions, not data**: AMLworld says
  nothing about investigation effort, so the minutes are a stated model (a fixed part plus a
  part per transaction, capped) that every per-hour figure depends on;
* ``combiner``: the L2 penalties tried when the combined score is fitted on validation;
* ``strategies``: the prioritisation strategies compared, each a set of triggers and either
  a fitted combination of feature groups or a fixed score (``random``, ``model_max``);
* ``reasons``: how many cases per day get reason codes, and how many transactions and SHAP
  contributions each.

``load_settings`` rejects a file that does not fit the schema with a message naming the field.
"""

import hashlib
import json
from itertools import pairwise
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_SETTINGS_FILE = Path("config/prioritisation.yaml")

Trigger = Literal["rules", "model", "screening"]
FeatureGroup = Literal["rules", "model", "activity", "screening", "gnn"]
FixedScore = Literal["random", "model_max"]
TRIGGERS: tuple[str, ...] = ("rules", "model", "screening")
FEATURE_GROUPS: tuple[str, ...] = ("rules", "model", "activity", "screening", "gnn")


class SettingsError(ValueError):
    """The prioritisation settings cannot be read or do not fit the schema."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Triggers(_Strict):
    """What opens a case. Rule alerts are the candidates at the scenarios file's thresholds."""

    model_operating_point: str = "budget_100"
    screening: bool = True


class Minutes(_Strict):
    """Minutes an analyst spends on a case: ``base + per_transaction * transactions``, within
    ``[base, max]``. An assumption, stated as such wherever a per-hour figure is reported."""

    base: float = Field(default=15.0, gt=0)
    per_transaction: float = Field(default=1.5, ge=0)
    max: float = Field(default=90.0, gt=0)

    @model_validator(mode="after")
    def _bounded(self) -> "Minutes":
        if self.max < self.base:
            raise ValueError("max must be at least base")
        return self

    def of(self, transactions: float) -> float:
        return float(min(self.max, self.base + self.per_transaction * transactions))


class Capacity(_Strict):
    """Cases the analysts review per day: one value for the reported operating point and a grid
    for the workload curves. A review point shorter than a day (a split that starts or ends
    inside one) gets the capacity in proportion to its hours, rounded up."""

    cases_per_day: int = Field(default=100, ge=1)
    grid: list[int] = Field(
        default=[10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000], min_length=2
    )
    minutes: Minutes = Minutes()
    hours_per_analyst_day: float = Field(default=6.0, gt=0)

    @field_validator("grid")
    @classmethod
    def _increasing(cls, grid: list[int]) -> list[int]:
        if any(b <= a for a, b in pairwise(grid)) or grid[0] < 1:
            raise ValueError("grid values must be positive and strictly increasing")
        return grid

    @model_validator(mode="after")
    def _on_grid(self) -> "Capacity":
        if self.cases_per_day not in self.grid:
            raise ValueError(f"cases_per_day = {self.cases_per_day} is not one of the grid")
        return self


class Combiner(_Strict):
    """L2-penalised logistic regression on standardised case features, fitted on validation;
    the penalty is chosen by leave-one-review-day-out average precision on validation."""

    l2_grid: list[float] = Field(default=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0], min_length=1)
    max_iterations: int = Field(default=50, ge=1)

    @field_validator("l2_grid")
    @classmethod
    def _positive(cls, grid: list[float]) -> list[float]:
        if any(v <= 0 for v in grid):
            raise ValueError("penalties must be positive")
        return grid


class Strategy(_Strict):
    """A way to fill the queue: the triggers whose cases it considers, and how it ranks them."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str
    triggers: list[Trigger] = Field(min_length=1)
    features: list[FeatureGroup] = []
    score: FixedScore | None = None
    ablation: bool = False

    @model_validator(mode="after")
    def _one_ranking(self) -> "Strategy":
        if bool(self.features) == (self.score is not None):
            raise ValueError(f"strategy {self.id}: give either features or score, not both")
        if len(set(self.triggers)) != len(self.triggers):
            raise ValueError(f"strategy {self.id}: repeated trigger")
        return self

    @property
    def fitted(self) -> bool:
        return bool(self.features)


class Reasons(_Strict):
    cases_per_day: int = Field(default=500, ge=1)
    transactions_per_case: int = Field(default=3, ge=1)
    shap_features: int = Field(default=3, ge=1)


class Settings(_Strict):
    version: Literal[1]
    model_run: str | None = None
    gnn_run: str | None = None
    triggers: Triggers = Triggers()
    capacity: Capacity = Capacity()
    combiner: Combiner = Combiner()
    strategies: list[Strategy] = Field(min_length=1)
    queue_strategy: str
    random_repeats: int = Field(default=20, ge=1)
    seed: int = 42
    reasons: Reasons = Reasons()

    @model_validator(mode="after")
    def _consistent(self) -> "Settings":
        ids = [s.id for s in self.strategies]
        if len(set(ids)) != len(ids):
            raise ValueError("strategy ids must be unique")
        if self.queue_strategy not in ids:
            raise ValueError(f"queue_strategy {self.queue_strategy!r} is not a strategy")
        if self.strategy(self.queue_strategy).ablation:
            raise ValueError("the queue strategy cannot be an ablation")
        return self

    def strategy(self, strategy_id: str) -> Strategy:
        return next(s for s in self.strategies if s.id == strategy_id)

    @property
    def uses_gnn(self) -> bool:
        return any("gnn" in s.features for s in self.strategies)

    def case_digest(self) -> str:
        """A digest of what the case table depends on (the triggers), to catch a stale table."""
        text = json.dumps(self.triggers.model_dump(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_settings(path: Path = DEFAULT_SETTINGS_FILE) -> Settings:
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise SettingsError(f"cannot read {path}: {error}") from error
    try:
        return Settings.model_validate(document)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '(file)'}: {e['msg']}" for e in error.errors()
        )
        raise SettingsError(f"{path}: {problems}") from error
