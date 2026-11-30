"""The investigation service's request and response models (its OpenAPI schema).

Records of the graph carry more properties than the ones named here (every published field of
a transfer, every signal of a case): the models name the fields a client relies on and keep
the others (``extra="allow"``).
"""

from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Open(BaseModel):
    model_config = ConfigDict(extra="allow")


# Graph records ------------------------------------------------------------------------------


class Transfer(Open):
    transaction_id: str
    source: str = Field(description="sender account key, <bank id>:<account>")
    target: str = Field(description="receiver account key")
    minute: int = Field(description="minutes since 1970-01-01 (the data's clock, UTC)")
    time: str | None = None
    amount_paid: float | None = None
    payment_currency: str | None = None
    amount_received: float | None = None
    receiving_currency: str | None = None
    payment_format: str | None = None
    amount_usd: float | None = None
    split: str | None = None
    score: float | None = Field(None, description="the LightGBM champion's batch score")
    rule_alerts: list[str] | None = None
    laundering: bool | None = Field(None, description="ground truth of the simulator")
    attempt_id: int | None = None
    typology: str | None = None


class AccountNode(Open):
    key: str
    high_degree: bool | None = None
    focus: bool = False


class Subgraph(BaseModel):
    nodes: list[AccountNode]
    edges: list[Transfer]
    truncated: bool = False


class Reason(Open):
    kind: str
    code: str
    text: str
    value: float | None = None
    contribution: float | None = None
    transaction_id: str | None = None


class CaseSummary(Open):
    case_id: str
    account_key: str
    split: str
    review_day: str
    rank: int | None = None
    priority: float | None = None
    within_capacity: bool | None = None
    minutes: float | None = None
    model_max: float | None = None
    transactions: int | None = None
    typologies: list[str] = Field(
        default_factory=list, description="typologies of the laundering it holds (labels)"
    )
    label_laundering: bool | None = Field(None, description="ground truth of the simulator")
    reasons: list[Reason] | None = None


class Alert(Open):
    alert_id: str
    scenario_id: str | None = None
    unit: str | None = None
    severity: str | None = None
    score: float | None = None
    source: str | None = None
    time: str | None = None


class CaseDetail(BaseModel):
    case: CaseSummary
    account: dict[str, Any]
    transfers: list[Transfer]
    alerts: list[Alert]


class QueueDay(Open):
    review_day: str
    cases: int
    within_capacity: int
    minutes: float | None = None


class Queue(BaseModel):
    dataset: str
    split: str
    day: str | None
    cases_per_day: int | None = None
    cases: list[CaseSummary]


class AccountDetail(BaseModel):
    account: dict[str, Any]
    entity: dict[str, Any] | None
    bank: dict[str, Any] | None
    cases: list[dict[str, Any]]
    alerts: list[Alert]
    attempts: list[dict[str, Any]]
    activity: dict[str, Any]


class Paths(BaseModel):
    paths: list[list[Transfer]]
    subgraph: Subgraph


class FanCounterparty(Open):
    direction: Literal["in", "out"]
    counterparty: str
    transfers: int
    usd: float
    sample: list[Transfer]


class Fan(BaseModel):
    case_id: str
    subject: str
    fan_in: int
    fan_out: int
    counterparties: list[FanCounterparty]
    subgraph: Subgraph


class SharedAccount(Open):
    account: str
    shared_counterparties: int
    counterparties: list[str]


class Shared(BaseModel):
    account: str
    accounts: list[SharedAccount]
    subgraph: Subgraph


class CaseSubgraph(BaseModel):
    case: CaseSummary
    subject: str
    alerts: list[Alert]
    subgraph: Subgraph


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    dataset: str
    mode: str
    version: str
    graph: dict[str, Any]
    scorer: dict[str, Any] | None


# Scoring ------------------------------------------------------------------------------------


class TransferIn(BaseModel):
    """A transfer as it arrives: the published fields, amounts as decimals."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=128)
    timestamp: str = Field(
        description="YYYY-MM-DDTHH:MM, the data's clock (UTC)", examples=["2022-09-09T10:15"]
    )
    sender_bank_id: int = Field(ge=0)
    sender_account: str = Field(min_length=1, max_length=64)
    receiver_bank_id: int = Field(ge=0)
    receiver_account: str = Field(min_length=1, max_length=64)
    amount_paid: str = Field(description="a decimal number, as text or a number")
    payment_currency: str
    amount_received: str
    receiving_currency: str
    payment_format: str

    @field_validator("amount_paid", "amount_received", mode="before")
    @classmethod
    def decimal_text(cls, value: Any) -> str:
        try:
            number = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError("not a decimal number") from error
        if not number.is_finite() or number < 0:
            raise ValueError("must be a finite, non-negative amount")
        return str(value)

    @field_validator("timestamp")
    @classmethod
    def minute_text(cls, value: str) -> str:
        from datetime import datetime

        try:
            moment = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError("not an ISO time (YYYY-MM-DDTHH:MM)") from error
        if moment.second or moment.microsecond:
            raise ValueError("transfers are timed to the minute")
        return moment.strftime("%Y-%m-%dT%H:%M")


class Contribution(BaseModel):
    feature: str
    description: str
    value: float | None
    shown: str
    contribution: float


class ScoreOut(BaseModel):
    transaction_id: str
    time: str
    sender: str
    receiver: str
    amount_usd: float | None
    score: float
    operating_point: str
    threshold: float
    alert: bool
    decisions: dict[str, bool]
    rule_hits: list[str]
    reasons: list[dict[str, Any]]
    contributions: list[Contribution] | None = None


class ScoreBatchIn(BaseModel):
    transfers: list[TransferIn] = Field(min_length=1, max_length=10_000)


class ScoreBatchOut(BaseModel):
    results: list[ScoreOut]
