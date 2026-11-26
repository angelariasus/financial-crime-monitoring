"""Alert prioritisation under analyst capacity: rank the cases, fill the daily queue, measure.

``fincrime prioritise --dataset <name>`` reads ``gold/cases`` (``fincrime cases``) and
``config/prioritisation.yaml`` and answers the monitoring question: out of the day's cases,
which should the analysts review, and how much laundering do they find per hour?

1. **Combined score.** For each fitted strategy, an L2-penalised logistic regression on the
   standardised features of its feature groups predicts the *case label* (the case holds at
   least one laundering transaction of its day). It is fitted on the **validation split only**:
   the penalty is chosen by leave-one-review-day-out average precision on validation, then the
   model is refitted on all of validation. ``model`` ranks by the champion's highest score
   alone and ``random`` in random order, without fitting.
2. **Queue.** Test and the tail are scored once with the fitted combiners. Each review day the
   analysts review the first ``capacity`` cases of the day's queue (fewer on a review point
   shorter than a day, in proportion to its hours, rounded up); cases left over are not
   carried to the next day (an assumption: the next day's case of the same account holds its
   new activity). Ties are broken by case id.
3. **Capacity metrics**, by strategy, split and capacity: cases reviewed and their precision;
   the laundering transactions (count and US dollars), accounts and attempts reached; analyst
   hours at the minutes-per-case assumption, and laundering found per analyst hour. A
   laundering transaction is *reached* when a reviewed case holds it (one of its ends'
   cases); an account when one of its reviewed cases holds laundering; an attempt when one of
   its transactions is reached; ``untyped`` laundering (in no attempt) is scored on its
   transactions. Every denominator is the whole split, so recall includes what no case holds.
4. **Reason codes** for the queue's first cases of each day (``fincrime.reasons``).

Labels are read in this order: validation (to fit), then, after every combiner is fixed and
the queue of every split is written, test and the tail (to measure). A test flips the test and
tail labels and checks that the fitted combiners and the queue do not change.

Outputs, under ``gold/prioritisation/<run>/``: ``queue/<split>.parquet`` (every case of the
queue strategy with its scores, rank, capacity flag, minutes and reasons), ``metrics.json``
and ``shap/`` (SHAP values computed for the reasons, reused by a rerun).
"""

import json
import logging
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime import metrics, reasons
from fincrime.datasets import DatasetPaths
from fincrime.queue_settings import Settings, Strategy
from fincrime.scenarios import TYPOLOGIES, UNTYPED, RuleSet
from fincrime.splits import TAIL, TEST, VALIDATION

log = logging.getLogger(__name__)

PRIORITY_SPLITS = (VALIDATION, TEST, TAIL)
EPS = 1e-6
FLAT_COLUMNS = (
    "case_id",
    "split",
    "account_key",
    "review_day",
    "review_time",
    "trigger_rules",
    "trigger_model",
    "trigger_screening",
    "transactions",
    "sent",
    "received",
    "usd_sent",
    "usd_received",
    "counterparties",
    "rule_alerts",
    "rule_scenarios",
    "rule_severity",
    "model_max",
    "model_top3_mean",
    "model_flagged",
    "screening_screened",
    "screening_alert",
    "screening_score",
    "screening_list",
    "screening_uid",
)
OPTIONAL_COLUMNS = ("gnn_max", "stack_max")
FEATURE_LABELS = {
    "rule_alerts": "rule alerts (log)",
    "rule_scenarios": "rule scenarios alerting",
    "rule_severity": "highest rule severity",
    "model_max": "highest LightGBM score (logit)",
    "model_top3_mean": "mean of the three highest LightGBM scores (logit)",
    "model_flagged": "transactions over the model trigger (log)",
    "transactions": "transactions of the day (log)",
    "usd": "US dollars moved (log)",
    "counterparties": "counterparties (log)",
    "sent_share": "share of the day's transfers sent",
    "screening_alert": "sanctions screening hit",
    "screening_score": "screening score",
    "gnn_max": "highest GNN score (logit)",
    "stack_max": "highest stacked LightGBM+GNN score (logit)",
}


class PrioritisationError(RuntimeError):
    """The queue cannot be built (no cases, stale cases, a strategy without its inputs)."""


# Inputs --------------------------------------------------------------------------------------


def read_summary(paths: DatasetPaths) -> dict[str, Any]:
    if not paths.cases_summary.exists():
        raise PrioritisationError(
            f"{paths.cases_summary} not found; run: fincrime cases --dataset ..."
        )
    return json.loads(paths.cases_summary.read_text(encoding="utf-8"))


def read_cases(paths: DatasetPaths, split: str, scenario_ids: Sequence[str]) -> pd.DataFrame:
    """The flat columns of a split's cases, sorted by case id (the tie-break order)."""
    location = paths.cases_table("cases") / f"split={split}"
    if not location.exists():
        return pd.DataFrame(columns=[*FLAT_COLUMNS])
    dataset = pds.dataset(location, format="parquet")
    available = set(dataset.schema.names)
    columns = [c for c in FLAT_COLUMNS if c != "split" and c in available]
    columns += [f"rule_{s}" for s in scenario_ids if f"rule_{s}" in available]
    columns += [c for c in OPTIONAL_COLUMNS if c in available]
    frame = dataset.to_table(columns=columns).to_pandas()
    frame.insert(1, "split", split)
    return frame.sort_values("case_id", kind="stable").reset_index(drop=True)


def read_nested(paths: DatasetPaths, split: str, case_ids: Sequence[str]) -> pd.DataFrame:
    """``rule_hits`` and ``model_top_transactions`` of the given cases, by case id."""
    location = paths.cases_table("cases") / f"split={split}"
    table = pds.dataset(location, format="parquet").to_table(
        columns=["case_id", "rule_hits", "model_top_transactions"],
        filter=pc.field("case_id").isin(pa.array(list(case_ids))),
    )
    return table.to_pandas().set_index("case_id")


def _label_table(paths: DatasetPaths, name: str, split: str) -> pd.DataFrame:
    location = paths.cases_table("labels") / name / f"split={split}"
    if not location.exists():
        return pd.DataFrame()
    return pds.dataset(location, format="parquet").to_table().to_pandas()


@dataclass
class SplitLabels:
    """What the evaluation of one split needs: case labels, laundering, links, attempts."""

    case_label: np.ndarray  # aligned with the split's cases
    laundering: pd.DataFrame
    link_case: np.ndarray  # index into the split's cases
    link_tx: np.ndarray  # index into laundering
    attempt_tx: np.ndarray
    attempt_id: np.ndarray  # dense attempt index
    attempt_typology: list[str]

    @property
    def accounts(self) -> int:
        ends = pd.concat([self.laundering["sender_key"], self.laundering["receiver_key"]])
        return int(ends.nunique())


def read_labels(paths: DatasetPaths, split: str, cases: pd.DataFrame) -> SplitLabels:
    labelled = _label_table(paths, "cases", split)
    laundering = _label_table(paths, "laundering", split)
    links = _label_table(paths, "links", split)
    attempts = _label_table(paths, "attempts", split)
    position = pd.Series(np.arange(len(cases)), index=cases["case_id"])
    label = np.zeros(len(cases), dtype=bool)
    if not labelled.empty:
        known = labelled.set_index("case_id")["is_laundering"]
        aligned = known.reindex(cases["case_id"]).fillna(False).to_numpy(dtype=bool)
        label = aligned
    if laundering.empty:
        laundering = pd.DataFrame(
            columns=["transaction_id", "sender_key", "receiver_key", "amount_usd", "typed"]
        )
    laundering = laundering.sort_values("transaction_id").reset_index(drop=True)
    tx_index = pd.Series(np.arange(len(laundering)), index=laundering["transaction_id"])
    if links.empty:
        link_case = link_tx = np.zeros(0, dtype=np.int64)
    else:
        links = links[links["case_id"].isin(position.index)]
        link_case = position.loc[links["case_id"]].to_numpy(dtype=np.int64)
        link_tx = tx_index.loc[links["transaction_id"]].to_numpy(dtype=np.int64)
    if attempts.empty:
        attempt_tx = attempt_id = np.zeros(0, dtype=np.int64)
        typology: list[str] = []
    else:
        attempts = attempts[attempts["transaction_id"].isin(tx_index.index)]
        codes, uniques = pd.factorize(attempts["attempt_id"], sort=True)
        attempt_tx = tx_index.loc[attempts["transaction_id"]].to_numpy(dtype=np.int64)
        attempt_id = codes.astype(np.int64)
        first = attempts.groupby("attempt_id")["typology"].first()
        typology = [str(first.loc[u]) for u in uniques]
    return SplitLabels(label, laundering, link_case, link_tx, attempt_tx, attempt_id, typology)


# Features and the combiner -------------------------------------------------------------------


def _logit(values: Any) -> np.ndarray:
    p = np.clip(np.asarray(values, dtype=np.float64), EPS, 1 - EPS)
    p = np.where(np.isnan(p), EPS, p)
    return np.log(p / (1 - p))


def _log1p(values: Any) -> np.ndarray:
    return np.log1p(np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0).clip(min=0))


def group_features(
    cases: pd.DataFrame, group: str, scenario_ids: Sequence[str]
) -> dict[str, np.ndarray]:
    """The transformed features of one group, by name."""
    if group == "rules":
        out = {
            f"rule_{s}": np.nan_to_num(cases[f"rule_{s}"].to_numpy(dtype=np.float64))
            for s in scenario_ids
        }
        out["rule_alerts"] = _log1p(cases["rule_alerts"])
        out["rule_scenarios"] = cases["rule_scenarios"].to_numpy(dtype=np.float64)
        out["rule_severity"] = cases["rule_severity"].to_numpy(dtype=np.float64)
        return out
    if group == "model":
        return {
            "model_max": _logit(cases["model_max"]),
            "model_top3_mean": _logit(cases["model_top3_mean"]),
            "model_flagged": _log1p(cases["model_flagged"]),
        }
    if group == "activity":
        n = cases["transactions"].to_numpy(dtype=np.float64)
        sent = cases["sent"].to_numpy(dtype=np.float64)
        return {
            "transactions": _log1p(n),
            "usd": _log1p(cases["usd_sent"].fillna(0) + cases["usd_received"].fillna(0)),
            "counterparties": _log1p(cases["counterparties"]),
            "sent_share": np.divide(sent, n, out=np.full_like(n, 0.5), where=n > 0),
        }
    if group == "screening":
        return {
            "screening_alert": cases["screening_alert"].fillna(False).to_numpy(dtype=np.float64),
            "screening_score": np.nan_to_num(
                cases["screening_score"].to_numpy(dtype=np.float64), nan=0.0
            ),
        }
    if group == "gnn":
        missing = [c for c in OPTIONAL_COLUMNS if c not in cases.columns]
        if missing:
            raise PrioritisationError(
                f"the gnn features need {', '.join(missing)} in the cases; run"
                " fincrime cases with a GNN run (gold/gnn)"
            )
        return {"gnn_max": _logit(cases["gnn_max"]), "stack_max": _logit(cases["stack_max"])}
    raise PrioritisationError(f"unknown feature group {group!r}")


def feature_matrix(
    cases: pd.DataFrame, groups: Sequence[str], scenario_ids: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    columns: dict[str, np.ndarray] = {}
    for group in groups:
        columns.update(group_features(cases, group, scenario_ids))
    names = list(columns)
    if not len(cases):
        return np.zeros((0, len(names))), names
    return np.column_stack([columns[n] for n in names]), names


def fit_logistic(
    X: np.ndarray, y: np.ndarray, l2: float, max_iterations: int = 50
) -> tuple[np.ndarray, float]:
    """Weights and intercept minimising the mean log-loss plus ``l2 / 2 * |w|^2`` (Newton's
    method with step halving; the intercept is not penalised)."""
    n, p = X.shape
    y = np.asarray(y, dtype=np.float64)
    Xb = np.column_stack([np.ones(n), X])
    prior = np.clip(y.mean() if n else 0.5, EPS, 1 - EPS)
    beta = np.zeros(p + 1)
    beta[0] = math.log(prior / (1 - prior))
    penalty = np.r_[0.0, np.full(p, l2)]

    def objective(b: np.ndarray) -> float:
        z = Xb @ b
        loss = np.mean(np.logaddexp(0.0, z) - y * z)
        return float(loss + 0.5 * np.sum(penalty * b * b))

    current = objective(beta)
    for _ in range(max_iterations):
        z = Xb @ beta
        prob = 1.0 / (1.0 + np.exp(-z))
        gradient = Xb.T @ (prob - y) / n + penalty * beta
        weight = prob * (1 - prob)
        hessian = (Xb * weight[:, None]).T @ Xb / n + np.diag(penalty + 1e-12)
        step = np.linalg.solve(hessian, gradient)
        size = 1.0
        while size > 1e-6:
            candidate = beta - size * step
            value = objective(candidate)
            if value <= current:
                break
            size /= 2
        else:
            break
        improvement = current - value
        beta, current = candidate, value
        if improvement < 1e-10:
            break
    return beta[1:], float(beta[0])


@dataclass
class Combiner:
    """A fitted logistic combiner: standardisation, weights and the penalty search."""

    names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float
    l2: float
    search: list[dict[str, Any]]
    fitted_on: dict[str, Any]

    def standardise(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return self.standardise(X) @ self.weights + self.intercept

    def score(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds(X)))

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Each feature's term of the log-odds, against the average validation case."""
        return self.standardise(X) * self.weights

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": self.names,
            "l2": self.l2,
            "intercept": self.intercept,
            "coefficients": dict(zip(self.names, self.weights.tolist(), strict=True)),
            "mean": dict(zip(self.names, self.mean.tolist(), strict=True)),
            "scale": dict(zip(self.names, self.scale.tolist(), strict=True)),
            "search": self.search,
            "fitted_on": self.fitted_on,
        }


def fit_combiner(
    X: np.ndarray,
    y: np.ndarray,
    days: np.ndarray,
    l2_grid: Sequence[float],
    names: Sequence[str],
    max_iterations: int = 50,
) -> Combiner:
    """Choose the penalty by leave-one-day-out average precision, then fit on every day."""
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0 or y.sum() == 0:
        raise PrioritisationError("no laundering case in the fitting split")
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = (X - mean) / scale
    distinct = [d for d in np.unique(days) if y[days == d].sum() > 0 and (days != d).any()]
    search = []
    for l2 in l2_grid:
        per_day = {}
        for d in distinct:
            train, held = days != d, days == d
            if y[train].sum() == 0:
                continue
            w, b = fit_logistic(Z[train], y[train], l2, max_iterations)
            per_day[str(d)] = metrics.average_precision(y[held], Z[held] @ w + b)
        values = [v for v in per_day.values() if v is not None]
        search.append(
            {"l2": l2, "mean_ap": float(np.mean(values)) if values else None, "by_day": per_day}
        )
    scored = [s for s in search if s["mean_ap"] is not None]
    # The best mean AP; among equal ones the strongest penalty.
    best = max(scored, key=lambda s: (s["mean_ap"], s["l2"]))["l2"] if scored else l2_grid[0]
    w, b = fit_logistic(Z, y, best, max_iterations)
    return Combiner(
        names=list(names),
        mean=mean,
        scale=scale,
        weights=w,
        intercept=b,
        l2=float(best),
        search=search,
        fitted_on={"cases": len(y), "laundering_cases": int(y.sum()), "days": len(distinct)},
    )


def in_universe(cases: pd.DataFrame, strategy: Strategy) -> np.ndarray:
    mask = np.zeros(len(cases), dtype=bool)
    for trigger in strategy.triggers:
        mask |= cases[f"trigger_{trigger}"].fillna(False).to_numpy(dtype=bool)
    return mask


# Capacity ------------------------------------------------------------------------------------


def capacity_per_point(cases_per_day: int, hours: Sequence[float]) -> np.ndarray:
    """Cases reviewable at each review point: the daily capacity in proportion to its hours,
    rounded up."""
    return np.array([math.ceil(cases_per_day * h / 24 - 1e-9) for h in hours], dtype=np.int64)


def rank_within_day(day: np.ndarray, score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """0-based rank of each case in its day's queue (highest score first, ties by row order);
    -1 outside ``mask``."""
    rank = np.full(len(day), -1, dtype=np.int64)
    rows = np.flatnonzero(mask)
    if not len(rows):
        return rank
    order = rows[np.lexsort((rows, -score[rows], day[rows]))]
    sorted_days = day[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_days)) + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    rank[order] = np.arange(len(order)) - first
    return rank


def reviewed_mask(rank: np.ndarray, day: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    return (rank >= 0) & (rank < capacity[day])


@dataclass
class SplitData:
    """One split's cases as arrays, for the capacity metrics."""

    split: str
    cases: pd.DataFrame
    day: np.ndarray
    hours: list[float]
    minutes: np.ndarray
    account: np.ndarray
    labels: SplitLabels | None = None
    universes: dict[str, np.ndarray] = field(default_factory=dict)


def case_minutes(transactions: np.ndarray, settings: Settings) -> np.ndarray:
    m = settings.capacity.minutes
    return np.minimum(m.max, m.base + m.per_transaction * np.asarray(transactions, dtype=float))


def outcome(data: SplitData, reviewed: np.ndarray) -> dict[str, Any]:
    """What the analysts reach when they review ``reviewed`` (see the module docstring)."""
    lab = data.labels
    assert lab is not None
    laundering = lab.laundering
    n_tx = len(laundering)
    reached = np.zeros(n_tx, dtype=bool)
    if len(lab.link_case):
        reached[lab.link_tx[reviewed[lab.link_case]]] = True
    usd = laundering["amount_usd"].to_numpy(dtype=np.float64) if n_tx else np.zeros(0)
    typed = laundering["typed"].to_numpy(dtype=bool) if n_tx else np.zeros(0, dtype=bool)
    hit_cases = reviewed & lab.case_label
    accounts_reached = int(np.unique(data.account[hit_cases]).size)
    attempts = int(lab.attempt_id.max() + 1) if len(lab.attempt_id) else 0
    found = np.zeros(attempts, dtype=bool)
    if len(lab.attempt_tx):
        found[lab.attempt_id[reached[lab.attempt_tx]]] = True
    by_typology: dict[str, float | None] = {}
    typology = np.array(lab.attempt_typology, dtype=object)
    for t in TYPOLOGIES:
        present = typology == t
        by_typology[t] = float(found[present].mean()) if present.any() else None
    untyped = ~typed
    by_typology[UNTYPED] = float(reached[untyped].mean()) if untyped.any() else None
    hours = float(data.minutes[reviewed].sum() / 60)
    n_reviewed = int(reviewed.sum())
    n_found = int(reached.sum())
    usd_found = float(usd[reached].sum())
    return {
        "reviewed": n_reviewed,
        "laundering_cases": int(hit_cases.sum()),
        "precision": hit_cases.sum() / n_reviewed if n_reviewed else None,
        "laundering_transactions": n_found,
        "laundering_usd": usd_found,
        "recall_transactions": n_found / n_tx if n_tx else None,
        "recall_usd": usd_found / usd.sum() if n_tx and usd.sum() > 0 else None,
        "accounts_reached": accounts_reached,
        "recall_accounts": accounts_reached / lab.accounts if lab.accounts else None,
        "attempts_reached": int(found.sum()),
        "recall_attempts": float(found.mean()) if attempts else None,
        "recall_untyped": by_typology[UNTYPED],
        "typology_recall": by_typology,
        "hours": hours,
        "transactions_per_hour": n_found / hours if hours else None,
        "usd_per_hour": usd_found / hours if hours else None,
        "laundering_cases_per_hour": int(hit_cases.sum()) / hours if hours else None,
    }


def _mean_outcomes(outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The mean of several outcomes, field by field (the random strategy's expectation)."""
    first = outcomes[0]
    out: dict[str, Any] = {}
    for key, value in first.items():
        if isinstance(value, dict):
            out[key] = {
                k: (
                    None
                    if any(o[key][k] is None for o in outcomes)
                    else float(np.mean([o[key][k] for o in outcomes]))
                )
                for k in value
            }
        elif value is None or any(o[key] is None for o in outcomes):
            out[key] = None
        else:
            out[key] = float(np.mean([o[key] for o in outcomes]))
    return out


def capacity_curve(
    data: SplitData,
    scores: Sequence[np.ndarray],
    universe: np.ndarray,
    settings: Settings,
) -> dict[str, Any]:
    """Outcomes at every capacity of the grid and with unlimited capacity (the ceiling).

    ``scores`` holds one score array, or one per repeat (the random strategy): the outcome is
    then the mean over repeats.
    """
    ranks = [rank_within_day(data.day, s, universe) for s in scores]
    points = []
    hours_per_analyst = settings.capacity.hours_per_analyst_day
    days = sum(data.hours) / 24
    for k in settings.capacity.grid:
        capacity = capacity_per_point(k, data.hours)
        result = _mean_outcomes(
            [outcome(data, reviewed_mask(r, data.day, capacity)) for r in ranks]
        )
        result["cases_per_day"] = k
        result["analysts"] = result["hours"] / hours_per_analyst / days if days else None
        points.append(result)
    ceiling = outcome(data, universe)
    return {"capacity": points, "ceiling": ceiling}


# Strategies ----------------------------------------------------------------------------------


def strategy_scores(
    strategy: Strategy,
    cases: pd.DataFrame,
    combiner: Combiner | None,
    scenario_ids: Sequence[str],
    rng: np.random.Generator | None = None,
    repeats: int = 1,
) -> list[np.ndarray]:
    if strategy.score == "random":
        assert rng is not None
        return [rng.random(len(cases)) for _ in range(repeats)]
    if strategy.score == "model_max":
        return [np.nan_to_num(cases["model_max"].to_numpy(dtype=np.float64), nan=0.0)]
    assert combiner is not None
    X, _ = feature_matrix(cases, strategy.features, scenario_ids)
    return [combiner.score(X)]


def _day_index(cases: pd.DataFrame, points: Sequence[Mapping[str, Any]]) -> np.ndarray:
    position = {p["day"]: i for i, p in enumerate(points)}
    days = pd.to_datetime(cases["review_day"]).dt.strftime("%Y-%m-%d")
    index = days.map(position)
    if index.isna().any():
        raise PrioritisationError("a case's review day is not a review point of its split")
    return index.to_numpy(dtype=np.int64)


def split_data(
    paths: DatasetPaths,
    split: str,
    summary: Mapping[str, Any],
    settings: Settings,
    scenario_ids: Sequence[str],
) -> SplitData:
    cases = read_cases(paths, split, scenario_ids)
    points = summary["review_points"].get(split, [])
    account_codes, _ = pd.factorize(cases["account_key"])
    data = SplitData(
        split=split,
        cases=cases,
        day=_day_index(cases, points) if len(cases) else np.zeros(0, dtype=np.int64),
        hours=[p["hours"] for p in points],
        minutes=case_minutes(cases["transactions"].to_numpy(), settings),
        account=account_codes.astype(np.int64),
    )
    for s in settings.strategies:
        data.universes[s.id] = in_universe(cases, s)
    return data


def available_strategies(settings: Settings, cases: pd.DataFrame) -> list[Strategy]:
    """The strategies whose inputs exist (the gnn ablation needs GNN scores in the cases)."""
    out = []
    for s in settings.strategies:
        if "gnn" in s.features and any(c not in cases.columns for c in OPTIONAL_COLUMNS):
            log.warning("skipping strategy %s: the cases have no GNN scores", s.id)
            continue
        out.append(s)
    return out


# Queue and reasons ---------------------------------------------------------------------------


def _feature_label(name: str, ruleset: RuleSet) -> str:
    if name.startswith("rule_") and name not in FEATURE_LABELS:
        scenario_id = name[len("rule_") :]
        try:
            return f"{ruleset.scenario(scenario_id).name} (rule strength)"
        except KeyError:
            return name
    return FEATURE_LABELS.get(name, name)


def queue_frame(
    data: SplitData,
    settings: Settings,
    scores: Mapping[str, np.ndarray],
    queue_rank: np.ndarray,
    explained: Mapping[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    """The queue strategy's cases of a split, ordered by review day and rank."""
    strategy = settings.queue_strategy
    universe = data.universes[strategy]
    capacity = capacity_per_point(settings.capacity.cases_per_day, data.hours)
    c = data.cases
    frame = pd.DataFrame(
        {
            "case_id": c["case_id"],
            "split": data.split,
            "account_key": c["account_key"],
            "review_day": pd.to_datetime(c["review_day"]).dt.date,
            "review_time": c["review_time"],
            "rank": queue_rank + 1,
            "priority": scores[strategy],
            "within_capacity": reviewed_mask(queue_rank, data.day, capacity),
            "minutes": data.minutes,
            "trigger_rules": c["trigger_rules"],
            "trigger_model": c["trigger_model"],
            "trigger_screening": c["trigger_screening"],
            "transactions": c["transactions"],
            "usd_sent": c["usd_sent"],
            "usd_received": c["usd_received"],
            "counterparties": c["counterparties"],
            "rule_alerts": c["rule_alerts"],
            "rule_scenarios": c["rule_scenarios"],
            "model_max": c["model_max"],
            "screening_alert": c["screening_alert"],
        }
    )
    for name, values in scores.items():
        if name != strategy:
            mask = data.universes[name]
            frame[f"score_{name}"] = np.where(mask, values, np.nan)
    frame = frame[universe]
    frame["explained"] = frame["case_id"].isin(list(explained))
    frame["reasons"] = [explained.get(i, []) for i in frame["case_id"]]
    frame["reason_summary"] = [reasons.summary_text(r) for r in frame["reasons"]]
    return frame.sort_values(["review_day", "rank"], kind="stable").reset_index(drop=True)


def write_queue(frame: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    fields = [
        pa.field("reasons", reasons.REASON_TYPE) if f.name == "reasons" else f for f in table.schema
    ]
    table = table.cast(pa.schema(fields))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def explain_cases(
    paths: DatasetPaths,
    data: SplitData,
    rows: np.ndarray,
    combiner: Combiner | None,
    strategy: Strategy,
    scenario_ids: Sequence[str],
    ruleset: RuleSet,
    settings: Settings,
    model_run: str,
    screening_threshold: float | None,
    cache: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Reason codes of the cases at ``rows`` of a split (see ``fincrime.reasons``)."""
    if not len(rows):
        return {}, {"cases": 0, "transactions": 0, "reused_from_model_run": 0, "computed": 0}
    cases = data.cases.iloc[rows]
    nested = read_nested(paths, data.split, cases["case_id"].tolist())
    tops = {cid: list(nested.at[cid, "model_top_transactions"]) for cid in nested.index}
    ids = sorted({t["transaction_id"] for top in tops.values() for t in top})
    shap, values, info = reasons.shap_values(paths, model_run, data.split, ids, cache)
    names = [c[len("shap_") :] for c in shap.columns if c.startswith("shap_") and c != "shap_bias"]
    stored = {t["transaction_id"]: t["score"] for top in tops.values() for t in top}
    if len(shap):
        diff = np.abs(shap["score"].to_numpy(float) - np.array([stored[i] for i in shap.index]))
        info["max_score_difference"] = float(diff.max())
    codes = reasons.read_codes(paths)
    contributions = None
    labels: dict[str, str] = {}
    if combiner is not None:
        X, feature_names = feature_matrix(cases, strategy.features, scenario_ids)
        contributions = combiner.contributions(X)
        labels = {n: _feature_label(n, ruleset) for n in feature_names}
    out: dict[str, list[dict[str, Any]]] = {}
    for i, (_, case) in enumerate(cases.iterrows()):
        cid = case["case_id"]
        items: list[dict[str, Any]] = []
        if contributions is not None:
            terms = dict(zip(combiner.names, contributions[i].tolist(), strict=True))
            items += reasons.priority_reasons(terms, labels)
        hits = list(nested.at[cid, "rule_hits"]) if cid in nested.index else []
        items += reasons.rule_reasons(hits, ruleset)
        items += reasons.screening_reason(case.to_dict(), screening_threshold)
        items += reasons.model_reasons(
            tops.get(cid, []), shap, values, names, codes, settings.reasons.shap_features
        )
        out[cid] = items
    info["cases"] = len(out)
    return out, info


def reason_aggregates(queue: pd.DataFrame, ruleset: RuleSet, k: int = 10) -> dict[str, Any]:
    """Counts over the cases within capacity: which reasons appear, no case shown."""
    within = queue[queue["within_capacity"] & queue["explained"]]
    shap_counts: dict[str, int] = {}
    rule_counts: dict[str, int] = {}
    priority_counts: dict[str, int] = {}
    screening = 0
    for items in within["reasons"]:
        seen_model: set[str] = set()
        for r in items:
            if r["kind"] == "model" and r["code"] != "score":
                seen_model.add(r["code"])
            elif r["kind"] == "rule":
                rule_counts[r["code"]] = rule_counts.get(r["code"], 0) + 1
            elif r["kind"] == "priority":
                priority_counts[r["code"]] = priority_counts.get(r["code"], 0) + 1
            elif r["kind"] == "screening":
                screening += 1
        for code in seen_model:
            shap_counts[code] = shap_counts.get(code, 0) + 1

    def top(counts: Mapping[str, int]) -> list[dict[str, Any]]:
        return [
            {"code": c, "cases": n}
            for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        ]

    return {
        "cases": len(within),
        "shap_features": [
            {**t, "label": reasons.describe_feature(t["code"])} for t in top(shap_counts)
        ],
        "rule_scenarios": top(rule_counts),
        "priority_features": [
            {**t, "label": _feature_label(t["code"], ruleset)} for t in top(priority_counts)
        ],
        "screening_hits": screening,
    }


# The job -------------------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not serialisable: {type(value)}")


def usd_concentration(amounts: pd.Series) -> dict[str, float | None]:
    """Share of a split's laundering dollars in its largest 1, 10 and 1% of transfers: how
    much a dollar recall depends on a few transfers."""
    values = np.sort(np.asarray(amounts, dtype=np.float64))[::-1]
    total = values.sum()
    if not len(values) or total <= 0:
        return {"top_1": None, "top_10": None, "top_1_percent": None}
    one_percent = max(1, math.ceil(len(values) / 100))
    return {
        "top_1": float(values[:1].sum() / total),
        "top_10": float(values[:10].sum() / total),
        "top_1_percent": float(values[:one_percent].sum() / total),
    }


def _screening_threshold(paths: DatasetPaths) -> float | None:
    path = paths.gold_dir / "screening" / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("threshold")


def run_prioritisation(
    paths: DatasetPaths,
    settings: Settings,
    ruleset: RuleSet,
    *,
    run_name: str | None = None,
    splits: Sequence[str] = PRIORITY_SPLITS,
) -> dict[str, Any]:
    """Fit the combiners on validation, write every split's queue, then measure."""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        log.info("%s: %s in %.1f s", paths.dataset, name, timings[name])
        return time.perf_counter()

    summary = read_summary(paths)
    if summary.get("settings_digest") != settings.case_digest():
        raise PrioritisationError(
            "the cases were built with other trigger settings; run: fincrime cases --dataset ..."
        )
    scenario_ids = list(summary["scenarios"])
    splits = [s for s in splits if s in summary["review_points"]]
    if VALIDATION not in splits:
        raise PrioritisationError("the cases have no validation split to fit on")
    run = run_name or f"queue-{datetime.now(UTC):%Y%m%d}"
    run_dir = paths.prioritisation_run_dir(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    read_order: list[str] = []

    # 1. Fit on validation.
    data = {s: split_data(paths, s, summary, settings, scenario_ids) for s in splits}
    step = lap("read_cases", started)
    validation = data[VALIDATION]
    validation.labels = read_labels(paths, VALIDATION, validation.cases)
    read_order.append(f"labels:{VALIDATION}")
    strategies = available_strategies(settings, validation.cases)
    combiners: dict[str, Combiner] = {}
    for s in strategies:
        if not s.fitted:
            continue
        mask = validation.universes[s.id]
        X, names = feature_matrix(validation.cases[mask], s.features, scenario_ids)
        combiners[s.id] = fit_combiner(
            X,
            validation.labels.case_label[mask],
            validation.day[mask],
            settings.combiner.l2_grid,
            names,
            settings.combiner.max_iterations,
        )
        log.info("%s: %s fitted, l2 %g", paths.dataset, s.id, combiners[s.id].l2)
    read_order.append("fit")
    step = lap("fit", step)

    # 2. Score every split once and write the queues (no label of test or the tail yet).
    rng = np.random.default_rng(settings.seed)
    queue_strategy = settings.strategy(settings.queue_strategy)
    scores: dict[str, dict[str, list[np.ndarray]]] = {}
    model_run = summary["model_run"]
    screening_threshold = _screening_threshold(paths)
    reason_info: dict[str, Any] = {}
    reason_counts: dict[str, Any] = {}
    queues: dict[str, pd.DataFrame] = {}
    for split in splits:
        d = data[split]
        scores[split] = {
            s.id: strategy_scores(
                s, d.cases, combiners.get(s.id), scenario_ids, rng, settings.random_repeats
            )
            for s in strategies
        }
        single = {k: v[0] for k, v in scores[split].items() if k != "random"}
        queue_rank = rank_within_day(
            d.day, single[queue_strategy.id], d.universes[queue_strategy.id]
        )
        explain = np.flatnonzero((queue_rank >= 0) & (queue_rank < settings.reasons.cases_per_day))
        explained, reason_info[split] = explain_cases(
            paths,
            d,
            explain,
            combiners.get(queue_strategy.id),
            queue_strategy,
            scenario_ids,
            ruleset,
            settings,
            model_run,
            screening_threshold,
            run_dir / "shap" / f"{split}.parquet",
        )
        queue = queue_frame(d, settings, single, queue_rank, explained)
        write_queue(queue, run_dir / "queue" / f"{split}.parquet")
        queues[split] = queue
        reason_counts[split] = reason_aggregates(queue, ruleset)
        step = lap(f"queue_{split}", step)

    # 3. Measure: the labels of test and the tail are read only now.
    results: dict[str, dict[str, Any]] = {s.id: {} for s in strategies}
    split_facts: dict[str, Any] = {}
    for split in splits:
        d = data[split]
        if d.labels is None:
            d.labels = read_labels(paths, split, d.cases)
            read_order.append(f"labels:{split}")
        lab = d.labels
        typed = lab.laundering["typed"].to_numpy(dtype=bool) if len(lab.laundering) else None
        split_facts[split] = {
            "review_points": summary["review_points"][split],
            "days": sum(p["hours"] for p in summary["review_points"][split]) / 24,
            "transactions": summary["splits"][split]["transactions"],
            "cases": len(d.cases),
            "laundering_cases": int(lab.case_label.sum()),
            "laundering_transactions": len(lab.laundering),
            "laundering_usd": float(lab.laundering["amount_usd"].sum())
            if len(lab.laundering)
            else 0.0,
            "laundering_usd_concentration": usd_concentration(lab.laundering["amount_usd"]),
            "typed": int(typed.sum()) if typed is not None else 0,
            "untyped": int((~typed).sum()) if typed is not None else 0,
            "reachable": int(lab.laundering["reachable"].sum()) if len(lab.laundering) else 0,
            "laundering_accounts": lab.accounts,
            "attempts": int(lab.attempt_id.max() + 1) if len(lab.attempt_id) else 0,
            "attempts_by_typology": {
                t: lab.attempt_typology.count(t) for t in sorted(set(lab.attempt_typology))
            },
            "universe": {
                s.id: {
                    "cases": int(d.universes[s.id].sum()),
                    "cases_per_day": (
                        float(d.universes[s.id].sum() / (sum(d.hours) / 24)) if d.hours else None
                    ),
                    "laundering_cases": int((d.universes[s.id] & lab.case_label).sum()),
                }
                for s in strategies
            },
        }
        for s in strategies:
            results[s.id][split] = capacity_curve(
                d, scores[split][s.id], d.universes[s.id], settings
            )
        step = lap(f"metrics_{split}", step)

    timings["total"] = round(time.perf_counter() - started, 1)
    k = settings.capacity.cases_per_day
    document = {
        "dataset": paths.dataset,
        "run": run,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": settings.model_dump(),
        "cases": {
            key: summary[key]
            for key in (
                "model_run",
                "gnn_run",
                "model_operating_point",
                "model_threshold",
                "high_degree_accounts",
                "high_degree_min_counterparties",
                "screening",
                "screening_trigger",
                "timings_s",
            )
        },
        "screening_threshold": screening_threshold,
        "read_order": read_order,
        "strategies": [{**s.model_dump(), "fitted": s.fitted} for s in strategies],
        "combiners": {sid: c.to_dict() for sid, c in combiners.items()},
        "splits": split_facts,
        "results": results,
        "operating_point": {
            sid: {
                split: next(p for p in r["capacity"] if p["cases_per_day"] == k)
                for split, r in by_split.items()
            }
            for sid, by_split in results.items()
        },
        "reasons": {"by_split": reason_info, "within_capacity": reason_counts},
        "queue": {
            split: {"cases": len(q), "within_capacity": int(q["within_capacity"].sum())}
            for split, q in queues.items()
        },
        "timings_s": timings,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(document, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    paths.latest_prioritisation_file.write_text(json.dumps({"run": run}) + "\n", encoding="utf-8")
    return document


def remove_run(paths: DatasetPaths, run: str) -> None:
    shutil.rmtree(paths.prioritisation_run_dir(run), ignore_errors=True)
