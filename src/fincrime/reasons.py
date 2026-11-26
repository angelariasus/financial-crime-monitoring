"""Reason codes of a case: why it is in the queue and why it ranks where it does.

Each explained case gets a list of reasons, every one a record ``kind``, ``code``, ``text``,
``value``, ``contribution`` and ``transaction_id``:

* ``priority``: the case features that raise its combined score most, as their contribution
  to the logistic combiner's log-odds against the average validation case (exact: the
  combiner is linear in its standardised features);
* ``rule``: each rule scenario that alerted on the case, with the quantity it thresholds, the
  alert threshold and the window;
* ``model``: for the case's highest-scored transactions, the LightGBM champion's score and the
  features that raise it most, as SHAP values (TreeSHAP, LightGBM's ``pred_contrib``) in
  log-odds, with the feature's value. The champion's own SHAP values of test alerts
  (``gold/model/<run>/shap_test``) are reused; the others are computed with the champion's
  model file, unchanged, and every recomputed score is checked against the stored one;
* ``screening``: a sanctions screening hit on the account holder, with the list, entry and
  score (names are assigned synthetically, see ``fincrime.screening_gold``).
"""

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.scenarios import RuleSet

REASON_TYPE = pa.list_(
    pa.struct(
        [
            ("kind", pa.string()),
            ("code", pa.string()),
            ("text", pa.string()),
            ("value", pa.float64()),
            ("contribution", pa.float64()),
            ("transaction_id", pa.string()),
        ]
    )
)

_OWN = {
    "amount_usd": "amount in US dollars",
    "log_amount_usd": "amount in US dollars (log10)",
    "payment_format": "payment format",
    "payment_currency": "currency paid",
    "receiving_currency": "currency received",
    "cross_bank": "sender and receiver at different banks",
    "cross_currency": "paid and received in different currencies",
    "self_transfer": "transfer to the same account",
    "hour": "hour of the day",
    "weekday": "day of the week",
    "round_100": "amount a multiple of 100",
    "round_1000": "amount a multiple of 1,000",
    "whole_amount": "amount in whole units",
}
_HISTORY = {
    "out_n": "transfers sent",
    "out_usd": "US dollars sent",
    "in_n": "transfers received",
    "in_usd": "US dollars received",
    "out_cp": "distinct accounts paid",
    "in_cp": "distinct accounts paid by",
    "banks": "distinct counterparty banks",
    "ccys": "distinct currencies",
    "ach_share": "share of ACH transfers",
    "pass_ratio": "US dollars sent over received",
}
_LIFETIME = {
    "gap_min": "minutes since its previous transfer",
    "age_min": "minutes since its first transfer",
    "prior_n": "earlier transfers",
}
_WINDOW = {"1h": "1 hour", "6h": "6 hours", "24h": "24 hours", "3d": "3 days", "7d": "7 days"}
_PAIR = {
    "pair_prior_n": "earlier transfers from sender to receiver",
    "pair_prior_usd": "US dollars sent earlier from sender to receiver",
    "pair_gap_min": "minutes since the sender last paid the receiver",
    "pair_reverse_n": "earlier transfers from receiver to sender",
    "pair_reverse_gap_min": "minutes since the receiver last paid the sender",
    "cycle2_n": "earlier transfers closing a 2-step cycle",
    "cycle3_n": "accounts closing a 3-step cycle",
    "sg_paths_n": "accounts on a 2-step path from sender to receiver",
    "sg_gather_n": "accounts that paid the sender and reached the receiver",
}
_GRAPH = {
    "out_deg": "out-degree",
    "in_deg": "in-degree",
    "pagerank": "PageRank",
    "core": "k-core number",
    "wcc_size": "size of its connected component",
    "nbr_in_deg": "mean in-degree of its payees",
    "nbr_out_deg": "mean out-degree of its payers",
    "mutual": "counterparties it both pays and is paid by",
}
_END = {"s": "sender", "r": "receiver"}


def describe_feature(name: str) -> str:
    """A readable name of a transaction-model feature (``fincrime.features``)."""
    if name in _OWN:
        return _OWN[name]
    if name in _PAIR:
        return _PAIR[name]
    if name in ("s_high_degree", "r_high_degree"):
        return f"{_END[name[0]]} is a high-degree account"
    match = re.fullmatch(r"([sr])_g_(\w+)", name)
    if match and match[2] in _GRAPH:
        return f"{_END[match[1]]}'s {_GRAPH[match[2]]} in the 7-day graph"
    match = re.fullmatch(r"([sr])_rule_(\w+)_(score|age_min)", name)
    if match:
        what = "score of the latest" if match[3] == "score" else "minutes since the latest"
        return f"{what} {match[2]} candidate on the {_END[match[1]]}"
    match = re.fullmatch(r"rule_(\w+)", name)
    if match:
        return f"transaction is a candidate of the {match[1]} rule"
    match = re.fullmatch(r"([sr])_(\w+)_(1h|6h|24h|3d|7d)", name)
    if match and match[2] in _HISTORY:
        return f"{_END[match[1]]}'s {_HISTORY[match[2]]} in the last {_WINDOW[match[3]]}"
    match = re.fullmatch(r"([sr])_(gap_min|age_min|prior_n)", name)
    if match:
        return f"{_END[match[1]]}'s {_LIFETIME[match[2]]}"
    return name.replace("_", " ")


def format_value(name: str, value: float, codes: Mapping[str, Sequence[str]]) -> str:
    """A feature value as text: categorical codes by name, amounts in dollars."""
    if value is None or math.isnan(float(value)):
        return "none earlier" if name.endswith("gap_min") else "undefined"
    if name in codes:
        names = codes[name]
        i = int(value)
        return names[i] if 0 <= i < len(names) else "unknown"
    if name in ("cross_bank", "cross_currency", "self_transfer", "round_100", "round_1000"):
        return "yes" if value else "no"
    if name in ("whole_amount", "s_high_degree", "r_high_degree") or name.startswith("rule_"):
        return "yes" if value else "no"
    if "usd" in name and "log" not in name and "ratio" not in name:
        return f"${value:,.0f}"
    if "share" in name or name.endswith("pagerank"):
        return f"{value:.3g}"
    return number(value)


def number(value: float) -> str:
    """A quantity as text: whole numbers with separators, others to three figures."""
    value = float(value)
    if value.is_integer() or abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


# SHAP ----------------------------------------------------------------------------------------


def _feature_dataset(paths: DatasetPaths, split: str) -> pds.Dataset:
    return pds.dataset(paths.features_table / f"split={split}", format="parquet")


def feature_rows(
    paths: DatasetPaths, split: str, ids: Sequence[str], names: Sequence[str]
) -> pd.DataFrame:
    """The champion's feature values of the given transactions of a split, by id."""
    if not ids:
        return pd.DataFrame(columns=["transaction_id", *names]).set_index("transaction_id")
    table = _feature_dataset(paths, split).to_table(
        columns=["transaction_id", *names],
        filter=pc.field("transaction_id").isin(pa.array(sorted(set(ids)))),
    )
    return table.to_pandas().drop_duplicates("transaction_id").set_index("transaction_id")


def shap_values(
    paths: DatasetPaths,
    model_run: str,
    split: str,
    ids: Sequence[str],
    cache: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """SHAP values and feature values of the given transactions: ``(shap, values, info)``.

    ``shap`` has ``score`` and ``shap_<feature>`` columns, indexed by transaction id. Values
    are taken from the champion's ``shap_test`` when it has them, then from ``cache`` (an
    earlier run of this function), and computed for the rest; computed rows are added to the
    cache, so an interrupted run does not compute them again.
    """
    import lightgbm as lgb

    from fincrime.model import rounds

    booster = lgb.Booster(model_file=str(paths.model_files_dir / model_run / "model.txt"))
    names = booster.feature_name()
    columns = ["score", *(f"shap_{n}" for n in names), "shap_bias"]
    wanted = sorted(set(ids))
    found: list[pd.DataFrame] = []
    reused = 0
    sources = [cache]
    if split == "test":
        sources.insert(0, paths.model_run_dir(model_run) / "shap_test")
    for source in sources:
        missing = sorted(set(wanted) - {i for f in found for i in f.index})
        if not missing or not source.exists():
            continue
        table = pds.dataset(source, format="parquet").to_table(
            columns=["transaction_id", *columns],
            filter=pc.field("transaction_id").isin(pa.array(missing)),
        )
        frame = table.to_pandas().drop_duplicates("transaction_id").set_index("transaction_id")
        if source != cache:
            reused += len(frame)
        found.append(frame)
    have = {i for f in found for i in f.index}
    missing = [i for i in wanted if i not in have]
    values = feature_rows(paths, split, wanted, names)
    computed = 0
    if missing:
        X = values.loc[missing, names].to_numpy(dtype=np.float32)
        contrib = booster.predict(X, num_iteration=rounds(booster), pred_contrib=True)
        score = booster.predict(X, num_iteration=rounds(booster))
        frame = pd.DataFrame(contrib.astype(np.float32), index=missing, columns=columns[1:])
        frame.insert(0, "score", score.astype(np.float32))
        frame.index.name = "transaction_id"
        found.append(frame)
        computed = len(frame)
        previous = (
            pq.read_table(cache).to_pandas().set_index("transaction_id") if cache.exists() else None
        )
        merged = frame if previous is None else pd.concat([previous, frame])
        cache.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(merged.reset_index(), preserve_index=False), cache)
    shap = pd.concat(found) if found else pd.DataFrame(columns=columns)
    shap = shap[~shap.index.duplicated()]
    info = {
        "transactions": len(wanted),
        "reused_from_model_run": reused,
        # Computed with the model file, by this call or an earlier one (the cache).
        "computed": len(wanted) - reused,
        "computed_now": computed,
    }
    return shap, values, info


def top_contributions(shap: pd.Series, names: Sequence[str], k: int) -> list[tuple[str, float]]:
    """The ``k`` features with the largest positive SHAP value."""
    pairs = [(n, float(shap[f"shap_{n}"])) for n in names]
    pairs = [p for p in pairs if p[1] > 0]
    return sorted(pairs, key=lambda p: -p[1])[:k]


# Reasons -------------------------------------------------------------------------------------


def _reason(
    kind: str,
    code: str,
    text: str,
    value: float | None = None,
    contribution: float | None = None,
    transaction_id: str | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "code": code,
        "text": text,
        "value": None if value is None else float(value),
        "contribution": None if contribution is None else float(contribution),
        "transaction_id": transaction_id,
    }


def _usd(value: float) -> str:
    return f"${value:,.0f}"


def rule_reasons(hits: Sequence[Mapping[str, Any]], ruleset: RuleSet) -> list[dict[str, Any]]:
    """One reason per scenario that alerted on the case (its strongest candidate)."""
    out = []
    known = {s.id: s for s in ruleset.enabled}
    for hit in hits or []:
        scenario = known.get(hit["scenario_id"])
        if scenario is None or not hit["alert"]:
            continue
        parameter = scenario.tuning.parameter
        window = ""
        if hit.get("window_start") is not None and hit.get("window_end") is not None:
            start = pd.Timestamp(hit["window_start"]).strftime("%Y-%m-%d %H:%M")
            end = pd.Timestamp(hit["window_end"]).strftime("%Y-%m-%d %H:%M")
            window = f", window {start} to {end}"
        relation = "at least" if scenario.direction == "min" else "at most"
        text = (
            f"{scenario.name}: {parameter} {number(hit['score'])} (alert threshold:"
            f" {relation} {number(scenario.threshold)}{window})"
        )
        out.append(_reason("rule", scenario.id, text, value=hit["score"]))
    return out


def screening_reason(case: Mapping[str, Any], threshold: float | None) -> list[dict[str, Any]]:
    if not case.get("screening_alert"):
        return []
    uid = case.get("screening_uid")
    entry = "" if uid is None or pd.isna(uid) else f" entry {int(uid)}"
    where = f"{case.get('screening_list') or 'a sanctions list'}{entry}"
    limit = "" if threshold is None else f", alert threshold {threshold:.2f}"
    text = (
        f"Sanctions screening: the holder's name matches {where} (score"
        f" {case.get('screening_score') or 0:.2f}{limit}; synthetic name assignment)"
    )
    return [_reason("screening", "screening_hit", text, value=case.get("screening_score"))]


def model_reasons(
    top: Sequence[Mapping[str, Any]],
    shap: pd.DataFrame,
    values: pd.DataFrame,
    names: Sequence[str],
    codes: Mapping[str, Sequence[str]],
    k: int,
) -> list[dict[str, Any]]:
    """For each of the case's top transactions: its score and largest SHAP contributions."""
    out = []
    for entry in top or []:
        tid = entry["transaction_id"]
        if tid not in shap.index:
            continue
        row = shap.loc[tid]
        parts = []
        for feature, contribution in top_contributions(row, names, k):
            value = values.at[tid, feature] if tid in values.index else None
            shown = format_value(feature, value, codes)
            parts.append(f"{describe_feature(feature)} = {shown} ({contribution:+.2f})")
            out.append(
                _reason(
                    "model",
                    feature,
                    f"{describe_feature(feature)} = {shown}",
                    value=None if value is None else float(value),
                    contribution=contribution,
                    transaction_id=tid,
                )
            )
        direction = "sent to" if entry["direction"] == "sent" else "received from"
        summary = (
            f"Transaction {tid[:12]} ({_usd(entry['amount_usd'])} {direction}"
            f" {entry['counterparty']}) scored {entry['score']:.3f}"
        )
        if parts:
            summary += ": " + "; ".join(parts)
        out.append(_reason("model", "score", summary, value=entry["score"], transaction_id=tid))
    return out


def priority_reasons(
    contributions: Mapping[str, float], labels: Mapping[str, str], k: int = 3
) -> list[dict[str, Any]]:
    """The combiner features that raise the case's priority most (log-odds)."""
    top = sorted(((c, n) for n, c in contributions.items() if c > 0), reverse=True)[:k]
    return [
        _reason("priority", name, f"{labels.get(name, name)} ({c:+.2f})", contribution=c)
        for c, name in top
    ]


def summary_text(reasons: Sequence[Mapping[str, Any]]) -> str:
    """The reasons as lines: priority first, then rules, screening and the model's scores."""
    lines = []
    priority = [r["text"] for r in reasons if r["kind"] == "priority"]
    if priority:
        lines.append("Priority raised by: " + ", ".join(priority))
    lines += [r["text"] for r in reasons if r["kind"] in ("rule", "screening")]
    lines += [r["text"] for r in reasons if r["kind"] == "model" and r["code"] == "score"]
    return "\n".join(lines)


def read_codes(paths: DatasetPaths) -> dict[str, list[str]]:
    if not paths.features_file.exists():
        return {}
    return json.loads(paths.features_file.read_text(encoding="utf-8")).get("codes", {})
