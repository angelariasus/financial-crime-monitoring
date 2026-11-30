"""The desk's precomputed bundle: aggregates and a handful of pseudonymised example cases.

``fincrime desk-bundle --dataset HI-Small HI-Medium`` builds ``app/bundle/`` from the lake, the
same way every time: the monitoring results of each dataset as aggregates (the queue at
capacity, the champion's metrics, the streaming scorer's parity and latency, the findings
register and the model cards) and a few test-split cases chosen by fixed rules, with the
transfers that explain them (the subject's transfers in the case window, transfers among its
counterparties and the transfers of the laundering attempts they belong to), their accounts,
alerts and attempts, in the shape of the Neo4j graph (``fincrime.graph_export``).

This is the only place where records of AMLworld are written into the repository, so:

* every identifier is replaced by a stable pseudonym (a hash of the identifier, the same in
  every build): accounts, transactions, cases, alerts, entities and banks; names of entities
  and banks are left out, and identifiers inside reason texts are rewritten too;
* the number of transfers is capped (``BundleSettings.max_transfers``), so that the bundle
  stays a sample of tens of rows, and the build fails if it would hold more;
* a final check fails the build if any original account key, transaction id or case id is
  left in the files;
* the folder carries a ``NOTICE``: the data are IBM's, under CDLA-Sharing-1.0, and the
  bundle is a pseudonymised subset of them.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from fincrime.datasets import DatasetPaths
from fincrime.desk.bundle import FORMAT_VERSION, MANIFEST
from fincrime.desk.graph_ops import minute_to_iso
from fincrime.graph_export import (
    _cutoffs,
    _day_table,
    _rates,
    _read,
    _scores,
    _silver_days,
    _transaction_alerts,
    account_nodes,
    alert_table,
    bank_nodes,
    case_tables,
    entity_nodes,
    transfer_rows,
)
from fincrime.investigation import build_summary

TYPOLOGY_ORDER = (
    "CYCLE",
    "FAN-OUT",
    "SCATTER-GATHER",
    "FAN-IN",
    "GATHER-SCATTER",
    "STACK",
    "BIPARTITE",
    "RANDOM",
)
NOTICE = """\
Example cases of the investigator desk
======================================

The files of this folder other than this notice ({files}) hold a small pseudonymised subset of
IBM's AMLworld synthetic transaction data, together with aggregates computed from them.

Source: IBM, "IBM Transactions for Anti Money Laundering (AML)" (AMLworld), published on Kaggle
(https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) and
described in E. Altman, J. Blanusa, L. von Niederhausern, B. Egressy, A. Anghel and K. Atasu,
"Realistic Synthetic Financial Transactions for Anti-Money Laundering Models", NeurIPS 2023
Datasets and Benchmarks track (arXiv:2306.16424). The data are synthetic: no real person,
account or bank appears in them.

Licence: the data are made available under the Community Data License Agreement - Sharing,
version 1.0 (CDLA-Sharing-1.0, https://cdla.dev/sharing-1-0/), and so is this subset, which is
published under the same agreement.

Modifications, made by `fincrime desk-bundle` from the datasets {datasets}:
- only a subset is kept: {cases} example cases and the {transfers} transfers that explain them
  (out of the millions of transfers of the datasets), selected by fixed rules;
- every identifier (accounts, transactions, cases, alerts, account holders, banks) is replaced
  by a stable pseudonym, a hash of the original identifier, including inside the texts of the
  reason codes; entity and bank names are removed;
- amounts in US dollars, the split, model scores, rule alerts, case ranks and reason codes are
  added: they are results of this project's models and rules, not part of the source data;
- the laundering labels, attempts and typologies are the source's labels, kept as published.
"""


class BundleBuildError(RuntimeError):
    """The bundle cannot be built as asked (too many transfers, a check failed)."""


@dataclass(frozen=True)
class BundleSettings:
    laundering_cases: int = 2
    other_cases: int = 1
    split: str = "test"
    # Cases whose window holds at most this many transfers, of attempts of at most this many.
    max_case_transactions: int = 8
    max_attempt_transactions: int = 10
    # Transfers among a case's counterparties kept for its subgraph.
    max_among: int = 10
    max_alert_transactions: int = 50
    # Across every dataset of the bundle.
    max_transfers: int = 150
    typologies: tuple[str, ...] = field(default=TYPOLOGY_ORDER)


# Pseudonyms ---------------------------------------------------------------------------------

PREFIXES = {
    "account": "ACC",
    "transaction": "TX",
    "case": "CASE",
    "alert": "AL",
    "entity": "ENT",
    "bank": "BANK",
}
ACCOUNT_KEY = re.compile(r"(?<![\w:-])\d{1,7}:[0-9A-F]{8,10}(?![\w])")
HEX_ID = re.compile(r"(?<![\w-])[0-9a-f]{12,24}(?![\w])")


def pseudonym(kind: str, value: Any) -> str:
    """A stable pseudonym: the kind's prefix and 10 hex digits of a hash of the value."""
    digest = hashlib.sha256(f"fincrime-desk|{kind}|{value}".encode()).hexdigest()
    return f"{PREFIXES[kind]}-{digest[:10].upper()}"


class Pseudonyms:
    """Pseudonyms of the identifiers met while building, and the rewrite of texts."""

    def __init__(self) -> None:
        self.transactions: dict[str, str] = {}
        self.originals: set[str] = set()

    def of(self, kind: str, value: Any) -> str | None:
        if value is None:
            return None
        if kind in ("transaction", "case", "alert", "account"):
            self.originals.add(str(value))
        out = pseudonym(kind, value)
        if kind == "transaction":
            self.transactions[str(value)] = out
        return out

    def text(self, text: str | None) -> str | None:
        """Account keys and transaction ids (whole or as 12-digit prefixes) rewritten."""
        if text is None:
            return None
        text = ACCOUNT_KEY.sub(lambda m: self.of("account", m.group(0)), text)

        def transaction(match: re.Match) -> str:
            value = match.group(0)
            full = next((t for t in self.transactions if t.startswith(value)), value)
            return self.of("transaction", full)

        return HEX_ID.sub(transaction, text)


# Reading the lake ---------------------------------------------------------------------------


def _column_name(column: str) -> str:
    if column.startswith(":START_ID"):
        return "source"
    if column.startswith(":END_ID"):
        return "target"
    return column.split(":")[0]


def _rows(table: pa.Table) -> list[dict[str, Any]]:
    """Import-file columns (``name:type``) as plain names (the ends of a relationship as
    ``source`` and ``target``); unnamed ``:ID`` columns dropped."""
    names = [_column_name(c) for c in table.column_names]
    keep = [i for i, n in enumerate(names) if n]
    table = table.select(keep).rename_columns([names[i] for i in keep])
    return table.to_pylist()


def _split_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.split(";") if v]
    return list(value)


def choose_cases(
    cases: Sequence[Mapping[str, Any]],
    attempt_sizes: Mapping[int, int],
    case_attempts: Mapping[str, set[int]],
    settings: BundleSettings,
    exclude: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """The example cases: laundering cases within capacity of distinct typologies (in
    ``settings.typologies`` order, skipping ``exclude``), then the highest-priority cases
    without laundering; all small enough to show whole."""
    pool = sorted(
        (c for c in cases if c["split"] == settings.split),
        key=lambda c: (c["review_day"], c.get("rank") or 0, c["case_id"]),
    )
    small = [c for c in pool if (c.get("transactions") or 0) <= settings.max_case_transactions]
    chosen: list[dict[str, Any]] = []
    used = set(exclude)
    for typology in settings.typologies:
        if len(chosen) >= settings.laundering_cases or typology in used:
            continue
        for c in small:
            attempts = case_attempts.get(c["case_id"], set())
            if not (c.get("within_capacity") and c.get("label_laundering")):
                continue
            if typology not in _split_list(c.get("label_typologies")) or not attempts:
                continue
            if (
                max(attempt_sizes.get(a, 10**9) for a in attempts)
                > settings.max_attempt_transactions
            ):
                continue
            chosen.append(dict(c))
            used.add(typology)
            break
    others = [c for c in small if not c.get("label_laundering")]
    others.sort(key=lambda c: (-(c.get("priority") or 0.0), c["case_id"]))
    chosen += [dict(c) for c in others[: settings.other_cases]]
    return chosen


def _transfers_of_days(paths: DatasetPaths, days: Iterable[str], lookups: dict) -> pa.Table:
    tables = []
    for day in sorted(set(days)):
        table = _day_table(paths, day)
        tables.append(
            transfer_rows(
                table,
                lookups["cutoffs"],
                lookups["rates"],
                lookups["scores"],
                lookups["patterns"],
                lookups["tx_alerts"],
            )
        )
    return pa.concat_tables(tables) if tables else pa.table({})


def _day_of(minute: int) -> str:
    return minute_to_iso(minute)[:10]


def _activity(paths: DatasetPaths, keys: set[str]) -> dict[str, dict[str, Any]]:
    """Each account's sent and received totals over the whole dataset (aggregates)."""
    from fincrime.graph_export import account_keys, epoch_minutes

    value_set = pa.array(sorted(keys), pa.string())
    totals: dict[str, dict[str, Any]] = {
        k: {"sent": 0, "received": 0, "usd_sent": 0.0, "usd_received": 0.0} for k in keys
    }
    rates = _rates(paths)
    for day in _silver_days(paths):
        table = _day_table(paths, day)
        senders = account_keys(table["sender_bank_id"], table["sender_account"])
        receivers = account_keys(table["receiver_bank_id"], table["receiver_account"])
        minutes = epoch_minutes(table["timestamp"]).to_pylist()
        currencies = table["payment_currency"].to_pylist()
        paid = pc.cast(table["amount_paid"], pa.float64()).to_pylist()
        dates = pc.cast(table["timestamp"], pa.date32()).to_pylist()
        for column, prefix in ((senders, "sent"), (receivers, "received")):
            hits = pc.indices_nonzero(pc.is_in(column, value_set=value_set)).to_pylist()
            for i in hits:
                key = column[i].as_py()
                entry = totals[key]
                rate = rates.get((currencies[i], dates[i]))
                entry[prefix] += 1
                entry[f"usd_{prefix}"] += 0.0 if rate is None else paid[i] * rate
                first, last = f"first_{prefix}", f"last_{prefix}"
                entry[first] = min(entry.get(first, minutes[i]), minutes[i])
                entry[last] = max(entry.get(last, minutes[i]), minutes[i])
    return totals


def _queue_days(cases: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    days: dict[tuple[str, str], dict[str, Any]] = {}
    for c in cases:
        entry = days.setdefault(
            (c["split"], c["review_day"]),
            {"review_day": c["review_day"], "cases": 0, "within_capacity": 0, "minutes": 0.0},
        )
        entry["cases"] += 1
        if c.get("within_capacity"):
            entry["within_capacity"] += 1
            entry["minutes"] += c.get("minutes") or 0.0
    out: dict[str, list[dict[str, Any]]] = {}
    for (split, _), entry in sorted(days.items()):
        out.setdefault(split, []).append(entry)
    return out


# Building one dataset -----------------------------------------------------------------------


def dataset_bundle(
    paths: DatasetPaths,
    docs_dir: Path,
    settings: BundleSettings,
    names: Pseudonyms,
    exclude: Iterable[str] = (),
) -> dict[str, Any]:
    """The bundle of one dataset, pseudonymised."""
    alerts = alert_table(paths)
    case_nodes, _, includes, case_facts = case_tables(paths, alerts["alert_id:ID(Alert)"])
    cases = _rows(case_nodes)
    for c in cases:
        c["label_typologies"] = _split_list(c.get("label_typologies"))
    links = _read(paths.cases_dir / "labels" / "links", ["case_id", "transaction_id"])
    patterns = _read(paths.silver("pattern_transactions"))
    at = pc.index_in(links["transaction_id"], value_set=patterns["transaction_id"])
    case_attempts: dict[str, set[int]] = {}
    for case_id, attempt in zip(
        links["case_id"].to_pylist(), pc.take(patterns["attempt_id"], at).to_pylist(), strict=True
    ):
        if attempt is not None:
            case_attempts.setdefault(case_id, set()).add(attempt)
    attempt_rows = _read(paths.silver("laundering_patterns")).to_pandas()
    attempt_sizes = attempt_rows.groupby("attempt_id")["transaction_id"].count().to_dict()

    chosen = choose_cases(cases, attempt_sizes, case_attempts, settings, exclude)
    lookups = {
        "cutoffs": _cutoffs(paths),
        "rates": _rates(paths),
        "scores": _scores(paths)[0],
        "patterns": patterns,
        "tx_alerts": _transaction_alerts(alerts),
    }
    accounts_table, _ = account_nodes(paths)
    accounts = {r["key"]: r for r in _rows(accounts_table)}

    # The transfers: each case's window, among its counterparties, its attempts.
    days = {_day_of(m) for c in chosen for m in (c["window_start"], c["window_end"] - 1)}
    window_rows = _rows(_transfers_of_days(paths, days, lookups)) if days else []
    by_id: dict[str, dict[str, Any]] = {}
    for c in chosen:
        subject, low, high = c["account_key"], c["window_start"], c["window_end"]
        own = [
            t
            for t in window_rows
            if subject in (t["source"], t["target"]) and low <= t["minute"] < high
        ]
        counterparties = {t["target"] if t["source"] == subject else t["source"] for t in own}
        among = sorted(
            (
                t
                for t in window_rows
                if low <= t["minute"] < high
                and t["source"] in counterparties
                and t["target"] in counterparties
                and subject not in (t["source"], t["target"])
                and not accounts.get(t["source"], {}).get("high_degree")
            ),
            key=lambda t: (t["minute"], t["transaction_id"]),
        )[: settings.max_among]
        for t in own + among:
            by_id[t["transaction_id"]] = t
    attempt_ids = sorted({a for c in chosen for a in case_attempts.get(c["case_id"], set())})
    attempt_tx = attempt_rows[attempt_rows["attempt_id"].isin(attempt_ids)]
    if len(attempt_tx):
        attempt_days = {str(ts.date()) for ts in attempt_tx["timestamp"]}
        wanted = set(attempt_tx["transaction_id"])
        for t in _rows(_transfers_of_days(paths, attempt_days, lookups)):
            if t["transaction_id"] in wanted:
                by_id[t["transaction_id"]] = t
    transfers = sorted(by_id.values(), key=lambda t: (t["minute"], t["transaction_id"]))

    keys = {k for t in transfers for k in (t["source"], t["target"])}
    keys |= {c["account_key"] for c in chosen}
    chosen_ids = {c["case_id"] for c in chosen}

    # Alerts: those the cases include and those raised on the bundle's accounts in a window.
    alert_rows = {r["alert_id"]: r for r in _rows(alerts)}
    tx_ends = {t["transaction_id"]: (t["source"], t["target"]) for t in transfers}
    include_rows = [
        (c, a)
        for c, a in zip(
            includes[":START_ID(Case)"].to_pylist(),
            includes[":END_ID(Alert)"].to_pylist(),
            strict=True,
        )
        if c in chosen_ids
    ]
    wanted_alerts: dict[str, set[str]] = {}
    for _, alert_id in include_rows:
        wanted_alerts.setdefault(alert_id, set())
    windows = [(c["window_start"], c["window_end"]) for c in chosen]
    for alert_id, row in alert_rows.items():
        if row["unit"] == "account":
            on = {row["account_key"]} if row.get("account_key") in keys else set()
        else:
            on = set(tx_ends.get(row.get("transaction_id"), ()))
        if not on:
            continue
        if alert_id in wanted_alerts or any(
            low <= row["alert_minute"] < high for low, high in windows
        ):
            wanted_alerts.setdefault(alert_id, set()).update(on)
    for alert_id in list(wanted_alerts):
        row = alert_rows[alert_id]
        if not wanted_alerts[alert_id]:
            if row["unit"] == "account":
                wanted_alerts[alert_id] = {row["account_key"]}
            else:
                wanted_alerts[alert_id] = set(tx_ends.get(row.get("transaction_id"), ()))
    keys |= {k for on in wanted_alerts.values() for k in on if k}

    involved = attempt_rows[attempt_rows["attempt_id"].isin(attempt_ids)]
    attempts = []
    for attempt_id in attempt_ids:
        rows = involved[involved["attempt_id"] == attempt_id]
        ends = sorted(
            {
                f"{b}:{a}"
                for b, a in zip(rows["sender_bank_id"], rows["sender_account"], strict=True)
            }
            | {
                f"{b}:{a}"
                for b, a in zip(rows["receiver_bank_id"], rows["receiver_account"], strict=True)
            }
        )
        minutes = [int(ts.value // 60_000_000_000) for ts in rows["timestamp"]]
        attempts.append(
            {
                "attempt_id": int(attempt_id),
                "typology": rows["typology"].iloc[0],
                "detail": rows["detail"].iloc[0],
                "transactions": len(rows),
                "first_minute": min(minutes),
                "last_minute": max(minutes),
                "accounts": ends,
            }
        )
        keys |= set(ends)

    entities = {r["entity_id"]: r for r in _rows(entity_nodes(paths))}
    banks = {str(r["bank_id"]): r for r in _rows(bank_nodes(paths))}
    activity = _activity(paths, {c["account_key"] for c in chosen})

    # Pseudonymised output.
    def account(key: str) -> dict[str, Any]:
        row = accounts.get(key, {"key": key})
        return {
            "key": names.of("account", key),
            "bank_id": names.of("bank", row.get("bank_id")),
            "account": names.of("account", key),
            "entity_id": names.of("entity", row.get("entity_id")),
            "high_degree": bool(row.get("high_degree")),
            "screening_alert": row.get("screening_alert"),
            "screening_score": row.get("screening_score"),
        }

    def transfer(t: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(t)
        out["transaction_id"] = names.of("transaction", t["transaction_id"])
        out["source"] = names.of("account", t["source"])
        out["target"] = names.of("account", t["target"])
        out["rule_alerts"] = _split_list(t.get("rule_alerts"))
        for name in ("amount_paid", "amount_received"):
            out[name] = None if t.get(name) is None else float(t[name])
        return out

    for t in transfers:  # register every transaction pseudonym before texts are rewritten
        names.of("transaction", t["transaction_id"])

    def case(c: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(c)
        out["case_id"] = names.of("case", c["case_id"])
        out["account_key"] = names.of("account", c["account_key"])
        reasons = json.loads(c["reasons"]) if isinstance(c["reasons"], str) else c["reasons"]
        out["reasons"] = [
            {
                **r,
                "text": names.text(r.get("text")),
                "transaction_id": names.of("transaction", r.get("transaction_id")),
            }
            for r in reasons or []
        ]
        return out

    def alert(alert_id: str, on: set[str]) -> dict[str, Any]:
        row = dict(alert_rows[alert_id])
        ids = _split_list(row.get("transaction_ids"))
        row["alert_id"] = names.of("alert", alert_id)
        row["account_key"] = names.of("account", row.get("account_key"))
        row["transaction_id"] = names.of("transaction", row.get("transaction_id"))
        row["transaction_ids"] = [
            names.of("transaction", t) for t in ids[: settings.max_alert_transactions]
        ]
        row["accounts"] = sorted(names.of("account", k) for k in on)
        return row

    def entity(entity_id: str | None) -> dict[str, Any] | None:
        row = entities.get(entity_id or "")
        if row is None:
            return None
        return {"entity_id": names.of("entity", entity_id), "type": row.get("type")}

    def bank(bank_id: Any) -> dict[str, Any] | None:
        row = banks.get(str(bank_id))
        if row is None:
            return None
        return {
            "bank_id": names.of("bank", bank_id),
            "country": row.get("country"),
            "crypto": row.get("crypto"),
        }

    account_rows = [account(k) for k in sorted(keys)]
    holder_ids = {accounts.get(k, {}).get("entity_id") for k in keys}
    bank_ids = {accounts.get(k, {}).get("bank_id") for k in keys}
    return {
        "dataset": paths.dataset,
        "sources": case_facts,
        "summary": build_summary(paths, docs_dir),
        "queue_days": _queue_days(cases),
        "cases": [case(c) for c in chosen],
        "transfers": [transfer(t) for t in transfers],
        "accounts": account_rows,
        "alerts": sorted(
            (alert(a, on) for a, on in wanted_alerts.items()), key=lambda a: a["alert_id"]
        ),
        "includes": {
            names.of("case", c): sorted(names.of("alert", a) for c2, a in include_rows if c2 == c)
            for c in sorted(chosen_ids)
        },
        "attempts": [
            {**a, "accounts": [names.of("account", k) for k in a["accounts"]]} for a in attempts
        ],
        "entities": {
            names.of("entity", e): entity(e)
            for e in sorted(x for x in holder_ids if x)
            if entity(e)
        },
        "banks": {
            names.of("bank", b): bank(b)
            for b in sorted(x for x in bank_ids if x is not None)
            if bank(b)
        },
        "activity": {names.of("account", k): v for k, v in sorted(activity.items())},
    }


# The bundle ---------------------------------------------------------------------------------


def _dump(document: Any) -> str:
    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def check_pseudonymised(text: str, originals: Iterable[str]) -> list[str]:
    """Original identifiers still present in ``text`` (should be none)."""
    leaks = [o for o in originals if len(o) >= 8 and o in text]
    leaks += ACCOUNT_KEY.findall(text)
    leaks += [m for m in HEX_ID.findall(text) if len(m) == 24]
    return sorted(set(leaks))


def build_bundle(
    data_dir: Path,
    datasets: Sequence[str],
    out_dir: Path,
    docs_dir: Path,
    settings: BundleSettings | None = None,
) -> dict[str, Any]:
    """Write ``out_dir``: one JSON file per dataset, ``manifest.json`` and ``NOTICE``."""
    settings = settings or BundleSettings()
    names = Pseudonyms()
    files: dict[str, dict[str, Any]] = {}
    texts: dict[str, str] = {}
    used: list[str] = []
    totals = {"cases": 0, "transfers": 0}
    for dataset in datasets:
        paths = DatasetPaths(data_dir, dataset)
        document = dataset_bundle(paths, docs_dir, settings, names, exclude=used)
        for c in document["cases"]:
            used += c.get("label_typologies") or []
        name = f"{dataset.lower()}.json"
        texts[name] = _dump(document)
        totals["cases"] += len(document["cases"])
        totals["transfers"] += len(document["transfers"])
        files[dataset] = {
            "file": name,
            "cases": len(document["cases"]),
            "transfers": len(document["transfers"]),
            "accounts": len(document["accounts"]),
            "alerts": len(document["alerts"]),
            "sources": document["sources"],
        }
    if totals["transfers"] > settings.max_transfers:
        raise BundleBuildError(
            f"the bundle would hold {totals['transfers']} transfers, more than"
            f" {settings.max_transfers}"
        )
    for name, text in texts.items():
        leaks = check_pseudonymised(text, names.originals)
        if leaks:
            raise BundleBuildError(f"{name} still holds original identifiers: {leaks[:5]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
        files[next(d for d, f in files.items() if f["file"] == name)]["bytes"] = len(text.encode())
    manifest = {
        "format": FORMAT_VERSION,
        "order": list(datasets),
        "datasets": files,
        "settings": asdict(settings),
        "totals": totals,
        "licence": "CDLA-Sharing-1.0",
        "source": "IBM AMLworld (IBM Transactions for Anti Money Laundering), synthetic",
    }
    (out_dir / MANIFEST).write_text(_dump(manifest), encoding="utf-8", newline="\n")
    notice = NOTICE.format(
        files=", ".join([MANIFEST, *texts]),
        datasets=", ".join(datasets),
        cases=totals["cases"],
        transfers=totals["transfers"],
    )
    (out_dir / "NOTICE").write_text(notice, encoding="utf-8", newline="\n")
    manifest["bytes"] = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    return manifest
