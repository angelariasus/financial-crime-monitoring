"""``docs/eda.md``: the written analysis of the profiles, with every number computed.

Each section is a function of the loaded profiles (``report.Profile``); statements that depend
on the data are worded from the numbers, so a rerun on other data does not keep stale claims.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fincrime.profiling import CRYPTO_GROUP, NO_COUNTRY_GROUP
from fincrime.report import PER, Profile, per_10k, segments

SPLIT_NAMES = ("train", "validation", "test")
# A bank country enters the country comparison if its banks send at least this share of rows.
COUNTRY_MIN_SHARE = 0.005
POLICY_NAMES = {
    "separate": "tail apart (chosen)",
    "drop": "tail dropped",
    "test": "tail kept in test",
}


# Formatting ----------------------------------------------------------------------------------


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def n(value: Any) -> str:
    return "-" if _missing(value) else f"{int(value):,}"


def pct(value: Any, digits: int = 1) -> str:
    return "-" if _missing(value) else f"{100 * float(value):.{digits}f}%"


def p10k(laundering: Any, transactions: Any) -> str:
    value = float(per_10k(laundering, transactions))
    return "-" if np.isnan(value) else f"{value:,.1f}"


def usd(value: Any) -> str:
    if _missing(value):
        return "-"
    value = float(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"${value / limit:,.1f}{suffix}"
    return f"${value:,.0f}"


def ratio(part: Any, whole: Any) -> float | None:
    return part / whole if whole else None


def words(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def when(iso: str) -> str:
    return iso.replace("T", " ")[:16]


def table(header: Sequence[str], rows: Sequence[Sequence[Any]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    marks = {"l": "---", "r": "---:"}
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def figure(name: str) -> str:
    return f"![{name.replace('_', ' ')}](figures/{name}.png)"


def by_dataset(profiles: Sequence[Profile], line: Callable[[Profile], str]) -> str:
    return "\n".join(f"- **{p.dataset}.** {line(p)}" for p in profiles)


# Derived numbers -----------------------------------------------------------------------------


def quantiles(row: pd.Series | None, column: str = "usd_p10_p50_p90") -> np.ndarray | None:
    return None if row is None else np.asarray(row[column], dtype=float)


def label_row(p: Profile, label: str) -> pd.Series | None:
    t = p.table("label_kinds").set_index("label")
    return t.loc[label] if label in t.index else None


def ach_shares(p: Profile) -> tuple[float | None, float | None]:
    """Share of typed and of untyped laundering paid by ACH."""
    mix = p.table("label_payment_format")
    typed = mix[~mix["group"].isin(["licit", "untyped", "typed"])]
    untyped = mix[mix["group"] == "untyped"]

    def share(rows: pd.DataFrame) -> float | None:
        return ratio(rows[rows["payment_format"] == "ACH"]["transactions"].sum(),
                     rows["transactions"].sum())  # fmt: skip

    return share(typed), share(untyped)


def high_degree(p: Profile) -> dict[str, Any]:
    g = p.summary["graph"]
    licit_max = max(
        (d["max"] for d in g["degree_by_label"] if not d["is_laundering_account"]
         and d["metric"] in ("in_degree", "out_degree")),
        default=0,
    )  # fmt: skip
    return {
        "threshold": g["high_degree"],
        "accounts": g["high_degree_accounts"],
        "transactions": g["transactions_sent_by_high_degree"],
        "share": ratio(g["transactions_sent_by_high_degree"], p.summary["transactions"]),
        "laundering": g["laundering_sent_by_high_degree"],
        "untyped": g["untyped_sent_by_high_degree"],
        "typed": g["typed_sent_by_high_degree"],
        "untyped_share": ratio(g["untyped_sent_by_high_degree"], p.summary["untyped_laundering"]),
        "licit_max_degree": licit_max,
    }


def sender_countries(p: Profile) -> pd.DataFrame:
    """Sender bank countries with at least ``COUNTRY_MIN_SHARE`` of the rows, by prevalence."""
    sides = p.table("bank_side")
    rows = sides[
        (sides["side"] == "sender") & ~sides["bank_group"].isin([CRYPTO_GROUP, NO_COUNTRY_GROUP])
    ]
    rows = rows[rows["transactions"] >= COUNTRY_MIN_SHARE * p.summary["transactions"]]
    return rows.assign(rate=per_10k(rows["laundering"], rows["transactions"])).sort_values(
        "rate", ascending=False
    )


def sender_group_rate(p: Profile, group: str) -> str:
    sides = p.table("bank_side")
    row = sides[(sides["side"] == "sender") & (sides["bank_group"] == group)]
    return p10k(row["laundering"].sum(), row["transactions"].sum())


def high_degree_formats(p: Profile) -> list[str]:
    """Payment formats the high-degree senders use, most used first."""
    senders = p.table("high_degree_senders")
    rows = senders[senders["high_degree_sender"] & (senders["transactions"] > 0)]
    return list(rows.sort_values("transactions", ascending=False)["payment_format"])


def split_rates(p: Profile) -> str:
    by = {s["split"]: s for s in p.splits["splits"]}
    values = " / ".join(p10k(by[k]["laundering"], by[k]["transactions"]) for k in SPLIT_NAMES)
    return f"{p.dataset} {values}"


# Sections ------------------------------------------------------------------------------------


def section_glance(profiles: Sequence[Profile]) -> str:
    def s(p: Profile) -> dict:
        return p.summary

    measures: list[tuple[str, Callable[[Profile], str]]] = [
        ("transactions", lambda p: n(s(p)["transactions"])),
        (
            "laundering transactions",
            lambda p: f"{n(s(p)['laundering'])} (1 in {s(p)['laundering_one_in']:,.0f})",
        ),
        (
            "of which in no listed attempt",
            lambda p: f"{n(s(p)['untyped_laundering'])} ({pct(s(p)['untyped_share'])})",
        ),
        ("laundering attempts listed", lambda p: n(s(p)["attempts"]["attempts"])),
        (
            "accounts that transact (accounts in the file)",
            lambda p: (
                f"{n(s(p)['graph']['active_accounts'])} ({n(s(p)['graph']['accounts_in_file'])})"
            ),
        ),
        (
            "period with data",
            lambda p: (
                f"{s(p)['period']['first'][:10]} to {when(s(p)['period']['last'])} "
                f"({s(p)['period']['days_with_data']} days)"
            ),
        ),
        ("documented period", lambda p: f"{s(p)['period']['documented_days']} days"),
        (
            "rows after it (laundering share)",
            lambda p: (
                f"{n(s(p)['period']['tail_transactions'])} "
                f"({pct(s(p)['period']['tail_laundering_share'])})"
            ),
        ),
        (
            "self-transfers",
            lambda p: (
                f"{n(s(p)['self_transfers']['transactions'])} "
                f"({pct(s(p)['self_transfers']['share'])})"
            ),
        ),
        (
            "cross-currency transfers (laundering)",
            lambda p: (
                f"{n(s(p)['cross_currency']['transactions'])} "
                f"({n(s(p)['cross_currency']['laundering'])})"
            ),
        ),
        ("profile job, sum of step times", lambda p: f"{sum(s(p)['timings_s'].values()):,.0f} s"),
    ]
    rows = [[name, *(fn(p) for p in profiles)] for name, fn in measures]
    return table(["", *(p.dataset for p in profiles)], rows)


def section_time(profiles: Sequence[Profile]) -> str:
    def line(p: Profile) -> str:
        days = p.table("daily").sort_values("transaction_date")
        inside = days[days["in_window"]]
        weekend = inside["day_of_week"].isin(["Sat", "Sun"])
        rate = per_10k(inside["laundering"], inside["transactions"])
        peak = inside.iloc[int(np.nanargmax(rate))]
        low = inside.iloc[int(np.nanargmin(rate))]
        tail = p.summary["period"]
        attempts = p.summary["attempts"]
        return (
            f"In the documented period a weekday carries a median of "
            f"{inside[~weekend]['transactions'].median():,.0f} transactions and a weekend day "
            f"{inside[weekend]['transactions'].median():,.0f}; the first day carries "
            f"{int(inside['transactions'].iloc[0]):,}. Laundering transactions per day range from "
            f"{int(inside['laundering'].min()):,} to {int(inside['laundering'].max()):,}, much "
            f"less than volume does, so prevalence is lowest on {low['day_of_week']} "
            f"{str(low['transaction_date'])[:10]} ({np.nanmin(rate):,.1f} per {PER:,}) and highest "
            f"on {peak['day_of_week']} {str(peak['transaction_date'])[:10]} "
            f"({np.nanmax(rate):,.1f}). After the documented {tail['documented_days']} days come "
            f"{tail['tail_transactions']:,} more rows over "
            f"{tail['days_with_data'] - tail['documented_days']} days, "
            f"{pct(tail['tail_laundering_share'])} of them laundering; "
            f"{pct(ratio(tail['tail_typed_laundering'], tail['tail_laundering']), 0)} of that "
            f"laundering belongs to a listed attempt. {attempts['ending_after_window']:,} attempts "
            f"end after the period and {attempts['starting_after_window']:,} start after it."
        )

    return by_dataset(profiles, line)


def section_formats(profiles: Sequence[Profile]) -> str:
    formats = list(profiles[0].table("payment_format")["payment_format"])
    header = ["payment format"]
    for p in profiles:
        header += [f"{p.dataset} transactions", f"per {PER:,}", "share of laundering"]
    rows = []
    for name in formats:
        row = [name]
        for p in profiles:
            t = p.table("payment_format").set_index("payment_format")
            if name not in t.index:
                row += ["-", "-", "-"]
                continue
            r = t.loc[name]
            row += [
                n(r["transactions"]),
                p10k(r["laundering"], r["transactions"]),
                pct(ratio(r["laundering"], t["laundering"].sum())),
            ]
        rows.append(row)

    def line(p: Profile) -> str:
        t = p.table("payment_format")
        none = sorted(t[t["laundering"] == 0]["payment_format"])
        typed_ach, untyped_ach = ach_shares(p)
        currencies = p.table("payment_currency").assign(
            rate=lambda d: per_10k(d["laundering"], d["transactions"])
        )
        top = currencies.sort_values("rate", ascending=False).iloc[0]
        overall = PER * p.summary["laundering"] / p.summary["transactions"]
        return (
            f"{words(none) or 'No format'} carry no laundering. {pct(typed_ach, 0)} of the "
            f"laundering in listed attempts is paid by ACH, against {pct(untyped_ach, 0)} of the "
            f"laundering in no attempt. The payment currency with the highest prevalence is "
            f"{top['payment_currency']} ({top['rate']:,.1f} per {PER:,}, against {overall:,.1f} "
            f"overall; {pct(ratio(top['typed'], top['laundering']), 0)} of it in listed attempts)."
        )

    return table(header, rows) + "\n\n" + by_dataset(profiles, line)


def section_amounts(profiles: Sequence[Profile]) -> str:
    def round_share(p: Profile, label: str) -> float | None:
        rounds = p.table("round_amounts")
        rows = rounds[rounds["label"] == label]
        hits = rows[rows["roundness"].isin(["multiple of 100", "multiple of 1000"])]
        return ratio(hits["transactions"].sum(), rows["transactions"].sum())

    def span(q: np.ndarray | None) -> str:
        return "-" if q is None else f"{usd(q[0])} to {usd(q[2])} (median {usd(q[1])})"

    def line(p: Profile) -> str:
        fx = p.summary["fx"]
        sources = ", ".join(f"{k} {v}" for k, v in fx["rows_by_source"].items())
        q = {k: quantiles(label_row(p, k)) for k in ("licit", "typed", "untyped")}
        return (
            f"{fx['currencies']} currencies; (currency, day) rates by source: {sources}; "
            f"{n(fx['unpriced_transactions'])} transactions unpriced. The daily rates of any one "
            f"currency differ by at most {fx['max_relative_daily_spread']:.1e} of their mean. "
            f"The middle 80% of licit transfers spans {span(q['licit'])}; of laundering in "
            f"attempts, {span(q['typed'])}; of laundering in no attempt, {span(q['untyped'])}. "
            f"Amounts that are a multiple of 100 in their own currency: "
            f"{pct(round_share(p, 'licit'), 2)} of licit, {pct(round_share(p, 'typed'), 2)} of "
            f"typed and {pct(round_share(p, 'untyped'), 2)} of untyped laundering."
        )

    return by_dataset(profiles, line)


def section_segments(profiles: Sequence[Profile]) -> str:
    header = ["segment"]
    for p in profiles:
        header += [f"{p.dataset} transactions", f"per {PER:,}"]
    order = [name for name, _, _ in segments(profiles[0])]
    values = [{name: (count, bad) for name, count, bad in segments(p)} for p in profiles]
    rows = []
    for name in order:
        row = [name]
        for v in values:
            count, bad = v.get(name, (0, 0))
            row += [n(count), p10k(bad, count)]
        rows.append(row)

    def line(p: Profile) -> str:
        selfs = p.table("self_transfers")
        reinvestment = selfs[selfs["payment_format"] == "Reinvestment"]
        not_self = int(reinvestment[~reinvestment["is_self"]]["transactions"].sum())
        self_rows = selfs[selfs["is_self"]]
        others = self_rows[self_rows["payment_format"] != "Reinvestment"]
        countries = sender_countries(p)
        if countries.empty:
            spread = ""
        else:
            top, low = countries.iloc[0], countries.iloc[-1]
            spread = (
                f" By the sender bank's country ({len(countries)} countries with at least "
                f"{pct(COUNTRY_MIN_SHARE)} of the rows), prevalence runs from {low['rate']:,.1f} "
                f"per {PER:,} ({low['bank_group']}) to {top['rate']:,.1f} ({top['bank_group']}); "
                f"crypto exchanges send {sender_group_rate(p, CRYPTO_GROUP)} and banks with no "
                f"country {sender_group_rate(p, NO_COUNTRY_GROUP)}."
            )
        return (
            f"{n(reinvestment['transactions'].sum())} Reinvestment transfers, {n(not_self)} of "
            f"them to another account; {n(others['transactions'].sum())} self-transfers in other "
            f"formats; {n(self_rows['laundering'].sum())} self-transfers labelled laundering."
            + spread
        )

    return table(header, rows) + "\n\n" + by_dataset(profiles, line)


def section_typologies(p: Profile) -> str:
    rows = []
    for _, r in p.table("typologies").sort_values("typology").iterrows():
        tx, accounts, hours = (
            quantiles(r, c)
            for c in ("transactions_per_attempt_q", "accounts_q", "duration_hours_q")
        )
        rows.append(
            [
                r["typology"],
                n(r["attempts"]),
                n(r["transactions"]),
                f"{tx[1]:.0f} ({tx[0]:.0f}-{tx[2]:.0f})",
                f"{accounts[1]:.0f} (max {r['accounts_max']:.0f})",
                f"{hours[1]:.0f} ({hours[0]:.0f}-{hours[2]:.0f})",
                f"{r['banks_mean']:.1f}",
                pct(r["cross_bank_hop_share"], 0),
                pct(r["multi_currency_attempt_share"], 0),
                pct(r["cross_currency_share"], 0),
                usd(quantiles(r)[1]),
            ]
        )
    header = [
        "typology", "attempts", "transactions", "transactions per attempt, median (IQR)",
        "accounts, median", "hours, median (IQR)", "banks, mean", "cross-bank hops",
        "attempts using > 1 currency", "transfers changing currency", "USD per transfer, median",
    ]  # fmt: skip
    return f"**{p.dataset}**\n\n" + table(header, rows)


def section_untyped(profiles: Sequence[Profile]) -> str:
    labels = ("licit", "typed", "untyped")
    header = ["", *(f"{p.dataset} {label}" for p in profiles for label in labels)]
    measures: list[tuple[str, Callable[[pd.Series], str]]] = [
        ("transactions", lambda r: n(r["transactions"])),
        ("distinct senders", lambda r: n(r["senders"])),
        ("distinct receivers", lambda r: n(r["receivers"])),
        ("median USD", lambda r: usd(quantiles(r)[1])),
        ("mean USD", lambda r: usd(r["mean_usd"])),
        ("cross-bank", lambda r: pct(r["cross_bank_share"])),
        ("involves a crypto bank", lambda r: pct(r["crypto_share"])),
        ("self-transfer", lambda r: pct(r["self_share"], 2)),
        ("inside the documented period", lambda r: pct(r["in_window_share"])),
    ]
    rows = []
    for name, fn in measures:
        row = [name]
        for p in profiles:
            for label in labels:
                r = label_row(p, label)
                row.append("-" if r is None else fn(r))
        rows.append(row)

    def line(p: Profile) -> str:
        h = high_degree(p)
        return (
            f"{n(p.summary['untyped_laundering'])} untyped laundering transactions; only "
            f"{n(p.summary['untyped_touching_attempt_accounts'])} touch an account that appears "
            f"in a listed attempt. {n(h['accounts'])} accounts with at least {h['threshold']:,} "
            f"distinct counterparties send {pct(h['untyped_share'])} of them "
            f"({n(h['untyped'])}), and {n(h['typed'])} typed ones."
        )

    return table(header, rows) + "\n\n" + by_dataset(profiles, line)


def section_graph(profiles: Sequence[Profile]) -> str:
    def g(p: Profile) -> dict:
        return p.summary["graph"]

    def degree(p: Profile, laundering: bool, metric: str) -> str:
        rows = [
            d
            for d in g(p)["degree_by_label"]
            if d["is_laundering_account"] == laundering and d["metric"] == metric
        ]
        if not rows:
            return "-"
        q = rows[0]["p50_p90_p99"]
        return f"{q[0]:.0f} / {q[2]:.0f} / {rows[0]['max']:,.0f}"

    measures: list[tuple[str, Callable[[Profile], str]]] = [
        ("accounts (nodes)", lambda p: n(g(p)["active_accounts"])),
        ("distinct account pairs (edges, loops excluded)", lambda p: n(g(p)["edges_undirected"])),
        ("weakly connected components", lambda p: n(g(p)["components"])),
        (
            "largest component (share of accounts)",
            lambda p: f"{n(g(p)['largest_component'])} ({pct(g(p)['largest_component_share'])})",
        ),
        ("accounts that only pay themselves", lambda p: n(g(p)["singleton_components"])),
        (
            "accounts with laundering (in the largest component)",
            lambda p: (
                f"{n(g(p)['laundering_accounts'])} ({n(g(p)['laundering_accounts_in_largest'])})"
            ),
        ),
        ("in-degree p50 / p99 / max, no laundering", lambda p: degree(p, False, "in_degree")),
        ("in-degree p50 / p99 / max, laundering", lambda p: degree(p, True, "in_degree")),
        ("out-degree p50 / p99 / max, no laundering", lambda p: degree(p, False, "out_degree")),
        ("out-degree p50 / p99 / max, laundering", lambda p: degree(p, True, "out_degree")),
        (
            f"accounts with >= {g(profiles[0])['high_degree']:,} counterparties",
            lambda p: n(g(p)["high_degree_accounts"]),
        ),
        (
            "transactions they send (laundering)",
            lambda p: (
                f"{n(g(p)['transactions_sent_by_high_degree'])} "
                f"({n(g(p)['laundering_sent_by_high_degree'])})"
            ),
        ),
        (
            f"entities with >= {g(profiles[0])['hub_min_accounts']} accounts (accounts held)",
            lambda p: f"{n(g(p)['hub_entities'])} ({n(g(p)['hub_accounts'])})",
        ),
        (
            "transactions touching those entities (laundering)",
            lambda p: (
                f"{n(g(p)['transactions_touching_hubs'])} ({n(g(p)['laundering_touching_hubs'])})"
            ),
        ),
    ]
    rows = [[name, *(fn(p) for p in profiles)] for name, fn in measures]

    def line(p: Profile) -> str:
        cells = ", ".join(
            f"{r['entity_type']} {int(r['entities']):,} entities / {int(r['accounts']):,} "
            f"accounts (largest {int(r['max_accounts_per_entity']):,})"
            for _, r in p.table("entity_types").iterrows()
        )
        hubs = ", ".join(f"{k} {v}" for k, v in g(p)["hub_entities_by_type"].items())
        h = high_degree(p)
        return (
            f"{cells}. Entities with >= {g(p)['hub_min_accounts']} accounts, by type: {hubs}. "
            f"No account without laundering has more than {h['licit_max_degree']:,} distinct "
            f"counterparties in either direction; the {n(h['accounts'])} accounts with "
            f"{h['threshold']:,} or more send {pct(h['share'])} of all transactions."
        )

    return table(["", *(p.dataset for p in profiles)], rows) + "\n\n" + by_dataset(profiles, line)


def section_tail(profiles: Sequence[Profile]) -> str:
    """The numbers behind the tail decision, whatever policy the splits were written with."""

    def line(p: Profile) -> str:
        options = {o["tail_policy"]: o["splits"] for o in p.splits["tail_options"]}
        rest = options.get("separate", {}).get("tail")
        if rest is None or not rest["transactions"]:
            return "No rows after the documented period."
        period = p.summary["period"]
        text = (
            f"{n(rest['transactions'])} rows over "
            f"{period['days_with_data'] - period['documented_days']} days, "
            f"{pct(rest['prevalence'])} of them laundering and "
            f"{pct(ratio(rest['typed'], rest['laundering']), 0)} of that laundering in listed "
            "attempts."
        )
        tail = next((s for s in p.splits["splits"] if s["split"] == "tail"), None)
        if tail is not None:
            alone = tail["attempts"] - tail["attempts_also_in_another_split"]
            text += (
                f" {n(tail['laundering_accounts'])} of the {n(tail['accounts'])} accounts that "
                f"transact in it launder there. {n(tail['attempts'])} attempts reach it, and "
                f"{n(alone)} of them have no transaction before it."
            )
        kept, apart = options.get("test", {}).get("test"), options.get("separate", {}).get("test")
        if kept and apart:
            text += (
                f" Kept in test, it would raise test prevalence from "
                f"{p10k(apart['laundering'], apart['transactions'])} to "
                f"{p10k(kept['laundering'], kept['transactions'])} per {PER:,}."
            )
        return text

    return by_dataset(profiles, line)


def section_splits(p: Profile) -> str:
    cut = p.splits["cutoffs"]
    rows = [
        [
            s["split"],
            when(s["from"]),
            when(s["to_exclusive"]),
            n(s["transactions"]),
            pct(s["share_of_transactions"], 2),
            n(s["laundering"]),
            p10k(s["laundering"], s["transactions"]),
            f"{n(s['laundering_accounts'])} / {n(s['accounts'])}",
            f"{n(s['attempts'])} ({n(s['attempts_also_in_another_split'])})",
            pct(s["weekend_share"], 0),
        ]
        for s in p.splits["splits"]
    ]
    header = [
        "split", "from", "to (exclusive)", "transactions", "share", "laundering", f"per {PER:,}",
        "laundering accounts / accounts", "attempts (also in another split)", "weekend rows",
    ]  # fmt: skip
    options = []
    for o in p.splits["tail_options"]:
        test = o["splits"]["test"]
        rest = o["splits"].get("tail") or o["splits"].get("excluded")
        options.append(
            [
                POLICY_NAMES.get(o["tail_policy"], o["tail_policy"]),
                when(o["cutoffs"]["validation_start"]),
                when(o["cutoffs"]["test_start"]),
                n(test["transactions"]),
                n(test["laundering"]),
                p10k(test["laundering"], test["transactions"]),
                "-" if rest is None else f"{n(rest['transactions'])} ({n(rest['laundering'])})",
            ]
        )
    option_header = [
        "policy", "validation from", "test from", "test transactions", "test laundering",
        f"test per {PER:,}", "rows outside test after the period (laundering)",
    ]  # fmt: skip
    typologies = sorted({t for s in p.splits["splits"] for t in s["attempts_by_typology"]})
    mix = [
        [t, *(n(s["attempts_by_typology"].get(t, 0)) for s in p.splits["splits"])]
        for t in typologies
    ]
    variant = p.splits["boundary_variant"]
    parts = variant["splits"]
    total = sum(parts[k]["transactions"] for k in SPLIT_NAMES)
    shares = " / ".join(f"{100 * parts[k]['transactions'] / total:.1f}" for k in SPLIT_NAMES)
    return "\n\n".join(
        [
            f"**{p.dataset}** (validation from {when(cut['validation_start'])}, test from "
            f"{when(cut['test_start'])})",
            table(header, rows, "lllrrrrrrr"),
            "The tail policies side by side:",
            table(option_header, options, "lllrrrr"),
            "Attempts present in each split, by typology:",
            table(["typology", *(s["split"] for s in p.splits["splits"])], mix),
            "Cutting at midnights instead, with the day-boundary rule of IBM's Multi-GNN code "
            "applied to the same rows, would start validation "
            f"on {variant['cutoffs']['validation_start'][:10]} and test on "
            f"{variant['cutoffs']['test_start'][:10]}: {shares}% of the period's transactions, "
            f"with {n(parts['test']['laundering'])} laundering transactions in test.",
        ]
    )


def section_implications(profiles: Sequence[Profile]) -> str:
    p = profiles[-1]
    s = p.summary
    formats = s["payment_formats"]
    zero = sorted(k for k, v in formats.items() if v["laundering"] == 0)
    typed_ach, untyped_ach = ach_shares(p)
    h = high_degree(p)
    hours = [quantiles(r, "duration_hours_q")[1] for _, r in p.table("typologies").iterrows()]
    typed_q = quantiles(label_row(p, "typed"))
    typed_span = "-" if typed_q is None else f"{usd(typed_q[0])} and {usd(typed_q[2])}"
    high_rate = p10k(h["laundering"], h["transactions"])
    rest_rate = p10k(s["laundering"] - h["laundering"], s["transactions"] - h["transactions"])
    g = s["graph"]
    format_table = p.table("payment_format")
    untyped_formats = list(
        format_table[
            (format_table["payment_format"] != "ACH") & (format_table["untyped"] > 0)
        ].sort_values("untyped", ascending=False)["payment_format"]
    )
    typology_table = p.table("typologies")
    multi_currency = int((typology_table["multi_currency_attempt_share"] >= 0.5).sum())
    cross = s["cross_currency"]
    rounds = p.table("round_amounts")
    round_shares = [
        ratio(
            rows[rows["roundness"].isin(["multiple of 100", "multiple of 1000"])][
                "transactions"
            ].sum(),
            rows["transactions"].sum(),
        )
        or 0.0
        for _, rows in rounds.groupby("label")
    ]
    most_round = max(round_shares, default=0.0)
    countries = [sender_countries(q) for q in profiles]
    country_bullet = []
    if len(profiles) > 1 and not countries[0].empty:
        top = countries[0].iloc[0]
        other = countries[-1].set_index("bank_group")
        elsewhere = other["rate"].get(top["bank_group"])
        if elsewhere is not None:
            rank = list(other.index).index(top["bank_group"]) + 1
            country_bullet = [
                f"Bank country is not a stable signal: the sender country with the highest "
                f"prevalence in {profiles[0].dataset}, {top['bank_group']} "
                f"({top['rate']:,.1f} per {PER:,}), has {elsewhere:,.1f} in {p.dataset} "
                f"(rank {rank} of {len(other)}). A country-risk weight would have to be "
                "estimated, not copied from one simulation to another."
            ]
    bullets = {
        "Rules": [
            f"Payment format is the strongest single signal: in {p.dataset} ACH carries "
            f"{pct(formats.get('ACH', {}).get('laundering_share_of_all'), 0)} of the laundering, "
            f"{pct(typed_ach, 0)} of the typed laundering is ACH, and {words(zero) or 'no format'} "
            "carry none. "
            f"A risky-format scenario should weight ACH, but the untyped laundering is "
            f"{pct(1 - untyped_ach if untyped_ach is not None else None, 0)} other formats "
            f"({', '.join(untyped_formats) or 'none'}) and needs scenarios of its own.",
            f"{n(h['accounts'])} accounts with {h['threshold']:,} or more counterparties send "
            f"{pct(h['untyped_share'], 0)} of the untyped laundering, inside "
            f"{n(h['transactions'])} transfers ({high_rate} laundering per {PER:,}, against "
            f"{rest_rate} for every other sender), paying only by "
            f"{words(high_degree_formats(p)) or 'no format'}. A scenario on these senders has "
            "to rank their transfers, not alert on the account, or it drowns the queue.",
            f"{n(cross['laundering'])} of the {n(cross['transactions'])} transfers that change "
            f"currency are laundering, but in {multi_currency} of the {len(typology_table)} "
            "typologies at least half of the attempts use more than one currency across their "
            "transfers. A currency-change scenario must look at an account that receives in one "
            "currency and pays out in another, not at single transfers.",
            f"Amounts that are a multiple of 100 in their own currency are at most "
            f"{pct(most_round, 2)} of any label, so a round-amount scenario has "
            f"{'little' if most_round < 0.01 else 'something'} to find here. Structuring should "
            f"be expressed in US dollars (amounts span {s['fx']['currencies']} currencies): "
            f"typed laundering transfers sit between {typed_span} (10th to 90th percentile).",
            *country_bullet,
            f"Median attempt durations run from {min(hours, default=0):.0f} to "
            f"{max(hours, default=0):.0f} hours by "
            "typology, so fan-in, fan-out, cycle and pass-through scenarios need windows of days, "
            "not hours. Self-transfers must be left out of counterparty counts, and the entities "
            "with hundreds of accounts flagged, before fan-in and fan-out thresholds mean "
            "anything.",
        ],
        "Model": [
            f"Prevalence per {PER:,} differs between train / validation / test "
            f"({'; '.join(split_rates(q) for q in profiles)}), so a threshold tuned on "
            "validation does not carry its precision to test: metrics should be reported with "
            "each split's base rate.",
            "The tail must never reach training or tuning, and absolute time or day-of-period "
            "features must not be used, or a model learns how the simulation ends.",
            f"Untyped laundering is {pct(s['untyped_share'], 0)} of the positives and differs "
            "from the typed kind in format, amount and accounts: recall should be reported for "
            "both, and the attempt unit covers only the typed part.",
            "At the account unit, a high-degree sender with a few laundering transfers counts as "
            "one laundering account; account metrics should be read next to transaction metrics.",
        ],
        "Graph": [
            f"One component holds {pct(g['largest_component_share'], 0)} of the accounts and "
            f"{n(g['laundering_accounts_in_largest'])} of the {n(g['laundering_accounts'])} "
            "laundering accounts, so component membership is no feature; local structure "
            "(degrees, short cycles, fan patterns) is.",
            "Degree separates laundering accounts at the high end, but that end is a handful of "
            "accounts; degree features need a cap or a log transform and the hub-entity flag "
            "next to them.",
            "Validation and test graphs should include the earlier transactions as context (the "
            "paper's protocol), with labels scored only on the split's own transactions.",
        ],
    }
    return "\n\n".join(
        f"**{title}.**\n\n" + "\n".join(f"- {b}" for b in items) for title, items in bullets.items()
    )


# The document --------------------------------------------------------------------------------

INTRO = """\
Generated by `fincrime report --dataset {datasets}` from the gold aggregates that
`fincrime profile` and `fincrime splits` write; every number below is recomputed from them on
each run. The figures and tables are aggregate statistics derived from IBM's **AMLworld**
synthetic data (Altman et al., NeurIPS 2023), released under the
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) licence; no record of the data appears here.

Terms: *typed* laundering is listed in an attempt of the patterns file and has a typology;
*untyped* laundering is labelled as laundering but listed in no attempt. Prevalence is given as
laundering transactions per {per:,}. Amounts are in US dollars at rates implied by the data."""

FX_METHOD = """\
AMLworld publishes no exchange rates. For every currency and day the rate is the ratio of the
dollar side to the foreign side, summed over that day's cross-currency transfers with dollars
on one side (summing first weights large transfers, whose rounding error is smallest). A day
without such transfers takes the currency's rate over the whole period, and a currency that
never trades against dollars is priced through one that does. The limits: these are the
simulator's rates, not market rates; they say nothing about the time of day; and a currency
with no path to dollars stays unpriced."""

ROUTES = """\
Routes: *same bank* is a transfer within one bank; *same country* and *cross-border* compare
the countries in the two banks' names. Crypto exchanges and banks with ordinary names
(`Bank of ...`) have no country, and routes through them are shown apart. Counterparties are
counted in both directions for the high-degree segment."""

TYPOLOGY_NOTE = """\
Hours run from an attempt's first to its last transaction, at the clock's one-minute
resolution. *Attempts using > 1 currency* counts attempts whose transfers are in different
currencies; *transfers changing currency* counts transfers paid and received in different
currencies."""

GRAPH_NOTE = """\
Accounts are nodes, keyed by bank and account number (`bank_id:account`); transfers are
directed edges. Degrees count distinct counterparties, self-transfers excluded. Components are
weakly connected (direction ignored)."""

SPLIT_NOTE = """\
**Split.** As in the paper, transactions are ordered by time and cut at two timestamps into
60% train, 20% validation and 20% test by count. The cut-offs are computed from the data and
saved in `data/lake/<dataset>/gold/splits.json`; detectors read them with
`fincrime.splits.read_cutoffs`."""

UNITS_NOTE = """\
**Units.** A detector flags transactions and is scored on three units
(`fincrime.splits.transaction_labels`, `account_labels`, `attempt_labels`):

- *transaction*: the transfer, labelled by the data;
- *account*: laundering in a split if it sent or received a laundering transaction in that
  split; flagged if a flagged transaction in the split touches it;
- *attempt*: present in a split if one of its transactions falls there, detected if one of
  those is flagged. Attempts are all laundering, so this unit measures recall by typology; an
  attempt that spans two splits counts in both, each time on its own transactions."""


def write_eda(profiles: Sequence[Profile], path: Path) -> Path:
    names = " and ".join(p.dataset for p in profiles)
    datasets = " ".join(p.dataset for p in profiles)
    parts = [
        f"# Exploratory analysis: AMLworld {names}",
        INTRO.format(datasets=datasets, per=PER),
        "## At a glance",
        section_glance(profiles),
        "## Time",
        figure("daily_volume"),
        section_time(profiles),
        "## Payment format and currency",
        figure("prevalence_by_format_and_currency"),
        section_formats(profiles),
        "## Amounts in US dollars",
        FX_METHOD,
        figure("amounts"),
        section_amounts(profiles),
        "## Routes, self-transfers and high-degree accounts",
        figure("prevalence_by_segment"),
        section_segments(profiles),
        ROUTES,
        "## Typologies",
        figure("typology_shapes"),
        *(section_typologies(p) for p in profiles),
        TYPOLOGY_NOTE,
        figure("payment_format_mix"),
        "## Untyped laundering",
        section_untyped(profiles),
        "## Graph structure",
        GRAPH_NOTE,
        figure("degree_distribution"),
        section_graph(profiles),
        "## Evaluation design",
        SPLIT_NOTE,
        f"**The tail.** {profiles[0].splits['tail_policy_reason']}",
        section_tail(profiles),
        figure("splits"),
        *(section_splits(p) for p in profiles),
        UNITS_NOTE,
        "## Implications",
        section_implications(profiles),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path
