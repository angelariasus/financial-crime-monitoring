"""The investigator desk (Streamlit): the case queue, a case, an account, the investigation
queries and the monitoring results, in one of two modes.

* **bundle** (default): reads the precomputed bundle (``FINCRIME_DESK_BUNDLE``, default
  ``app/bundle``) through ``fincrime.desk.bundle.BundleBackend``; no service, no database, no
  Kafka. This is the mode of the public app.
* **live**: talks to the investigation service (``FINCRIME_API_URL``) through
  ``fincrime.desk.client.ApiClient``; the service reads the Neo4j graph, and the page of live
  alerts follows the streaming scorer's alerts as they reach the graph.

The mode is ``FINCRIME_DESK_MODE``. Pages, the dataset and the open case or account are kept in
the URL's query parameters, so that a view can be linked to.

Run with ``streamlit run app/streamlit_app.py``.
"""

import os
from collections.abc import Mapping, Sequence
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from fincrime.desk import graph_ops
from fincrime.desk.bundle import BundleBackend, BundleError, datasets

PAGES = ("Queue", "Case", "Account", "Investigate", "Monitoring")
LIVE_PAGES = ("Live alerts",)
SPLITS = ("test", "validation", "tail")
TRIGGERS = ("any", "rules", "model", "screening")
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
QUERIES = (
    "Neighbourhood",
    "Money paths",
    "Cycles",
    "Fan-in / fan-out",
    "Shared counterparties",
    "Case subgraph",
)
DEFAULT_BUNDLE = Path(__file__).resolve().parents[3] / "app" / "bundle"
LABEL_NOTE = (
    "Laundering labels, attempts and typologies are the simulator's ground truth, shown to"
    " judge the system; an analyst would not see them."
)


# Configuration and data access --------------------------------------------------------------


def mode() -> str:
    return os.environ.get("FINCRIME_DESK_MODE", "bundle").strip().lower()


def bundle_dir() -> Path:
    return Path(os.environ.get("FINCRIME_DESK_BUNDLE", str(DEFAULT_BUNDLE)))


@st.cache_resource(show_spinner=False)
def bundle_backend(directory: str, dataset: str) -> BundleBackend:
    return BundleBackend(Path(directory), dataset)


@st.cache_resource(show_spinner=False)
def api_client(url: str) -> Any:
    from fincrime.desk.client import ApiClient

    return ApiClient(url)


def backend(dataset: str | None) -> Any:
    if mode() == "live":
        return api_client(os.environ.get("FINCRIME_API_URL", "http://localhost:8000"))
    return bundle_backend(str(bundle_dir()), dataset)


def param(name: str, default: str | None = None) -> str | None:
    value = st.query_params.get(name)
    return value if value else default


def go(page: str, **values: str) -> None:
    """Open ``page`` with ``values`` in the URL (and rerun)."""
    st.query_params.clear()
    st.query_params["page"] = page
    dataset = st.session_state.get("dataset")
    if dataset:
        st.query_params["dataset"] = dataset
    for key, value in values.items():
        st.query_params[key] = value
    # The page radio keeps its own state: the next run sets it before it is drawn.
    st.session_state["goto_page"] = page
    st.rerun()


# Formatting ---------------------------------------------------------------------------------


def usd(value: float | None) -> str:
    return "-" if value is None else f"${value:,.0f}"


def score_text(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


# The columns of an account's alerts, in order (the score is the scenario's own quantity).
ALERT_COLUMNS = ("time", "scenario_id", "unit", "severity", "score", "source")


def when(minute: int | None) -> str:
    return graph_ops.minute_to_iso(minute) or "-"


def transfers_frame(transfers: Sequence[Mapping[str, Any]], subject: str | None) -> pd.DataFrame:
    rows = []
    for t in transfers:
        direction = ""
        if subject:
            direction = (
                "self"
                if t["source"] == t["target"] == subject
                else ("out" if t["source"] == subject else "in")
            )
        rows.append(
            {
                "time": t.get("time") or when(t.get("minute")),
                "direction": direction,
                "from": t["source"],
                "to": t["target"],
                "amount (USD)": t.get("amount_usd"),
                "paid": f"{t.get('amount_paid') or 0:,.2f} {t.get('payment_currency') or ''}",
                "format": t.get("payment_format"),
                "score": t.get("score"),
                "rules": ", ".join(t.get("rule_alerts") or []),
                "laundering (label)": t.get("laundering"),
                "typology (label)": t.get("typology"),
                "transaction": t["transaction_id"],
            }
        )
    return pd.DataFrame(rows)


# The graph view ------------------------------------------------------------------------------


def graph_view(subgraph: Mapping[str, Any], *, key: str, show_labels: bool, height: int = 460):
    """The accounts and transfers of a subgraph with Cytoscape.js (streamlit-cytoscape)."""
    nodes, edges = subgraph.get("nodes", []), subgraph.get("edges", [])
    if not edges and not nodes:
        st.info("No transfers in this window.")
        return
    elements: dict[str, list[dict[str, Any]]] = {"nodes": [], "edges": []}
    for n in nodes:
        group = "SUBJECT" if n.get("focus") else "ACCOUNT"
        if not n.get("focus") and n.get("high_degree"):
            group = "HIGH_DEGREE"
        elif not n.get("focus") and (n.get("cases") or n.get("alerts")):
            group = "ALERTED"
        elements["nodes"].append(
            {"data": {**_scalars(n), "id": n["key"], "label": group, "name": n["key"]}}
        )
    for e in edges:
        group = "TRANSFER"
        if e.get("rule_alerts") or e.get("stream_alert"):
            group = "RULE_ALERT"
        if show_labels and e.get("laundering"):
            group = "LAUNDERING"
        data = _scalars(e)
        data.update(
            {
                "id": e["transaction_id"],
                "source": e["source"],
                "target": e["target"],
                "label": group,
                "amount": usd(e.get("amount_usd")),
            }
        )
        if not show_labels:
            for name in ("laundering", "typology", "attempt_id"):
                data.pop(name, None)
        elements["edges"].append({"data": data})
    try:
        from streamlit_cytoscape import EdgeStyle, NodeStyle, streamlit_cytoscape
    except ImportError:  # the component is optional: fall back to the edge list
        st.dataframe(transfers_frame(edges, None), hide_index=True)
        return
    # Account names stay readable however far the layout zooms out to fit the graph.
    caption = {
        "min-zoomed-font-size": 0,
        "font-size": 11,
        "text-background-color": "#ffffff",
        "text-background-opacity": 0.85,
        "text-background-padding": 2,
    }
    node_styles = [
        NodeStyle("SUBJECT", "#C0392B", "name", "account_balance", custom_styles=caption),
        NodeStyle("ALERTED", "#E67E22", "name", "account_balance", custom_styles=caption),
        NodeStyle("HIGH_DEGREE", "#7F8C8D", "name", "hub", custom_styles=caption),
        NodeStyle("ACCOUNT", "#2C6FB7", "name", "account_balance", custom_styles=caption),
    ]
    edge_styles = [
        EdgeStyle("TRANSFER", "#95A5A6", "amount", directed=True),
        EdgeStyle("RULE_ALERT", "#E67E22", "amount", directed=True),
        EdgeStyle("LAUNDERING", "#C0392B", "amount", directed=True),
    ]
    streamlit_cytoscape(elements, "cose", node_styles, edge_styles, height=height, key=key)
    legend = "Red node: the subject; orange: accounts with cases or alerts; grey: high-degree."
    legend += " Orange edge: a transaction rule alerted on it."
    if show_labels:
        legend += " Red edge: laundering (label)."
    if subgraph.get("truncated"):
        legend += " The result was cut at its limit."
    st.caption(legend)


def _scalars(record: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in record.items():
        if isinstance(v, list):
            out[k] = ", ".join(str(x) for x in v)
        elif isinstance(v, str | int | float | bool) or v is None:
            out[k] = v
    return out


def timeline(transfers: Sequence[Mapping[str, Any]], subject: str, show_labels: bool) -> None:
    """The case's transfers over time, in and out of the subject, by dollar amount."""
    import altair as alt

    if not transfers:
        st.info("No transfers in the case window.")
        return
    rows = []
    for t in transfers:
        direction = "out" if t["source"] == subject else "in"
        rows.append(
            {
                "time": datetime.fromisoformat(t.get("time") or when(t["minute"])),
                "amount_usd": max(t.get("amount_usd") or 0.01, 0.01),
                "direction": direction,
                "counterparty": t["target"] if direction == "out" else t["source"],
                "score": t.get("score"),
                "format": t.get("payment_format"),
                "marker": "laundering (label)" if show_labels and t.get("laundering") else "-",
            }
        )
    frame = pd.DataFrame(rows)
    chart = (
        alt.Chart(frame)
        .mark_point(filled=True, size=90)
        .encode(
            x=alt.X("time:T", title="time (data clock, UTC)"),
            y=alt.Y("amount_usd:Q", scale=alt.Scale(type="log"), title="amount (USD, log)"),
            color=alt.Color(
                "direction:N", scale=alt.Scale(domain=["in", "out"], range=["#2C6FB7", "#C0392B"])
            ),
            shape=alt.Shape("marker:N", title=None),
            tooltip=["time:T", "direction", "counterparty", "amount_usd", "score", "format"],
        )
        .properties(height=220)
    )
    st.altair_chart(chart)


# Pages ---------------------------------------------------------------------------------------


def queue_page(api: Any, show_labels: bool) -> None:
    st.header("Case queue")
    st.caption(
        "Cases ranked by the combined score within each review day, as the prioritisation"
        " produced them; the analysts' capacity sets how many are reviewed."
    )
    summary = api.summary() or {}
    queue_info = summary.get("queue") or {}
    columns = st.columns(4)
    split = columns[0].selectbox("Split", SPLITS, key="queue_split")
    days = api.queue_days(split) or []
    day_names = ["all days", *(d["review_day"] for d in days)]
    day = columns[1].selectbox("Review day", day_names, key="queue_day")
    trigger = columns[2].selectbox("Opened by", TRIGGERS, key="queue_trigger")
    typologies = ["any", *TYPOLOGIES]
    typology = columns[3].selectbox("Typology (label)", typologies, key="queue_typology")
    capacity_only = st.checkbox(
        "Only cases within capacity", value=mode() == "live", key="queue_capacity"
    )
    min_priority = st.slider("Minimum priority", 0.0, 1.0, 0.0, 0.05, key="queue_priority")
    day_value = None if day == "all days" else day
    cases = api.queue(
        split,
        day=day_value,
        capacity_only=capacity_only,
        trigger=None if trigger == "any" else trigger,
        typology=None if typology == "any" else typology,
        min_priority=min_priority,
        limit=200,
    )
    metric = st.columns(4)
    chosen_days = [d for d in days if day_value in (None, d["review_day"])]
    metric[0].metric("Cases opened", f"{sum(d['cases'] for d in chosen_days):,}")
    metric[1].metric("Within capacity", f"{sum(d['within_capacity'] for d in chosen_days):,}")
    metric[2].metric("Capacity", f"{queue_info.get('cases_per_day', '-')} a day")
    minutes = sum(d.get("minutes") or 0 for d in chosen_days)
    metric[3].metric("Analyst hours", f"{minutes / 60:,.0f}")
    if mode() == "bundle":
        st.info(
            "Offline mode: the queue holds only the bundle's example cases; the counts above"
            " are those of the whole queue."
        )
    if not cases:
        st.warning("No case matches these filters.")
        return
    frame = pd.DataFrame(
        [
            {
                "day": c["review_day"],
                "rank": c.get("rank"),
                "case": c["case_id"],
                "account": c["account_key"],
                "priority": c.get("priority"),
                "model max": c.get("model_max"),
                "transfers": c.get("transactions"),
                "rules": c.get("trigger_rules"),
                "model": c.get("trigger_model"),
                "screening": c.get("trigger_screening"),
                "within capacity": c.get("within_capacity"),
                **(
                    {
                        "laundering (label)": c.get("label_laundering"),
                        "typologies (label)": ", ".join(c.get("typologies") or []),
                    }
                    if show_labels
                    else {}
                ),
            }
            for c in cases
        ]
    )
    st.dataframe(frame, hide_index=True)
    chosen = st.selectbox("Case", [c["case_id"] for c in cases], key="queue_case")
    if st.button("Open case", type="primary", key="queue_open"):
        go("Case", case=chosen)


def _first_case(api: Any) -> str | None:
    for split in SPLITS:
        cases = api.queue(split, capacity_only=False, limit=1)
        if cases:
            return cases[0]["case_id"]
    return None


def case_page(api: Any, show_labels: bool) -> None:
    st.header("Case")
    case_id = param("case") or _first_case(api)
    case_id = st.text_input("Case id", value=case_id or "", key="case_id_input").strip()
    if not case_id:
        st.info("Open a case from the queue.")
        return
    detail = api.case(case_id)
    if detail is None:
        st.error(f"Case {case_id} not found.")
        return
    case = detail["case"]
    subject = case["account_key"]
    top = st.columns(5)
    top[0].metric("Rank that day", case.get("rank") or "-")
    top[1].metric("Priority", score_text(case.get("priority")))
    top[2].metric("Highest model score", score_text(case.get("model_max")))
    top[3].metric("Transfers", case.get("transactions") or len(detail["transfers"]))
    top[4].metric("Analyst minutes", f"{case.get('minutes') or 0:.0f}")
    st.markdown(
        f"**Subject** `{subject}` · review day **{case['review_day']}** · split"
        f" **{case['split']}** · window {case.get('window_start_time')} to"
        f" {case.get('window_end_time')} · "
        + ("**within capacity**" if case.get("within_capacity") else "beyond capacity")
    )
    opened = [n for n in ("rules", "model", "screening") if case.get(f"trigger_{n}")]
    st.markdown("Opened by: " + (", ".join(opened) or "-"))
    if show_labels:
        if case.get("label_laundering"):
            st.warning(
                f"Label: laundering ({case.get('label_laundering_transactions')} transfers,"
                f" {usd(case.get('label_laundering_usd'))}); typologies:"
                f" {', '.join(case.get('typologies') or []) or 'none listed'}"
            )
        else:
            st.info("Label: no laundering in this case.")
        st.caption(LABEL_NOTE)
    if st.button("Open the subject account", key="case_account"):
        go("Account", account=subject)

    st.subheader("Why it is in the queue")
    reasons = case.get("reasons") or []
    groups = {"priority": [], "rule": [], "screening": [], "model": []}
    for r in reasons:
        groups.setdefault(r["kind"], []).append(r)
    left, right = st.columns(2)
    with left:
        st.markdown("**Priority (combined score terms)**")
        for r in groups["priority"]:
            st.markdown(f"- {r['text']}")
        st.markdown("**Rules that fired**")
        for r in groups["rule"]:
            st.markdown(f"- {r['text']}")
        if not groups["rule"]:
            st.markdown("- none")
        for r in groups["screening"]:
            st.markdown(f"**Screening**: {r['text']}")
    with right:
        st.markdown("**Model (LightGBM score and SHAP reason codes)**")
        for r in groups["model"]:
            if r["code"] == "score":
                st.markdown(f"- {r['text']}")
        if not groups["model"]:
            st.markdown("- not explained (outside the explained part of the queue)")
    if detail["alerts"]:
        st.markdown("**Rule alerts in the case**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "scenario": a.get("scenario_id"),
                        "unit": a.get("unit"),
                        "severity": a.get("severity"),
                        "quantity": a.get("score_parameter"),
                        "value": a.get("score"),
                        "time": a.get("time"),
                    }
                    for a in detail["alerts"]
                ]
            ),
            hide_index=True,
        )

    st.subheader("Timeline")
    timeline(detail["transfers"], subject, show_labels)
    frame = transfers_frame(detail["transfers"], subject)
    if not show_labels:
        frame = frame.drop(columns=["laundering (label)", "typology (label)"])
    st.dataframe(frame, hide_index=True)

    st.subheader("Account graph")
    st.caption(
        "The subject's transfers in the case window, the transfers among its counterparties"
        " in the same window and the alerts on all of them."
    )
    sub = api.case_subgraph(case_id)
    if sub:
        graph_view(sub["subgraph"], key=f"case-graph-{case_id}", show_labels=show_labels)


def account_page(api: Any, show_labels: bool) -> None:
    st.header("Account")
    prefix = st.text_input(
        "Search accounts (key or account number prefix)",
        value=param("account") or "",
        key="account_search",
    ).strip()
    if len(prefix) < 2:
        st.info("Type at least two characters of an account key or number.")
        return
    found = api.search_accounts(prefix, limit=20)
    keys = [a["key"] for a in found]
    if not keys:
        st.warning("No account matches.")
        return
    chosen = st.selectbox("Account", keys, key="account_choice")
    detail = api.account(chosen)
    if detail is None:
        st.error(f"Account {chosen} not found.")
        return
    acc, activity = detail["account"], detail["activity"]
    cols = st.columns(4)
    cols[0].metric("Sent", f"{activity.get('sent') or 0:,}")
    cols[1].metric("Received", f"{activity.get('received') or 0:,}")
    cols[2].metric("USD sent", usd(activity.get("usd_sent")))
    cols[3].metric("USD received", usd(activity.get("usd_received")))
    holder = (detail.get("entity") or {}).get("type") or "-"
    bank = detail.get("bank") or {}
    st.markdown(
        f"`{acc['key']}` · holder type **{holder}** · bank country"
        f" **{bank.get('country') or 'not given'}** ·"
        f" {'high-degree account' if acc.get('high_degree') else 'regular account'} · first"
        f" transfer {activity.get('first_sent_time') or activity.get('first_received_time')}"
    )
    if acc.get("screening_alert"):
        st.warning(f"Sanctions screening hit (score {score_text(acc.get('screening_score'))}).")
    st.markdown("**Cases**")
    if detail["cases"]:
        cases = pd.DataFrame(detail["cases"])
        if not show_labels and "label_laundering" in cases:
            cases = cases.drop(columns=["label_laundering"])
        st.dataframe(cases, hide_index=True)
        left, _ = st.columns(2)
        target = left.selectbox(
            "Open a case", [c["case_id"] for c in detail["cases"]], key="account_case"
        )
        if left.button("Open case", key="account_open_case"):
            go("Case", case=target)
    else:
        st.markdown("none")
    st.markdown("**Alerts**")
    if detail["alerts"]:
        alerts = pd.DataFrame(detail["alerts"])
        st.dataframe(
            alerts[[c for c in ALERT_COLUMNS if c in alerts]],
            hide_index=True,
            column_config={"score": st.column_config.NumberColumn("score", format="%.2f")},
        )
    else:
        st.markdown("none")
    if show_labels and detail["attempts"]:
        st.markdown("**Laundering attempts it takes part in (labels)**")
        attempts = pd.DataFrame(
            [
                {
                    "attempt": a.get("attempt_id"),
                    "typology": a.get("typology"),
                    "detail": a.get("detail"),
                    "transfers": a.get("transactions"),
                    "first": when(a.get("first_minute")),
                    "last": when(a.get("last_minute")),
                }
                for a in detail["attempts"]
            ]
        )
        st.dataframe(attempts, hide_index=True)

    st.subheader("Neighbourhood")
    start, end = window_inputs(api, chosen, "account")
    hops = st.slider("Hops", 1, 3, 1, key="account_hops")
    sub = api.neighbourhood(chosen, start, end, hops=hops, per_node=25, max_edges=300)
    graph_view(sub, key=f"account-graph-{chosen}-{hops}-{start}", show_labels=show_labels)


def window_inputs(api: Any, account: str, name: str) -> tuple[int, int]:
    """A range of days, by default the day of the account's latest transfer."""
    default = api.default_window(account)
    if default is None:
        activity = (api.account(account) or {}).get("activity") or {}
        last = max(
            (m for m in (activity.get("last_sent"), activity.get("last_received")) if m),
            default=None,
        )
        if last is None:
            return 0, graph_ops.MINUTES_PER_DAY
        start_day = graph_ops.MINUTES_PER_DAY * (last // graph_ops.MINUTES_PER_DAY)
        default = (start_day, start_day + graph_ops.MINUTES_PER_DAY)
    first = datetime.fromisoformat(graph_ops.minute_to_iso(default[0]))
    last_day = datetime.fromisoformat(graph_ops.minute_to_iso(default[1] - 1))
    chosen = st.date_input(
        "Window (days)", value=(first.date(), last_day.date()), key=f"{name}_window"
    )
    days = list(chosen) if isinstance(chosen, tuple) else [chosen]
    low, high = days[0], days[-1]
    return _minutes(datetime.combine(low, time())), _minutes(
        datetime.combine(high, time()) + timedelta(days=1)
    )


def _minutes(moment: datetime) -> int:
    return graph_ops.iso_to_minute(moment.strftime("%Y-%m-%dT%H:%M"))


def investigate_page(api: Any, show_labels: bool) -> None:
    st.header("Investigation queries")
    st.caption(
        "The same queries run as Cypher against Neo4j (live) or over the bundle's transfers"
        " (offline). High-degree accounts are not passed through."
    )
    query = st.selectbox("Query", QUERIES, key="query_kind")
    first = _first_case(api)
    case_default = param("case") or first or ""
    case_detail = api.case(case_default) if case_default else None
    subject = case_detail["case"]["account_key"] if case_detail else ""
    if query in ("Fan-in / fan-out", "Case subgraph"):
        case_id = st.text_input("Case id", value=case_default, key="query_case").strip()
        if query == "Fan-in / fan-out":
            days = st.slider("Days before the end of the case window", 1, 7, 1, key="query_days")
            result = api.fan(case_id, lookback_days=days)
            if result is None:
                st.error("Case not found.")
                return
            cols = st.columns(2)
            cols[0].metric("Fan-in (payers)", result["fan_in"])
            cols[1].metric("Fan-out (payees)", result["fan_out"])
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "direction": r["direction"],
                            "counterparty": r["counterparty"],
                            "transfers": r["transfers"],
                            "USD": r["usd"],
                            "first": r.get("first_time"),
                            "last": r.get("last_time"),
                        }
                        for r in result["counterparties"]
                    ]
                ),
                hide_index=True,
            )
            graph_view(result["subgraph"], key=f"fan-{case_id}-{days}", show_labels=show_labels)
        else:
            result = api.case_subgraph(case_id)
            if result is None:
                st.error("Case not found.")
                return
            st.markdown(
                f"{len(result['subgraph']['edges'])} transfers, {len(result['alerts'])}"
                " alerts on the accounts"
            )
            graph_view(result["subgraph"], key=f"sub-{case_id}", show_labels=show_labels)
        return
    key = st.text_input("Account", value=subject, key="query_account").strip()
    if not key:
        st.info("Give an account key.")
        return
    start, end = window_inputs(api, key, "query")
    if query == "Neighbourhood":
        hops = st.slider("Hops", 1, 3, 2, key="query_hops")
        sub = api.neighbourhood(key, start, end, hops=hops, per_node=25, max_edges=400)
        st.markdown(f"{len(sub['nodes'])} accounts, {len(sub['edges'])} transfers")
        graph_view(sub, key=f"nb-{key}-{hops}-{start}-{end}", show_labels=show_labels)
    elif query in ("Money paths", "Cycles"):
        hops = st.slider("Most transfers in a chain", 2, 6, 4, key="query_chain")
        if query == "Money paths":
            target = st.text_input("To account", value="", key="query_target").strip()
            if not target:
                st.info("Give the receiving account.")
                return
            result = api.money_paths(key, target, start, end, hops=hops, limit=25)
        else:
            result = api.cycles(key, start, end, hops=hops, ordered=True, limit=25)
        st.markdown(f"{len(result['paths'])} chains found (each transfer no earlier than the last)")
        for i, path in enumerate(result["paths"][:10], 1):
            st.markdown(
                f"{i}. "
                + " → ".join(
                    [
                        path[0]["source"],
                        *(f"{t['target']} ({usd(t.get('amount_usd'))})" for t in path),
                    ]
                )
            )
        graph_view(result["subgraph"], key=f"paths-{query}-{key}-{hops}", show_labels=show_labels)
    else:
        result = api.shared_counterparties(key, start, end, limit=20, max_shared=10)
        st.dataframe(pd.DataFrame(result["accounts"]), hide_index=True)
        graph_view(result["subgraph"], key=f"shared-{key}-{start}", show_labels=show_labels)


def monitoring_page(api: Any, show_labels: bool) -> None:
    st.header("Monitoring results")
    summary = api.summary() or {}
    st.caption(
        f"{summary.get('dataset')}: aggregates of the batch pipeline, the case queue, the"
        " streaming scorer and the independent validation (IBM AMLworld synthetic data,"
        " CDLA-Sharing-1.0)."
    )
    queue = summary.get("queue") or {}
    model = summary.get("model") or {}
    stream = summary.get("streaming") or {}
    test = (queue.get("splits") or {}).get("test") or {}
    cols = st.columns(4)
    cols[0].metric("Laundering transfers reached (test)", _pct(test.get("recall_transactions")))
    cols[1].metric("Attempts reached (test)", _pct(test.get("recall_attempts")))
    cols[2].metric("Per analyst hour", f"{test.get('transactions_per_hour') or 0:.2f}")
    cols[3].metric("Queue precision", _pct(test.get("precision")))
    st.caption(
        f"Queue strategy {queue.get('strategy')} at {queue.get('cases_per_day')} cases a day"
        " (an assumed capacity)."
    )
    if queue.get("strategies"):
        st.markdown("**Strategies on test, at the same capacity**")
        st.dataframe(
            pd.DataFrame([{"strategy": k, **v} for k, v in queue["strategies"].items()]),
            hide_index=True,
        )
    if model.get("test"):
        st.markdown("**The LightGBM champion on test**")
        points = model["test"].get("points") or {}
        st.dataframe(
            pd.DataFrame([{"operating point": k, **v} for k, v in points.items()]),
            hide_index=True,
        )
        st.markdown(
            f"PR-AUC {model['test']['pr_auc']:.3f}, ROC-AUC {model['test']['roc_auc']:.3f} on"
            f" {model['test']['transactions']:,} test transfers."
        )
    if stream:
        parity = stream.get("parity") or {}
        latency = stream.get("latency_ms") or {}
        throughput = stream.get("throughput") or {}
        cols = st.columns(3)
        if parity:
            share = parity["values_exact"] / max(parity["values_compared"], 1)
            cols[0].metric("Streaming features equal to batch", f"{100 * share:.3f}%")
        cols[1].metric(
            "Scorer throughput", f"{throughput.get('transactions_per_second') or 0:,.0f} tx/s"
        )
        if latency:
            cols[2].metric("Latency p50 / p99", f"{latency.get('p50')} / {latency.get('p99')} ms")
    findings = summary.get("findings") or []
    if findings:
        st.subheader("Validation findings")
        severity = st.multiselect(
            "Severity", ["high", "medium", "low"], ["high", "medium", "low"], key="findings_sev"
        )
        rows = [f for f in findings if f.get("severity") in severity]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": f["id"],
                        "severity": f["severity"],
                        "status": f.get("status"),
                        "component": f["component"],
                        "title": f["title"],
                    }
                    for f in rows
                ]
            ),
            hide_index=True,
        )
        for f in rows[:5]:
            with st.expander(f"{f['id']}: {f['title']}"):
                st.markdown(f["recommendation"] or "")
    cards = summary.get("model_cards") or {}
    if cards:
        st.subheader("Model cards")
        name = st.selectbox("Model card", list(cards), key="model_card")
        with st.container(border=True):
            st.markdown(cards[name])


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def live_alerts_page(api: Any, show_labels: bool) -> None:
    st.header("Live alerts")
    st.caption(
        "Alerts of the streaming scorer as they reach the graph (fincrime graph-sync);"
        " refreshed every 5 seconds."
    )

    @st.fragment(run_every=5)
    def table() -> None:
        alerts = api.stream_alerts(limit=100)
        if not alerts:
            st.info("No streaming alert in the graph yet.")
            return
        st.metric("Latest alerts shown", len(alerts))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "event time": a.get("time"),
                        "accounts": ", ".join(a.get("accounts") or []),
                        "score": a.get("score"),
                        "model": a.get("model"),
                        "rules": ", ".join(a.get("rules") or []),
                        "amount (USD)": a.get("amount_usd"),
                    }
                    for a in alerts
                ]
            ),
            hide_index=True,
        )

    table()


RENDERERS = {
    "Queue": queue_page,
    "Case": case_page,
    "Account": account_page,
    "Investigate": investigate_page,
    "Monitoring": monitoring_page,
    "Live alerts": live_alerts_page,
}


def main() -> None:
    st.set_page_config(page_title="AML investigator desk", page_icon=":mag:", layout="wide")
    st.sidebar.title("AML investigator desk")
    if mode() == "live":
        dataset = None
        try:
            api = backend(None)
            health = api.health()
        except Exception as error:
            st.error(f"The investigation service is not reachable: {error}")
            return
        st.sidebar.markdown(
            f"Live: **{health['dataset']}** · graph {'up' if health['graph'].get('ok') else 'down'}"
        )
        pages = (*PAGES, *LIVE_PAGES)
    else:
        try:
            names = datasets(bundle_dir())
        except BundleError as error:
            st.error(str(error))
            return
        wanted = param("dataset", names[0])
        dataset = st.sidebar.selectbox(
            "Dataset", names, index=names.index(wanted) if wanted in names else 0
        )
        st.session_state["dataset"] = dataset
        api = backend(dataset)
        st.sidebar.markdown("Offline: example cases from the bundle")
        pages = PAGES
    current = param("page", "Queue")
    goto = st.session_state.pop("goto_page", None)
    if goto in pages:
        st.session_state["page_choice"] = goto
    elif st.session_state.get("page_choice") not in pages:
        st.session_state["page_choice"] = current if current in pages else pages[0]
    page = st.sidebar.radio("Page", pages, key="page_choice")
    if page != current:
        st.query_params["page"] = page
    show_labels = st.sidebar.toggle("Show simulator labels", value=True, key="labels")
    note = "IBM AMLworld synthetic data (CDLA-Sharing-1.0)."
    if mode() != "live":
        note += " Identifiers in the bundle are pseudonyms."
    st.sidebar.caption(note)
    RENDERERS[page](api, show_labels)
