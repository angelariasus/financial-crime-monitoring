"""``docs/investigation.md`` and its chart, from the graph's and the service's measurements.

``fincrime investigation-report --dataset HI-Small HI-Medium`` reads, for each dataset,
``gold/graph/export.json`` (the bulk files), ``<data dir>/neo4j/import/<dataset>/import.json``,
``import.log`` and ``store.json`` (the bulk import and the store), ``gold/graph/index.json`` (the
schema and the graph's counts), ``gold/service/parity.json`` and ``bench.json`` (the service), and
the bundle's manifest, and writes ``docs/figures/investigation_latency.png`` and
``docs/investigation.md``. The queries are described from the comments of their ``.cypher``
files and the endpoints from the service's OpenAPI document, so the write-up follows the code.
Only aggregates: no account, transaction or score.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from fincrime import cypher
from fincrime.datasets import DatasetPaths
from fincrime.report import INK, MUTED, SECONDARY, SOURCE_NOTE, _style

DATASET_COLORS = {"HI-Small": "#2a78d6", "HI-Medium": "#eb6834"}
QUERY_FILES = (
    "queue",
    "case",
    "account",
    "account_search",
    "neighbourhood_hop",
    "money_paths",
    "cycles",
    "fan",
    "shared_counterparties",
    "case_subgraph",
    "stream_alerts",
    "upsert_stream_alerts",
)
ENDPOINTS = (
    "queue_days",
    "queue",
    "case",
    "case_subgraph",
    "fan",
    "account",
    "search",
    "neighbourhood",
    "cycles",
    "paths",
    "shared",
)
STAGES = ("Node import", "Relationship import", "Relationship linking", "Post processing")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _seconds(text: str) -> float:
    """``1m 33s 629ms`` as seconds."""
    total = 0.0
    for value, unit in re.findall(r"(\d+)(ms|s|m|h)", text):
        total += int(value) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def parse_import_log(text: str) -> dict[str, Any]:
    """Stage times, totals and peak memory from the output of ``neo4j-admin``."""
    out: dict[str, Any] = {"stages_s": {}}
    for stage in STAGES:
        match = re.search(rf"{stage} COMPLETED in ([0-9hms ]+)", text)
        if match:
            out["stages_s"][stage] = round(_seconds(match.group(1)), 1)
    match = re.search(r"IMPORT DONE in ([0-9hms ]+)", text)
    if match:
        out["done_s"] = round(_seconds(match.group(1)), 1)
    for name in ("nodes", "relationships", "properties"):
        match = re.search(rf"(\d+) {name}\n", text)
        if match:
            out[name] = int(match.group(1))
    match = re.search(r"Peak memory usage: ([0-9.]+)(GiB|MiB)", text)
    if match:
        value = float(match.group(1))
        out["peak_gib"] = value if match.group(2) == "GiB" else value / 1024
    return out


def load_dataset(data_dir: Path, dataset: str) -> dict[str, Any]:
    paths = DatasetPaths(data_dir, dataset)
    imports = paths.graph_import_dir
    log = imports / "import.log"
    return {
        "dataset": dataset,
        "export": _read(paths.graph_dir / "export.json"),
        "import": _read(imports / "import.json"),
        "import_log": parse_import_log(log.read_text(encoding="utf-8")) if log.exists() else None,
        "store": _read(imports / "store.json"),
        "index": _read(paths.graph_dir / "index.json"),
        "parity": _read(paths.service_dir / "parity.json"),
        "bench": _read(paths.service_dir / "bench.json"),
    }


# The chart ------------------------------------------------------------------------------------


def latency_figure(results: Sequence[dict[str, Any]], path: Path) -> Path:
    """Median and 95th percentile of each read endpoint, by dataset."""
    with_bench = [r for r in results if r["bench"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    width = 0.8 / max(len(with_bench), 1)
    x = np.arange(len(ENDPOINTS))
    for i, result in enumerate(with_bench):
        endpoints = result["bench"]["endpoints"]
        p50 = [endpoints.get(e, {}).get("p50", np.nan) for e in ENDPOINTS]
        p95 = [endpoints.get(e, {}).get("p95", np.nan) for e in ENDPOINTS]
        color = DATASET_COLORS.get(result["dataset"], SECONDARY)
        offset = (i - (len(with_bench) - 1) / 2) * width
        ax.bar(x + offset, p50, width * 0.9, color=color, label=f"{result['dataset']} median")
        ax.scatter(x + offset, p95, color=INK, marker="_", s=120, zorder=3)
    ax.scatter([], [], color=INK, marker="_", s=120, label="95th percentile")
    ax.set_yscale("log")
    ax.set_xticks(x, [e.replace("_", " ") for e in ENDPOINTS], rotation=35, ha="right")
    ax.set_ylabel("milliseconds per request (log)")
    ax.set_title("Read endpoints of the investigation service, against Neo4j")
    low, high = ax.get_ylim()
    ax.set_ylim(low, high * 12)  # room for the legend above the bars
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# The write-up ---------------------------------------------------------------------------------


def _n(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.1f}"
    return f"{int(value):,}"


def _gb(value: Any) -> str:
    return "-" if value is None else f"{value / 1e9:,.2f} GB"


def _time(seconds: Any) -> str:
    if seconds is None:
        return "-"
    seconds = float(seconds)
    if seconds < 120:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.1f} min"


def query_description(name: str) -> tuple[str, str]:
    """The description and the parameter line of a ``.cypher`` file's leading comments."""
    text: list[str] = []
    params: list[str] = []
    for line in cypher.source(name).splitlines():
        if not line.startswith("//"):
            break
        line = line[2:].strip()
        # The parameter list starts at the first line that starts with a parameter.
        (params if params or line.startswith("$") else text).append(line)
    return _escape(" ".join(text)), " ".join(params)


def _escape(text: str) -> str:
    """Markdown table text: reStructuredText literals as code, angle brackets escaped."""
    return text.replace("``", "`").replace("<", "&lt;").replace(">", "&gt;")


def endpoint_rows() -> list[tuple[str, str, str]]:
    """Method, path and summary of every endpoint, from the service's OpenAPI document."""
    from fincrime.service import create_app

    class _Empty:
        mode = "none"
        dataset = "HI-Small"

    schema = create_app(_Empty()).openapi()
    rows = []
    for path, methods in schema["paths"].items():
        for method, operation in methods.items():
            doc = operation.get("description") or operation.get("summary") or ""
            rows.append((method.upper(), path, _escape(" ".join(doc.split()))))
    return rows


def _graph_table(results: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| | " + " | ".join(r["dataset"] for r in results) + " |",
        "| --- |" + " ---: |" * len(results),
    ]

    def row(label: str, values: list[str]) -> None:
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    counts = [((r["index"] or {}).get("counts") or {}) for r in results]
    exports = [r["export"] or {} for r in results]
    for kind in ("Account", "Entity", "Bank", "Case", "Alert", "Attempt"):
        row(
            f"`:{kind}` nodes",
            [
                _n((c.get("node") or {}).get(kind) or e.get("counts", {}).get(kind))
                for c, e in zip(counts, exports, strict=True)
            ],
        )
    for kind in ("TRANSFER", "RAISED_ON", "CONCERNS", "INCLUDES", "HOLDS", "HELD_AT", "INVOLVES"):
        row(
            f"`:{kind}` relationships",
            [
                _n((c.get("relationship") or {}).get(kind) or e.get("counts", {}).get(kind))
                for c, e in zip(counts, exports, strict=True)
            ],
        )
    row("CSV files written", [_gb(e.get("csv_bytes")) for e in exports])
    row(
        "`graph-export` (pyarrow, no Spark)",
        [_time((e.get("timings_s") or {}).get("total_s")) for e in exports],
    )
    logs = [r["import_log"] or {} for r in results]
    imports = [r["import"] or {} for r in results]
    row("`neo4j-admin database import full`", [_time(i.get("seconds")) for i in imports])
    for stage in STAGES:
        row(f"... {stage.lower()}", [_time(log.get("stages_s", {}).get(stage)) for log in logs])
    row(
        "import peak memory",
        [f"{log['peak_gib']:.2f} GiB" if log.get("peak_gib") else "-" for log in logs],
    )
    row("properties imported", [_n(log.get("properties")) for log in logs])
    row("store after the import", [_gb(i.get("store_bytes")) for i in imports])
    indexes = [((r["index"] or {}).get("schema") or {}) for r in results]
    row(
        "constraints and indexes online (`graph-index`)",
        [_time(s.get("online_s")) for s in indexes],
    )
    row("store with the indexes", [_gb((r["store"] or {}).get("store_bytes")) for r in results])
    return lines


def write_investigation_doc(
    results: Sequence[dict[str, Any]], bundle: dict[str, Any] | None, path: Path
) -> Path:
    names = " and ".join(r["dataset"] for r in results)
    lines = [
        f"# Investigation graph, service and desk: AMLworld {names}",
        "",
        "Generated by `fincrime investigation-report --dataset "
        + " ".join(r["dataset"] for r in results)
        + "` from the measurements of `fincrime graph-export`, the bulk import, `fincrime"
        " graph-index`, `fincrime api-parity` and `fincrime api-bench`, the comments of the"
        " Cypher files and the service's OpenAPI document. The numbers are aggregate statistics"
        " derived from IBM's **AMLworld** synthetic data (Altman et al., NeurIPS 2023), released"
        " under the [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) licence; no account,"
        " transaction or score of the data appears here. The desk's bundle, the one place where"
        " rows of the data are kept, is described below.",
        "",
        "The detectors raise alerts and the queue ranks cases (`docs/prioritisation.md`); an"
        " analyst then has to look at a case: its transfers, why it was raised, the accounts"
        " around it and how money moved between them. This layer serves that: the transactions"
        " as a graph in Neo4j with the alerts, cases, scores and labels on it, investigation"
        " queries in Cypher, a FastAPI service over the graph that also scores new transfers"
        " with the streaming scorer's state, and a Streamlit desk on top, which runs against the"
        " service or, offline, on a small pseudonymised bundle.",
        "",
        "## The graph",
        "",
        "Neo4j Community 2026.10.2 (`neo4j:2026.10.2-community`, GPL-3.0) under the `graph`"
        " compose profile, its store in the project's `neo4j-data` volume. Community serves one"
        " database at a time; each dataset has its own (`hi-small`, `hi-medium`) and"
        " `FINCRIME_NEO4J_DATABASE` picks the one the server opens.",
        "",
        "- `(:Account {key})` with the high-degree segment and the screening result,"
        " `(:Entity)-[:HOLDS]->(:Account)-[:HELD_AT]->(:Bank)`;",
        "- `(:Account)-[:TRANSFER]->(:Account)`, one relationship per transaction: the published"
        " fields, the amount in US dollars, the split, the champion's batch score (validation,"
        " test, tail), the transaction rules that alerted on it and, as the simulator's labels,"
        " laundering, attempt and typology;",
        "- `(:Alert)-[:RAISED_ON]->(:Account)`: every rule alert (an account alert on its account,"
        " a transaction alert on both ends of the transfer), and the streaming scorer's alerts as"
        " they arrive;",
        "- `(:Case)-[:CONCERNS]->(:Account)` and `(:Case)-[:INCLUDES]->(:Alert)`: the queue's"
        " cases with their rank, priority, capacity flag, window, reason codes and labels;",
        "- `(:Attempt)-[:INVOLVES]->(:Account)`: the laundering attempts of the patterns file.",
        "",
        "**Bulk load.** `fincrime graph-export` writes one CSV file per node and relationship"
        " type (the transfers one file a day) and the argument file of `neo4j-admin database"
        " import full`, which the `neo4j-import` service runs with the server stopped. Two"
        " details of the tool shaped the files: `--nodes` and `--relationships` take any number"
        " of values, so in the argument file they come before the flags (the database name"
        " that follows would otherwise be read as one more file); and Community's record store"
        " takes no schema file at import time, so `fincrime graph-index` creates the constraints"
        " and indexes afterwards. Neo4j can also import Parquet directly; CSV keeps the files"
        " readable and the same for both loaders. **Incremental loads** go through the Python"
        " driver with batched `UNWIND` statements: the streaming alerts (`fincrime graph-sync`)"
        " and, in the tests, whole made-up graphs.",
        "",
        *_graph_table(results),
        "",
        "## Investigation queries",
        "",
        "Each query is a file of `src/fincrime/cypher/`; its parameters go to the driver, and the"
        " only text substituted is the upper bound of a quantified path pattern, a whole number"
        " the service bounds. Two rules hold in all of them: a time window bounds every"
        " transfer, and **high-degree accounts are not passed through** (the 15 accounts with"
        " 500 or more counterparties reach most of the graph in two hops; `docs/rules.md`). The"
        " desk's offline mode answers the same questions over the bundle's transfers"
        " (`fincrime/desk/graph_ops.py`), and a test runs both on one made-up graph in a live"
        " Neo4j and requires the same answers.",
        "",
        "| Query | What it returns | Parameters |",
        "| --- | --- | --- |",
    ]
    for name in QUERY_FILES:
        text, params = query_description(name)
        shown = f"`{params}`" if params else ""
        lines.append(f"| `{name}.cypher` | {text} | {shown} |")
    lines += [
        "",
        "The k-hop neighbourhood runs hop by hop (`neighbourhood_hop.cypher`, the largest"
        " transfers of each frontier account first) so that each hop's frontier is capped;"
        " money paths and cycles are quantified path patterns whose transfers must be in time"
        " order, the shape of the cycle, stack and scatter-gather typologies.",
        "",
        "## The service",
        "",
        "FastAPI (`fincrime serve`, the `api` compose service in the stream image) over the"
        " graph, with Pydantic models and the OpenAPI document at `/docs`. Errors: 404 for an"
        " unknown case or account, 422 for invalid parameters or transfers (windows are at most"
        " 31 days), 409 for a transfer out of event-time order or scored already, 503 while the"
        " scorer's state is built or when the graph is unreachable. The Neo4j password comes from"
        " `FINCRIME_NEO4J_PASSWORD`; the default in `docker-compose.yml` is for a local machine.",
        "",
        "| Method | Path | What |",
        "| --- | --- | --- |",
    ]
    for method, route, doc in endpoint_rows():
        if route in ("/openapi.json", "/docs", "/redoc"):
            continue
        lines.append(f"| {method} | `{route}` | {doc} |")
    lines += [
        "",
        "![Latency of the read endpoints](figures/investigation_latency.png)",
        "",
    ]
    for result in results:
        bench = result["bench"]
        if not bench:
            continue
        lines.append(
            f"- **{result['dataset']}** ({bench['cases']} cases of the test queue, each request"
            " once after a warm-up request): "
            + "; ".join(
                f"{name.replace('_', ' ')} {bench['endpoints'][name]['p50']:.0f} ms median,"
                f" {bench['endpoints'][name]['p95']:.0f} ms p95"
                for name in ENDPOINTS
                if name in bench["endpoints"]
            )
            + "."
        )
    lines += [
        "",
        "## Scoring through the service",
        "",
        "`POST /score` and `POST /score/batch` are the streaming scorer without Kafka: the same"
        " online state (`fincrime/stream_state.py`), built the same way from the silver"
        " transfers before the test split (in the background at start-up), the same LightGBM"
        " champion and thresholds and the same alert reasons, with the champion's SHAP"
        " contributions on request (`explain`). A posted transfer is described against the"
        " state frozen at the start of its minute, scored and added to the state, as on the"
        " topic. `fincrime api-parity` replays the whole test split through the running service,"
        " the first transfers one request each and the rest in batches of 1,000, and compares"
        " every score with the champion's batch score.",
        "",
    ]
    for result in results:
        parity = result["parity"]
        if not parity:
            lines.append(f"- **{result['dataset']}**: not measured.")
            continue
        flips = sum(parity["decision_flips"].values())
        single = parity["single"]["latency_ms"]
        batch = parity["batch"]
        exact64 = parity.get("scores_exact_float64")
        lines.append(
            f"- **{result['dataset']}**: {parity['transfers']:,} transfers of the {parity['split']}"
            f" split scored through the service; {parity['scores_exact_float32']:,} of"
            f" {parity['with_batch_score']:,} scores equal the batch score in float32"
            + (f" ({exact64:,} in double precision too)" if exact64 is not None else "")
            + (
                f", the largest difference is {parity['score_max_abs_diff']:.1e}"
                if parity["score_max_abs_diff"]
                else ""
            )
            + f" and **{flips} decisions change"
            f" side** of the {len(parity['decision_flips'])} operating points. One transfer a"
            f" request: {single['p50']:.1f} ms median, {single['p99']:.1f} ms p99 (client side,"
            f" {parity['single']['requests']:,} requests); batches of {batch['size']:,}:"
            f" {batch['transfers_per_second']:,.0f} transfers a second. The state was built from"
            f" {parity['scorer']['warm_up_transfers']:,} transfers in"
            f" {_time(parity['scorer']['warm_up_s'])}."
        )
    differ = [
        r["dataset"]
        for r in results
        if r["parity"] and r["parity"]["scores_exact_float32"] < r["parity"]["with_batch_score"]
    ]
    lines += [
        "",
        (
            "Scores that differ come from the feature values that differ, listed in"
            f" `docs/streaming.md` ({', '.join(differ)})."
            if differ
            else "The service computes the same features as the batch job bit for bit (dollar"
            " sums included: both sum them exactly, `docs/streaming.md`), so its scores are the"
            " batch scores."
        ),
        "",
        "## The investigator desk",
        "",
        "A Streamlit app (`app/streamlit_app.py`, `fincrime/desk/`): the case queue with"
        " filters (split, review day, trigger, typology, priority, capacity), a case (its rank and"
        " scores, the reasons: the combined score's terms, the rules that fired, the champion's"
        " SHAP reason codes and any screening hit; the timeline of its transfers; the graph of"
        " the case window), account search with its cases, alerts and neighbourhood, the"
        " investigation queries, and the monitoring results with the findings register and the"
        " model cards. The graph view is"
        " [streamlit-cytoscape](https://pypi.org/project/streamlit-cytoscape/) 0.2.1 (Cytoscape.js,"
        " MIT), a maintained fork of st-link-analysis. The simulator's labels can be shown or"
        " hidden: an analyst would not have them.",
        "",
        "- **Live mode** (`FINCRIME_DESK_MODE=live`, the compose demo): the desk calls the"
        " service, which reads Neo4j; a page follows the streaming alerts as they reach the"
        " graph.",
        "- **Bundle mode** (the default): the desk reads `app/bundle/` and needs no service,"
        " database or broker. This is the mode for Streamlit Community Cloud, which installs the"
        " dependency file next to the entry point (`app/requirements.txt`: Streamlit and the"
        " graph view only) in preference to the repository's `uv.lock`.",
        "",
    ]
    if bundle:
        totals = bundle["totals"]
        per = "; ".join(
            f"{name}: {d['cases']} cases, {d['transfers']} transfers, {d['accounts']} accounts,"
            f" {d['alerts']} alerts"
            for name, d in bundle["datasets"].items()
        )
        lines += [
            f"**The bundle** (`fincrime desk-bundle`, {bundle.get('bytes', 0) / 1e3:,.0f} kB):"
            f" the monitoring results of each dataset as aggregates and {totals['cases']}"
            f" example cases with the {totals['transfers']} transfers that explain them ({per}):"
            " the subject's transfers in the case window, the transfers among its counterparties"
            " and those of the laundering attempts involved. The cases are chosen by fixed rules"
            " (test-split laundering cases within capacity of distinct typologies, small enough"
            " to show whole, then the highest-priority case without laundering), so a rebuild"
            " writes the same files. Every identifier (accounts, transactions, cases, alerts,"
            " holders, banks) is a stable pseudonym, also inside the reason texts, names are"
            " left out, the build fails if more than"
            f" {bundle['settings']['max_transfers']} transfers would be kept or if an original"
            " identifier is left, and the folder carries a `NOTICE`: the rows are IBM's, under"
            " CDLA-Sharing-1.0, and are published as a modified subset under the same licence.",
            "",
        ]
    lines += [
        "![The case queue](figures/desk_queue.png)",
        "",
        "![A case](figures/desk_case.png)",
        "",
        "## The demo",
        "",
        "`docker compose --profile demo up -d desk graph-sync demo-produce demo-score` starts"
        " Kafka, a replay of the test split at 60 times the data's clock, the streaming scorer,"
        " `graph-sync` (the scorer's alerts into the graph, a batch at a time), Neo4j"
        " (bulk-loaded on first start from the export),"
        " the service and the desk in live mode. It needs the dataset's lake up to the case"
        " queue and the streaming side tables, and the graph's files (`fincrime graph-export`).",
        "",
        "## Limits",
        "",
        "- **One database at a time.** Neo4j Community opens one database; switching datasets"
        " restarts the server. Enterprise features (several databases, clustering, online"
        " backup) are not used.",
        "- **Labels in the graph.** The laundering labels are stored to judge the system and to"
        " teach with it; the desk can hide them, but they are in the database.",
        "- **The bundle is a sample.** Offline, the queries see only the bundle's transfers, not"
        " the dataset: a path or a shared counterparty outside them is not found.",
        "- **Scoring order.** The scoring endpoint accepts transfers in event-time order only, as"
        " the one-partition topic does; a real service would need a watermark for late ones.",
        "- **Measured on one laptop**, with the service, the database and the client in the same"
        " virtual machine; latencies include no network.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def render_investigation_report(
    data_dir: Path, datasets: Sequence[str], docs_dir: Path, bundle_dir: Path
) -> list[Path]:
    _style()
    results = [load_dataset(data_dir, d) for d in datasets]
    bundle = _read(bundle_dir / "manifest.json")
    if bundle:
        bundle["bytes"] = sum(p.stat().st_size for p in bundle_dir.iterdir() if p.is_file())
    written = [latency_figure(results, docs_dir / "figures" / "investigation_latency.png")]
    written.append(write_investigation_doc(results, bundle, docs_dir / "investigation.md"))
    return written
