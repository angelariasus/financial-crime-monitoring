"""Reference documents generated from the code and the artefacts: ``docs/architecture.md``,
``docs/methodology.md`` and ``docs/data_dictionary.md`` (``fincrime reference-docs``).

* **Architecture**: the components and the data flow (a Mermaid diagram), the compose services
  and profiles read from ``docker-compose.yml``, the commands read from the CLI's parser, and
  where each artefact lives (``fincrime.datasets.DatasetPaths``).
* **Methodology**: the splits read from ``gold/splits.json``, the evaluation units, the leakage
  controls with the latest prefix checks, how every threshold and capacity was chosen (from the
  rules' evaluation, the champion's operating points and the queue's settings and run), and what
  was decided before and after test was read.
* **Data dictionary**: every table of the lake with its columns and types, read from the Parquet
  schemas (the files' metadata only: no row is read), with what each column means; the feature
  groups from ``features.json``.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.dataset as pds
import yaml

from fincrime.datasets import DatasetPaths
from fincrime.writeup import n, pct, table

CDLA = (
    "The figures and tables are aggregate statistics derived from IBM's **AMLworld** synthetic"
    " data (Altman et al., NeurIPS 2023), released under the"
    " [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) licence; no record of the data appears"
    " here."
)


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write(path: Path, text: str) -> Path:
    text = re.sub(r"\n{3,}", "\n\n", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path


# Architecture ---------------------------------------------------------------------------------

DIAGRAM = """```mermaid
flowchart LR
  subgraph sources[Sources]
    kaggle[AMLworld CSV and patterns<br/>Kaggle, CDLA-Sharing-1.0]
    ofac[OFAC SDN and consolidated lists]
    names[GLEIF companies, Wikidata and<br/>census name parts]
  end
  subgraph batch[Batch: Spark in Docker]
    ingest[ingest and checks] --> bronze[(bronze)] --> silver[(silver)]
    silver --> profile[profile and splits]
    silver --> rules[rules engine]
    silver --> features[features<br/>history, pairs, patterns,<br/>graph snapshots, rule scores]
    rules --> alerts[(alerts and candidates)]
  end
  subgraph models[Models]
    features --> lgbm[LightGBM champion]
    silver --> gnn[GNN challenger<br/>PyTorch Geometric, GPU]
    gnn --> stack[stacked model]
    lgbm --> stack
  end
  subgraph screening_box[Screening]
    ofac --> screen[name screening]
    names --> screen
  end
  kaggle --> ingest
  alerts --> cases[cases: account x day]
  lgbm --> cases
  screen --> cases
  cases --> queue[prioritised queue<br/>capacity per day]
  subgraph stream_box[Streaming]
    producer[producer<br/>replays silver] --> kafka{{Kafka}}
    kafka --> scorer[online scorer<br/>same features, same champion]
    scorer --> kafka
  end
  silver --> producer
  lgbm --> scorer
  subgraph serve_box[Investigation]
    export[graph export] --> neo4j[(Neo4j)]
    neo4j --> api[FastAPI service]
    api --> desk[Streamlit desk, live]
    bundle[(app/bundle<br/>pseudonymised)] --> deskb[Streamlit desk, bundle]
  end
  queue --> export
  alerts --> export
  kafka --> sync[graph sync] --> neo4j
  validation[independent validation] -.-> lgbm
  validation -.-> queue
  validation -.-> scorer
```"""

COMPONENTS = (
    (
        "Ingestion and checks",
        "`download`, `ingest`, `checks`, `transforms`, `patterns`",
        "spark",
        "raw files with checksums; bronze (text as published) and silver (typed) tables; the"
        " quality report",
    ),
    (
        "Profile, splits, exploratory analysis",
        "`profiling`, `splits`, `report`",
        "spark",
        "gold/profile aggregates, gold/splits.json, docs/eda.md",
    ),
    (
        "Rules engine",
        "`scenarios`, `rules`, `rules_eval`, `rules_report`",
        "spark",
        "candidates down to each grid's most permissive value, alerts at the operating"
        " thresholds, thresholds tuned on validation, docs/rules.md",
    ),
    (
        "Features",
        "`features`, `history`, `graph_features`, `fx`",
        "spark",
        "one row per transaction with every feature from strictly earlier rows; graph snapshots;"
        " rule candidates on every split",
    ),
    (
        "LightGBM champion",
        "`model`, `model_report`, `model_writeup`",
        "spark (LightGBM, MLflow)",
        "scores, SHAP of test, metrics.json, the model file, docs/model.md",
    ),
    (
        "GNN challenger",
        "`gnn_data`, `gnn_model`, `gnn_report`",
        "gnn (CUDA)",
        "edge scores, out-of-fold scores, the stacked model, docs/gnn.md",
    ),
    (
        "Sanctions screening",
        "`ofac`, `name_sources`, `names`, `screening`, `screening_bench`, `screening_gold`",
        "spark",
        "OFAC lists, a labelled bench, the threshold-workload curve, screening of each dataset's"
        " entities, docs/screening.md",
    ),
    (
        "Cases and prioritisation",
        "`cases`, `prioritisation`, `reasons`, `queue_settings`",
        "spark",
        "cases (account and review day), the ranked queue with reason codes,"
        " docs/prioritisation.md",
    ),
    (
        "Streaming",
        "`stream_side`, `stream_state`, `stream_kafka`, `stream_parity`, `stream_report`",
        "stream + kafka",
        "side tables from batch, online scores and alerts, parity with batch, latency and"
        " throughput, docs/streaming.md",
    ),
    (
        "Independent validation",
        "`validation*`, `untyped`, `rescoring`, `model_cards`",
        "spark",
        "gold/validation, the findings register, docs/validation.md, the model cards",
    ),
    (
        "Investigation graph and service",
        "`graph_export`, `graph_store`, `cypher/`, `investigation`, `service*`",
        "neo4j, api",
        "bulk-import files, the Neo4j databases, the FastAPI service and its benchmarks,"
        " docs/investigation.md",
    ),
    (
        "Investigator desk",
        "`desk/`, `bundle_build`, `app/streamlit_app.py`",
        "desk, desk-bundle",
        "the Streamlit app in live mode (service) and bundle mode (app/bundle)",
    ),
    (
        "Orchestration",
        "`cli`, `flow`",
        "any",
        "the `fincrime` command and Prefect flows that chain the steps",
    ),
)

SERVICE_ROLES = {
    "spark": "PySpark 4.3 with the project: every batch job, LightGBM, the reports, the tests",
    "gnn": "PyTorch and PyTorch Geometric on the GPU: the GNN challenger and its stack",
    "kafka": "Apache Kafka in KRaft mode, one node",
    "stream": "the producer and the online scorer (Python, no Spark)",
    "neo4j": "the investigation graph, one database per dataset",
    "neo4j-import": "bulk import of a dataset's graph files, once per database",
    "neo4j-test": "a throwaway Neo4j in memory for the graph's integration tests",
    "api": "the FastAPI investigation service and online scoring",
    "graph-index": "creates the graph's constraints and indexes",
    "desk": "the investigator desk on the service (live mode)",
    "desk-bundle": "the investigator desk on app/bundle (bundle mode)",
    "demo-topics": "creates the demo's topics",
    "demo-produce": "replays the test split at 60 times the data's clock",
    "demo-score": "scores the replay online",
    "graph-sync": "adds the online alerts to the graph",
    "screenshots": "headless captures of the desk with Playwright",
}

ARTEFACTS = (
    ("data/raw/<dataset>/", "download", "the published files, with checksums"),
    ("data/lake/<dataset>/bronze/", "ingest", "every field as published, as text"),
    (
        "data/lake/<dataset>/silver/",
        "ingest",
        "typed transactions, accounts, banks, entities and attempts",
    ),
    ("data/lake/<dataset>/quality/report.json", "check", "the data quality checks"),
    ("data/lake/<dataset>/gold/profile/", "profile", "the exploratory aggregates"),
    (
        "data/lake/<dataset>/gold/splits.json",
        "splits",
        "the temporal cut-offs and each split's counts",
    ),
    (
        "data/lake/<dataset>/gold/rules/",
        "rules, rules-eval",
        "candidates, sweeps and the evaluation",
    ),
    ("data/lake/<dataset>/gold/alerts/", "rules", "alerts at the operating thresholds"),
    (
        "data/lake/<dataset>/gold/features/",
        "features",
        "the feature table, snapshots, rule candidates, features.json",
    ),
    ("data/lake/<dataset>/gold/model/<run>/", "train", "metrics.json, scores, SHAP of test"),
    (
        "data/models/<dataset>/",
        "train, gnn-train, validate-runs",
        "model files and search checkpoints",
    ),
    ("data/mlruns/", "train, gnn-train", "the MLflow store"),
    (
        "data/lake/<dataset>/gold/gnn/<run>/",
        "gnn-train, gnn-stack",
        "GNN and stacked scores and metrics",
    ),
    (
        "data/lake/ofac/, data/lake/names/, data/lake/screening/",
        "ofac-ingest, names-download, screening-bench",
        "lists, name sources, the bench",
    ),
    ("data/lake/<dataset>/gold/screening/", "screen", "screening of the dataset's entities"),
    ("data/lake/<dataset>/gold/cases/", "cases", "cases and their labels"),
    (
        "data/lake/<dataset>/gold/prioritisation/<run>/",
        "prioritise",
        "the ranked queue, reasons, metrics",
    ),
    (
        "data/lake/<dataset>/gold/stream/",
        "stream-prepare, stream-score, stream-parity",
        "side tables and runs",
    ),
    ("data/lake/<dataset>/gold/validation/", "validate*", "the validation's parts and reruns"),
    ("data/lake/<dataset>/gold/untyped/", "untyped", "the untyped-laundering detectors"),
    ("data/neo4j/import/<dataset>/", "graph-export", "CSV files for neo4j-admin"),
    (
        "data/lake/<dataset>/gold/graph/, gold/service/",
        "graph-export, graph-index, api-parity, api-bench",
        "graph and service measurements",
    ),
    ("Docker volumes aml_kafka-data, aml_neo4j-data", "kafka, neo4j", "topics and graph databases"),
    (
        "data/baseline/",
        "kept by hand before the fixes",
        "the validation as first run, for the register",
    ),
    (
        "app/bundle/",
        "desk-bundle",
        "pseudonymised example cases (CDLA-Sharing-1.0, in the repository)",
    ),
    ("docs/", "the report commands", "the write-ups, figures, register and model cards"),
)


def _code(items: str) -> str:
    """Each comma-separated item in backticks (paths and commands)."""
    return ", ".join(f"`{x.strip()}`" for x in items.split(","))


def _artefact_rows() -> list[list[str]]:
    rows = []
    for where, by, what in ARTEFACTS:
        path = _code(where) if "/" in where else where
        command = by if " " in by.replace(", ", ",") else _code(by)
        rows.append([path, command, what])
    return rows


def _compose_rows(compose_file: Path) -> list[list[str]]:
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    rows = []
    for name, service in compose.get("services", {}).items():
        profiles = ", ".join(service.get("profiles") or []) or "(none: `run` it)"
        image = service.get("image") or "-"
        ports = []
        for port in service.get("ports") or []:
            text = str(port)
            host = re.sub(
                r"\$\{[A-Z0-9_]+:-(\d+)\}", r"\1", text.split(":", 1)[-1].rsplit(":", 1)[0]
            )
            ports.append(("localhost:" if text.startswith("127.0.0.1") else "all:") + host)
        rows.append(
            [
                f"`{name}`",
                profiles,
                f"`{image}`",
                ", ".join(ports) or "-",
                SERVICE_ROLES.get(name, "-"),
            ]
        )
    return rows


def _command_rows() -> list[list[str]]:
    import argparse

    from fincrime.cli import build_parser

    parser = build_parser()
    rows = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {a.dest: a.help for a in action._choices_actions}
            for name in action.choices:
                rows.append([f"`{name}`", helps.get(name) or "-"])
    return rows


def write_architecture(compose_file: Path, path: Path) -> Path:
    text = "\n\n".join(
        [
            "# Architecture",
            "Generated by `fincrime reference-docs`: the services are read from"
            " `docker-compose.yml` and the commands from the command-line parser, so this page"
            " follows the code.",
            "## What it does",
            "A bank's transaction monitoring, end to end, on IBM's AMLworld synthetic transfers:"
            " the files are ingested into a Parquet lake with Spark; rules by typology and a"
            " supervised model (LightGBM on leakage-free features, with a graph neural network as"
            " challenger) flag transfers; sanctions screening checks the account holders; flags"
            " become cases ranked for a team of limited capacity; the same features and"
            " champion score a replay of the transfers through Kafka; an investigation graph in"
            " Neo4j, a FastAPI service and a Streamlit desk serve the cases to an analyst; and an"
            " independent validation challenges every step.",
            "## Data flow",
            DIAGRAM,
            "Solid arrows carry data; dotted ones are the validation reading the artefacts of"
            " the detectors without changing them.",
            "## Components",
            table(
                ["component", "modules (`src/fincrime/`)", "runs in", "writes"],
                [list(c) for c in COMPONENTS],
                "llll",
            ),
            "Batch jobs and LightGBM run in the `spark` image; the GNN needs the `gnn` image and an"
            " NVIDIA GPU; the producer, the scorer, the service and the desk run in the `stream`"
            " image (Python without Spark). The tests build their own made-up rows and run in"
            " the `spark` image, or natively with Java 21 (CI).",
            "## Compose services and profiles",
            "`docker compose -p aml ...` (or any project name). Services without a profile are"
            " meant for `docker compose run`. Ports are published on localhost only where the"
            " table says so.",
            table(
                ["service", "profiles", "image", "host ports", "role"],
                _compose_rows(compose_file),
                "lllll",
            ),
            "Profiles: `streaming` (the broker and the stream image), `graph` (Neo4j and its"
            " import), `service` (the graph, the service and the live desk), `desk` (the bundle"
            " desk), `demo` (everything for the live demo: replay, scorer, graph sync, service,"
            " desk), `test` (the throwaway Neo4j), `screenshots` (Playwright).",
            "## Where each artefact lives",
            "Everything under `data/` is ignored by git; `FINCRIME_DATA_DIR` (or `--data-dir`)"
            " moves it, and `FINCRIME_HOST_DATA_DIR` mounts another folder into the containers.",
            table(["path", "written by", "what"], _artefact_rows(), "lll"),
            "## Commands",
            "Every step is a subcommand of `fincrime` (`fincrime <command> --help`):",
            table(["command", "what it does"], _command_rows(), "ll"),
        ]
    )
    return _write(path, text)


# Methodology ----------------------------------------------------------------------------------


def _splits_rows(data_dir: Path, datasets: Sequence[str]) -> tuple[list[list[str]], list[str]]:
    rows, reasons = [], []
    for d in datasets:
        doc = _read(DatasetPaths(data_dir, d).splits_file)
        if not doc:
            continue
        for s in doc.get("splits", []):
            rows.append(
                [
                    d,
                    s["split"],
                    s["from"].replace("T", " ")[:16],
                    s["to_exclusive"].replace("T", " ")[:16],
                    n(s["transactions"]),
                    n(s["laundering"]),
                    pct(s["prevalence"], 3),
                    n(s.get("attempts")),
                ]
            )
        if doc.get("tail_policy_reason"):
            reasons.append(doc["tail_policy_reason"])
    return rows, reasons[:1]


def _points_rows(data_dir: Path, datasets: Sequence[str]) -> list[list[str]]:
    rows = []
    for d in datasets:
        paths = DatasetPaths(data_dir, d)
        if not paths.latest_model_file.exists():
            continue
        run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
        doc = _read(paths.model_run_dir(run) / "metrics.json") or {}
        val = (doc.get("results") or {}).get("main", {}).get("validation", {}).get("points", {})
        for p in doc.get("operating_points", {}).get("main", []):
            v = val.get(p["name"], {})
            rows.append(
                [
                    d,
                    f"`{p['name']}`",
                    p.get("rule") or "-",
                    f"{p['threshold']:.4f}",
                    f"{v.get('flagged_per_10k', 0):.1f}" if v else "-",
                ]
            )
    return rows


def _queue_rows(data_dir: Path, datasets: Sequence[str]) -> list[list[str]]:
    rows = []
    for d in datasets:
        paths = DatasetPaths(data_dir, d)
        latest = _read(paths.latest_prioritisation_file)
        if not latest:
            continue
        doc = _read(paths.prioritisation_run_dir(latest["run"]) / "metrics.json") or {}
        for name, combiner in (doc.get("combiners") or {}).items():
            if combiner.get("l2") is not None:
                rows.append([d, f"`{name}`", f"{combiner['l2']:g}"])
    return rows


DECISIONS = (
    (
        "Split cut-offs (60/20/20 by transaction count) and the separate tail",
        "before any model",
        "no",
    ),
    (
        "Rule thresholds: every scenario's value within one shared budget of alerts",
        "validation",
        "no",
    ),
    (
        "LightGBM hyperparameters (HI-Small: a 20-trial search; HI-Medium and the LI-Small"
        " retrain: HI-Small's), early stopping, operating points",
        "validation",
        "no",
    ),
    (
        "GNN: epochs by early stopping; a second run with a two-day window",
        "validation; the second run was started after the first run's test was read",
        "yes: declared in docs/gnn.md",
    ),
    (
        "Champion against challenger (LightGBM stays; the stack is not promoted)",
        "validation and the seed spread",
        "no",
    ),
    (
        "Screening threshold",
        "one half of the bench; the other half scored once",
        "no",
    ),
    (
        "Queue: combiner penalty by leave-one-review-day-out",
        "validation; two grids were widened after a first run whose test had been read",
        "yes: declared in docs/prioritisation.md (VAL-10: at most 0.3 points)",
    ),
    (
        "Capacity of 100 cases a day and minutes per case",
        "assumptions, not fitted",
        "no",
    ),
    (
        "Exact dollar sums (VAL-19), then rescore instead of retrain",
        "the fix is a correction, chosen after the validation (which read test); rescoring"
        " was chosen by a rule fixed beforehand, on validation only",
        "the fix: yes; the choice of rescoring: no",
    ),
    (
        "Hyperparameter probe keeps at least 200 trees (VAL-11)",
        "validation only (the probe never reads test)",
        "no",
    ),
    (
        "Detectors aimed at untyped laundering (VAL-01)",
        "validation; test read once after the choice",
        "no",
    ),
    (
        "Not acted on: weekday baseline of activity_spike (VAL-09), value-weighted ranking"
        " (VAL-14), per-typology capacity (VAL-15), dropping calendar features (VAL-05)",
        "each could only be chosen with test already read",
        "left as findings; nothing chosen",
    ),
)


def _rescore_lines(data_dir: Path, datasets: Sequence[str]) -> list[str]:
    from fincrime.rescoring import rescore_effect
    from fincrime.validation_report import first_run_dir

    lines = []
    for d in datasets:
        effect = rescore_effect(first_run_dir(data_dir), data_dir, d)
        if not effect:
            continue
        val, rule = effect["validation"], effect["rule"]
        worst = max((p["share"] for p in val["at_original_thresholds"].values()), default=0.0)
        line = (
            f"- **{d}**: validation PR-AUC {val['pr_auc_before']:.4f} before,"
            f" {val['pr_auc_after']:.4f} rescored (seed standard deviation"
            f" {rule['seed_sd']:.4f})"
            if rule.get("seed_sd") is not None
            else f"- **{d}**: validation PR-AUC {val['pr_auc_before']:.4f} before,"
            f" {val['pr_auc_after']:.4f} rescored"
        )
        line += (
            f"; at the original thresholds at most {pct(worst, 2)} of the flagged validation"
            f" transactions change side; verdict: **{effect['verdict']}**."
        )
        test = effect.get("test")
        if test:
            flips = sum(c["changed_side"] for c in test["decisions"].values())
            line += (
                f" Test, read after: PR-AUC {test['pr_auc_before']:.4f} before,"
                f" {test['pr_auc_after']:.4f} after; {n(test['scores_changed'])} of"
                f" {n(test['rows'])} scores change; {n(flips)} decisions change side over"
                f" {len(test['decisions'])} operating points."
            )
        lines.append(line)
    return lines


def write_methodology(data_dir: Path, datasets: Sequence[str], path: Path) -> Path:
    from fincrime.rescoring import MAX_CHANGED_SHARE

    split_rows, reasons = _splits_rows(data_dir, datasets)
    rescore = _rescore_lines(data_dir, datasets)
    prefix_lines = []
    for d in datasets:
        leak = _read(DatasetPaths(data_dir, d).gold_dir / "validation" / "leakage.json") or {}
        for p in leak.get("prefix", []):
            prefix_lines.append(
                f"- {d}, cut {p['cut']}, {p['rates']} rates: {n(p['values_different'])} of"
                f" {n(p['values_compared'])} feature values differ."
            )
    text = "\n\n".join(
        [
            "# Methodology",
            "Generated by `fincrime reference-docs` from the splits, the rules' evaluation, the"
            " champion's operating points, the queue's run and the validation. " + CDLA,
            "## Data and labels",
            "AMLworld (Altman et al., NeurIPS 2023) is a multi-agent simulation of a financial"
            " system whose laundering is labelled transfer by transfer, and listed by attempt"
            " (eight typologies) in a patterns file. Main datasets: HI-Small for development,"
            " HI-Medium for the main runs, LI-Small (lower prevalence) as a robustness check."
            " About a third of the laundering is in no listed attempt: it is called *untyped*"
            " and reported apart everywhere.",
            "## Evaluation units",
            "- **Transaction**: one transfer. Precision, recall, F1, PR-AUC; the operating"
            " volume is in alerts per 10,000 transactions of the split.\n"
            "- **Account**: an account is laundering in a split if it sends or receives a"
            " laundering transfer there; it is detected when one of its transfers is flagged.\n"
            "- **Attempt**: an attempt of the patterns file is detected when at least one of its"
            " transfers in the split is flagged (or, for the queue, lies in a reviewed case).\n"
            "- **Case** (queue only): an account on a review day; reviewing it reaches the"
            " laundering it holds. Recall always divides by everything in the split, so what no"
            " case holds counts as missed.\n"
            "- **Dollars**: the share of the laundered US-dollar value reached, next to counts.",
            "## Splits",
            "Temporal, 60/20/20 by number of transactions over the documented period; every model"
            " trains on train, chooses on validation and is read once on test.",
            table(
                [
                    "dataset",
                    "split",
                    "from",
                    "to (excluded)",
                    "transactions",
                    "laundering",
                    "prevalence",
                    "attempts",
                ],
                split_rows,
                "llllrrrr",
            )
            if split_rows
            else "",
            ("**The tail.** " + reasons[0]) if reasons else "",
            "## Leakage controls",
            "- **Labels are not read** by the rules engine, the features or the producer: they"
            " read the transactions through column lists without the label, and tests check"
            " it.\n"
            "- **Time.** Every feature of a transfer at minute *t* uses rows strictly before"
            " *t*; transfers of the same minute do not see each other (the clock has minute"
            " resolution). Graph snapshots use the days before the transaction's day; a rule"
            " candidate counts from the end of the evaluation point that computes it.\n"
            "- **Exact sums.** Dollar sums are exact integers in fixed point, so no later row"
            " can move an earlier value through rounding (VAL-19).\n"
            "- **Prefix check.** The features are rebuilt on the data cut at a minute and"
            " compared value by value with the full table; with the full data's dollar rates"
            " nothing may differ.\n"
            "- **Two inputs are not strictly causal** and are quantified: a currency's dollar"
            " rate of a day uses that day's transfers, and the high-degree segment uses the"
            " whole train split (VAL-18).\n"
            "- **Controls**: a shuffled-label model, a random split, split classifiers and"
            " permutation of the most drifted features (`docs/validation.md`).",
            ("Latest prefix checks:\n\n" + "\n".join(prefix_lines)) if prefix_lines else "",
            "## Thresholds and capacities",
            "- **Rules**: each scenario's tuned parameter is swept on validation; the scenarios"
            " share a budget of alerts per 10,000 validation transactions and are chosen"
            " together, greedily, for the most attempts detected (`docs/rules.md`). The"
            " scenarios file's own thresholds generate the queue's candidates; the queue's"
            " capacity, not the rule thresholds, enforces the workload (VAL-13).\n"
            "- **Champion**: operating points fixed on validation scores: the best-F1 threshold,"
            " the scores that flag from 1 to 100 validation transactions per 10,000, and the rules'"
            " volume.",
            table(
                ["dataset", "operating point", "rule", "threshold", "validation flagged per 10k"],
                _points_rows(data_dir, datasets),
                "lllrr",
            ),
            "- **Queue**: a case opens on a rule alert, a transfer at the champion's `budget_100`"
            " score or a screening hit; cases are ranked by a logistic combiner fitted on"
            " validation, its penalty chosen by leave-one-review-day-out; the team reviews 100"
            " cases a day (15 minutes plus 1.5 per transfer, at most 90): **assumptions**, not"
            " data. Penalties chosen:",
            table(["dataset", "strategy", "L2 penalty"], _queue_rows(data_dir, datasets), "llr"),
            "- **Screening**: the name-similarity threshold is chosen on one half of the"
            " constructed bench and read once on the other (`docs/screening.md`).\n"
            "- **Streaming**: alerts at the champion's `budget_100` point and the transaction"
            " scenarios' configured thresholds, as in batch.",
            "## Rescore or retrain",
            "When the exact dollar sums replaced the floating-point ones, the fitted champion was"
            " either kept and rescored on the new feature table or fitted again. The rule was"
            " fixed before either was looked at, and reads validation only: retrain if the"
            " rescored champion's validation PR-AUC moves by more than one standard deviation of"
            " its seed runs, or if more than"
            f" {pct(MAX_CHANGED_SHARE, 0)} of the validation transactions flagged at any"
            " operating point change side at the original thresholds (compared in single"
            " precision, the precision the first run stored its scores in); otherwise rescore"
            " (`fincrime train --rescore`, `fincrime.rescoring`). Test was read after the"
            " choice:",
            "\n".join(rescore) if rescore else "- Not run.",
            "## What was decided before and after test was read",
            "Test is read once per model, after every choice that model depends on. Where a"
            " choice came after test had been read, it is declared here and in the write-up"
            " concerned.",
            table(
                ["decision", "chosen on", "after test was read?"],
                [list(r) for r in DECISIONS],
                "lll",
            ),
        ]
    )
    return _write(path, text)


# Data dictionary ------------------------------------------------------------------------------

COMMON_COLUMNS = {
    "transaction_id": "SHA-256 digest of the transfer's fields (stable id)",
    "split": "train, validation, test or tail",
    "timestamp": "minute of the transfer (UTC, minute resolution)",
    "transaction_date": "day of the transfer (partition column)",
    "sender_bank_id": "sender's bank",
    "sender_account": "sender's account number at its bank",
    "receiver_bank_id": "receiver's bank",
    "receiver_account": "receiver's account number at its bank",
    "amount_paid": "amount sent, in the payment currency",
    "payment_currency": "currency the sender paid in",
    "amount_received": "amount received, in the receiving currency",
    "receiving_currency": "currency the receiver got",
    "payment_format": "ACH, Bitcoin, Cash, Cheque, Credit Card, Reinvestment or Wire",
    "is_laundering": "the simulator's label",
    "attempt_id": "laundering attempt of the patterns file",
    "typology": "the attempt's typology (eight kinds)",
    "account_key": "`<bank id>:<account>`, the account's key",
    "transactions": "number of transfers",
    "laundering": "number of laundering transfers",
    "typed": "laundering transfers listed in an attempt",
    "untyped": "laundering transfers in no attempt",
    "amount_usd": "value in US dollars at the day's rate",
    "score": "detector score (higher is more suspicious)",
    "alert_id": "id of the alert",
    "scenario_id": "rule scenario of `config/scenarios.yaml`",
    "unit": "account or transaction scenario",
    "severity": "scenario's severity",
    "window_start": "start of the scenario's window",
    "window_end": "end of the evaluation point (when the batch computes it)",
    "alert_time": "last transfer behind the alert",
    "score_parameter": "the tuned parameter the score is compared with",
    "metrics": "the scenario's measurements (name to value)",
    "transaction_ids": "transfers behind the alert, sorted",
    "case_id": "id of the case (account and review day)",
    "review_day": "day whose batch reviews the case",
    "review_time": "time of that review batch",
    "from_bank": "sender's bank id (text)",
    "from_account": "sender's account (text)",
    "to_bank": "receiver's bank id (text)",
    "to_account": "receiver's account (text)",
    "bank_id": "bank id",
    "account": "account number",
    "entity_id": "holder's entity id",
    "name": "a name (placeholder, listed or invented; see the table)",
    "country": "country",
    "country_code": "ISO country code",
    "entity_type": "kind of party",
    "birth_year": "year of birth, when known",
    "kind": "person or organisation",
    "category": "category of the name",
    "source": "where the name comes from",
    "language": "language of the name",
    "first_name": "given name",
    "last_name": "family name",
    "legal_name": "registered legal name",
    "list": "OFAC list",
    "uid": "OFAC's id of the entry",
    "name_id": "id of the name",
    "title": "title of the listed person",
    "vessel_flag": "flag of a listed vessel",
    "nationalities": "nationalities",
    "citizenships": "citizenships",
    "birth_years": "years of birth",
    "birth_places": "places of birth",
    "address_countries": "countries of the addresses",
    "countries": "every country of the entry",
    "legal_entity_numbers": "legal entity identifiers",
    "query": "the bench query",
    "query_id": "the bench query",
    "name_index": "candidate name",
    "entry_index": "candidate entry",
    "soft_tokens": "share of tokens matched approximately",
    "exact": "normalised names equal",
    "type_mismatch": "person against organisation",
    "year_match": "years of birth agree",
    "year_mismatch": "years of birth disagree",
    "country_match": "countries agree",
    "source_list": "list of the source entry",
    "source_name_type": "primary name or alias",
    "hit_entity_type": "type of the best match",
    "hit_matched_name": "matched name of the best match",
    "hit_matched_name_type": "primary name or alias",
    "usd_sent": "dollars sent that day",
    "usd_received": "dollars received that day",
    "counterparties": "distinct counterparties that day",
    "first_transaction": "first transfer of the day",
    "last_transaction": "last transfer of the day",
    "trigger_rules": "a rule alert at the configured thresholds",
    "trigger_model": "a transfer at the champion's queue operating point",
    "trigger_screening": "a sanctions screening hit on the holder",
    "model_max": "highest champion score of the day's transfers",
    "model_top3_mean": "mean of its three highest scores",
    "model_flagged": "transfers at the queue's operating point",
    "model_top_transactions": "its highest-scored transfers",
    "gnn_max": "highest GNN score",
    "stack_max": "highest stacked score",
    "screening_screened": "the holder's name was screened",
    "screening_score": "best similarity to a listed name",
    "screening_alert": "above the screening threshold",
    "screening_list": "list of the best match",
    "screening_uid": "entry of the best match",
    "screening_matched_name": "matched listed name",
    "reason_summary": "reason codes in one line",
    "laundering_transactions": "laundering transfers the case holds",
    "laundering_usd": "their dollars",
    "sender": "sender key",
    "receiver": "receiver key",
    "sender_key": "sender key",
    "receiver_key": "receiver key",
    "produced_ns": "producer send time (ns)",
    "decided_ns": "scoring decision time (ns)",
    "sender_bad": "the sender laundered in train",
    "receiver_bad": "the receiver laundered in train",
    "pair_bad": "the pair laundered in train",
    "sender_seen": "the sender transacted in train",
    "receiver_seen": "the receiver transacted in train",
}

TABLES: dict[str, tuple[str, dict[str, str]]] = {
    "bronze/transactions": (
        "The transactions file as published: every field as text, the two `Account` columns"
        " named by position.",
        {
            "from_bank": "sender's bank id (text)",
            "from_account": "sender's account (text)",
            "to_bank": "receiver's bank id (text)",
            "to_account": "receiver's account (text)",
        },
    ),
    "bronze/accounts": (
        "The accounts file as published.",
        {
            "bank_name": "bank name (a placeholder such as `<country> Bank #<n>`)",
            "bank_id": "bank id",
            "account": "account number",
            "entity_id": "holder's entity id",
            "entity_name": "holder's name (a placeholder such as `Corporation #<n>`)",
        },
    ),
    "bronze/laundering_patterns": (
        "The patterns file parsed into rows: one per transfer of each attempt, fields as text.",
        {"detail": "the attempt's header detail", "position": "order of the transfer in it"},
    ),
    "silver/transactions": (
        "Typed transactions, partitioned by day; the label is a column apart that the rules"
        " and the features never read.",
        {},
    ),
    "silver/accounts": (
        "Accounts and their holder.",
        {"account": "account number", "entity_id": "holder"},
    ),
    "silver/banks": (
        "Banks, from the accounts file.",
        {
            "bank_name": "placeholder name",
            "bank_country": "country in the placeholder name, when given",
            "is_crypto_bank": "a crypto-asset bank of the simulation",
        },
    ),
    "silver/entities": (
        "Account holders.",
        {
            "entity_name": "placeholder name",
            "entity_type": "individual, corporation, partnership, ...",
        },
    ),
    "silver/laundering_patterns": (
        "The attempts' transfers, typed and matched to `silver/transactions`.",
        {"detail": "the attempt's header detail", "position": "order in the attempt"},
    ),
    "silver/pattern_transactions": ("Each typed laundering transfer and its attempt.", {}),
    "gold/features/transactions": (
        "One row per transaction: its features, each from rows strictly before its minute"
        " (partitioned by split). The columns are listed by group below.",
        {},
    ),
    "gold/features/graph_snapshots": (
        "Graph metrics of each account in the snapshot of the days before each day (igraph).",
        {
            "account": "64-bit hash of the account key",
            "snapshot_date": "the day the snapshot serves (built from earlier days)",
            "g_out_deg": "distinct receivers paid",
            "g_in_deg": "distinct senders paid by",
            "g_pagerank": "PageRank, scaled to the number of nodes",
            "g_core": "k-core number",
            "g_wcc_size": "size of the weakly connected component",
            "g_nbr_in_deg": "mean in-degree of the accounts it pays",
            "g_nbr_out_deg": "mean out-degree of the accounts that pay it",
            "g_mutual": "counterparties paid both ways",
        },
    ),
    "gold/features/rule_candidates": (
        "The rules engine's candidates on every split (train included), read by the rule features.",
        {},
    ),
    "gold/rules/candidates": (
        "Candidates down to the most permissive value of each scenario's grid (validation,"
        " test, tail): the below-the-line population.",
        {},
    ),
    "gold/alerts": ("Candidates that pass the operating thresholds.", {}),
    "gold/cases/cases": (
        "Cases: an account on a review day, with what triggered it and its activity.",
        {
            "trigger_rules": "a rule alert at the configured thresholds",
            "trigger_model": "a transfer at the champion's queue operating point",
            "trigger_screening": "a sanctions screening hit on the holder",
            "sent": "transfers sent that day",
            "received": "transfers received that day",
            "usd_sent": "dollars sent",
            "usd_received": "dollars received",
            "counterparties": "distinct counterparties",
            "rule_alerts": "rule alerts on the account that day",
            "rule_scenarios": "distinct scenarios among them",
            "rule_severity": "highest severity among them",
            "model_max": "highest champion score of its transfers",
        },
    ),
    "gold/cases/labels/cases": ("Label of each case (for evaluation only).", {}),
    "gold/cases/labels/laundering": (
        "Each laundering transfer, its review day and whether a case can reach it.",
        {"reachable": "an account of the transfer has a case that day"},
    ),
    "gold/cases/labels/links": ("Which transfers each case holds.", {}),
    "gold/cases/labels/attempts": ("Transfers of each attempt, by split.", {}),
    "gold/prioritisation/<run>/queue": (
        "The ranked queue: every case, its rank and priority per review day, whether it is"
        " within capacity, its reason codes.",
        {
            "rank": "position in the day's queue",
            "priority": "the combiner's probability",
            "within_capacity": "reviewed at the configured capacity",
            "minutes": "estimated review minutes",
            "score_rules": "combiner score on rule signals only",
            "score_model": "the champion's highest score",
            "score_combined": "combiner score on rule, model and activity signals",
            "score_combined_gnn": "the same plus the GNN and stacked scores (ablation)",
            "explained": "reason codes written for it",
            "reasons": "reason codes: kind, code, text, value, contribution",
        },
    ),
    "gold/model/<run>/scores": (
        "The champion's scores (doubles) of validation, test and the tail, and the ablations'.",
        {
            "score_main": "the champion",
            "score_no_graph": "the ablation without graph features",
            "score_no_rules": "the ablation without rule features",
        },
    ),
    "gold/model/<run>/shap_test": (
        "SHAP contributions (raw-score units) of the test transactions flagged up to 100 per"
        " 10,000: `shap_<feature>` and `shap_bias`.",
        {},
    ),
    "gold/gnn/<run>/scores": ("The GNN challenger's edge scores.", {"score_gnn": "GNN score"}),
    "gold/gnn/<run>/stack/scores": (
        "The stacked model's scores.",
        {"score_stack": "stacked score"},
    ),
    "gold/stream/side/rates.parquet": (
        "Side table of the online scorer: the dollar rate of each currency and day.",
        {"currency": "currency", "usd_per_unit": "dollars per unit that day"},
    ),
    "gold/stream/side/hubs.parquet": (
        "Side table of the online scorer: the high-degree accounts (from train).",
        {},
    ),
    "gold/stream/side/candidates.parquet": (
        "Side table of the online scorer: the account scenarios' candidates.",
        {"minute": "minute from which the candidate is usable"},
    ),
    "gold/stream/side/accounts.parquet": (
        "Side table of the online scorer: account keys and their 64-bit ids.",
        {"account_id": "64-bit hash of the key, as in the features"},
    ),
    "gold/stream/runs/<run>/scores": (
        "Every transfer scored online: offset, score (double), timings and, with features,"
        " every feature value.",
        {
            "offset": "offset in the transactions topic",
            "minute": "event minute",
            "sender": "sender key",
            "receiver": "receiver key",
            "produced_ns": "producer send time",
            "consumed_ns": "scorer poll time",
            "decided_ns": "scoring decision time",
        },
    ),
    "gold/stream/runs/<run>/alerts": (
        "Alerts published by the online scorer.",
        {
            "event_minute": "the transfer's minute",
            "model": "raised by the champion",
            "rules": "transaction scenarios raised",
            "reasons": "reason text",
            "acked_ns": "broker acknowledgement time",
        },
    ),
    "gold/validation/facts/identity": (
        "Per scored transaction: whether its sender, receiver or pair laundered in train.",
        {},
    ),
    "gold/screening/accounts.parquet": (
        "Screening of the dataset's accounts, through their holder (names assigned synthetically).",
        {
            "screening_score": "best similarity to a listed name",
            "screening_alert": "above the chosen threshold",
            "screening_name_origin": "where the assigned name came from",
        },
    ),
    "gold/screening/entities.parquet": (
        "Screening of the holders: the assigned name, the expected and the found list entry.",
        {
            "ibm_entity_type": "the simulator's holder type",
            "name": "the assigned name (from the bench, not the simulator)",
            "kind": "person or organisation",
            "name_origin": "listed (perturbed) or not listed",
            "bench_category": "the bench's category of the name",
            "perturbation": "how a listed name was altered",
            "expected_list": "the list of the entry the name came from",
            "expected_uid": "that entry",
            "score": "best similarity",
            "alert": "above the threshold",
            "hit_list": "list of the best match",
            "hit_uid": "entry of the best match",
            "threshold": "the threshold chosen on the bench",
            "correct_hit": "the best match is the expected entry",
        },
    ),
}

# Tables shared by every dataset, under <data dir>/lake.
SHARED_TABLES: dict[str, tuple[str, dict[str, str]]] = {
    "ofac/silver/entries.parquet": (
        "OFAC entries (SDN and consolidated lists): one per listed party.",
        {
            "list": "SDN or consolidated",
            "uid": "OFAC's id of the entry",
            "entity_type": "individual, entity, vessel or aircraft",
            "programs": "sanctions programmes",
            "aliases_strong": "strong aliases",
            "aliases_weak": "weak aliases (not screened by default)",
        },
    ),
    "ofac/silver/names.parquet": (
        "Every screenable name of the lists: primary names and aliases.",
        {"name_type": "primary or alias", "quality": "strong or weak (OFAC's own grading)"},
    ),
    "names/silver/companies.parquet": (
        "Company names of the bench's negatives (GLEIF, CC0).",
        {"lei": "legal entity identifier", "category": "GLEIF's category"},
    ),
    "names/silver/person_names.parquet": (
        "Given and family names that compose the bench's invented persons (Wikidata, CC0; US"
        " census 1990, public domain).",
        {"part": "given or family", "weight": "frequency weight"},
    ),
    "screening/bench/queries.parquet": (
        "The screening bench: listed names perturbed on purpose and names of no listed party,"
        " each with its expected answer.",
        {
            "part": "tuning half or held-out half",
            "label": "1 when the query should match a listed entry",
            "perturbation": "how a listed name was altered",
            "source_uid": "the entry it came from",
        },
    ),
    "screening/bench/pairs.parquet": (
        "Candidate pairs of the bench after blocking, with their similarity features.",
        {
            "token_set": "token-set similarity",
            "token_sort": "token-sort similarity",
            "jaro_winkler": "Jaro-Winkler similarity",
            "phonetic": "Double Metaphone keys agree",
        },
    ),
}

PROFILE_NOTE = (
    "Aggregates of the exploratory analysis (`gold/profile/*`, one row per group, counts and"
    " dollar totals): amount bands and histogram, attempts, bank routes and sides, component"
    " sizes, currency pairs, daily counts, degree by label and distribution, entity sizes and"
    " types, dollar rates per currency and day (`fx_rates`), high-degree senders, hub entities"
    " and involvement, label kinds, payment formats and currencies, round amounts, self"
    " transfers, typologies."
)

FEATURE_WORDS = {
    "out_n": "transfers sent",
    "out_usd": "dollars sent",
    "in_n": "transfers received",
    "in_usd": "dollars received",
    "out_cp": "distinct receivers paid",
    "in_cp": "distinct senders paid by",
    "banks": "distinct counterparty banks",
    "ccys": "distinct own-side currencies",
    "ach_share": "share of ACH transfers",
    "pass_ratio": "dollars sent over dollars received",
    "gap_min": "minutes since the previous transfer",
    "age_min": "minutes since the first transfer",
    "prior_n": "transfers so far",
}
WINDOW_WORDS = {"1h": "hour", "6h": "6 hours", "24h": "24 hours", "3d": "3 days", "7d": "7 days"}
OWN_WORDS = {
    "amount_usd": "amount in dollars",
    "log_amount_usd": "log10 of it",
    "payment_format": "payment format code",
    "payment_currency": "paid currency code",
    "receiving_currency": "received currency code",
    "cross_bank": "sender and receiver at different banks",
    "cross_currency": "currencies differ",
    "self_transfer": "sender is the receiver",
    "hour": "hour of day",
    "weekday": "day of week",
    "round_100": "amount a multiple of 100",
    "round_1000": "amount a multiple of 1,000",
    "whole_amount": "amount a whole number",
    "pair_prior_n": "earlier transfers of the pair in this direction",
    "pair_prior_usd": "their dollars (exact sum)",
    "pair_gap_min": "minutes since the last one",
    "pair_reverse_n": "earlier transfers of the pair the other way",
    "pair_reverse_gap_min": "minutes since the last of those",
    "cycle2_n": "transfers back from the receiver to the sender (3 days)",
    "cycle3_n": "accounts closing a 3-step cycle through the transfer",
    "sg_paths_n": "accounts the sender already reached the receiver through",
    "sg_gather_n": "accounts that paid the sender and reached the receiver another way",
}


def describe_feature(name: str) -> str:
    """What a feature of the table is, from its name."""
    if name in OWN_WORDS:
        return OWN_WORDS[name]
    end = {"s": "sender", "r": "receiver"}.get(name[:1])
    rest = name[2:] if end else name
    if end and rest == "high_degree":
        return f"{end} is a high-degree account (train)"
    if end and rest.startswith("g_"):
        return f"{end}'s graph metric `{rest}` in the snapshot of earlier days"
    if end and rest.startswith("rule_"):
        body = rest[5:]
        if body.endswith("_score"):
            return f"score of the {end}'s latest `{body[:-6]}` candidate available"
        if body.endswith("_age_min"):
            return f"minutes since the {end}'s latest `{body[:-8]}` candidate became available"
    if name.startswith("rule_"):
        return f"the transfer is a `{name[5:]}` candidate"
    if end:
        for window, words in WINDOW_WORDS.items():
            if rest.endswith(f"_{window}"):
                base = rest[: -len(window) - 1]
                return f"{end}'s {FEATURE_WORDS.get(base, base)} in the previous {words}"
        if rest in FEATURE_WORDS:
            return f"{end}'s {FEATURE_WORDS[rest]}"
    return "-"


def _schema(path: Path) -> list[tuple[str, str]] | None:
    """Column names and types from the Parquet metadata only (no row is read)."""
    if not path.exists():
        return None
    try:
        dataset = pds.dataset(path, format="parquet", partitioning="hive")
    except (OSError, ValueError):
        return None
    return [(f.name, str(f.type)) for f in dataset.schema]


def _resolve(paths: DatasetPaths, pattern: str) -> Path | None:
    """A table's directory, with ``<run>`` replaced by the latest run of its kind."""
    if "<run>" not in pattern:
        return paths.lake_dir / pattern
    head = pattern.split("<run>")[0].rstrip("/")
    latest = _read(paths.lake_dir / head / "latest.json")
    if not latest:
        return None
    return paths.lake_dir / pattern.replace("<run>", latest["run"])


def _stream_run(paths: DatasetPaths) -> str | None:
    roles = _read(paths.stream_dir / "report.json") or {}
    return roles.get("throughput")


def write_data_dictionary(data_dir: Path, dataset: str, path: Path) -> Path:
    paths = DatasetPaths(data_dir, dataset)
    spec = _read(paths.features_file) or {}
    parts = [
        "# Data dictionary",
        "Generated by `fincrime reference-docs` from the Parquet schemas of the lake (the"
        " files' metadata only: no row is read) and from `features.json`. The layout is that of"
        f" {dataset}; every AMLworld dataset has the same tables and columns. Identifiers in"
        " the lake are the simulator's account numbers and placeholder names, never shown in"
        " the repository except as pseudonyms in `app/bundle/`. " + CDLA,
        "Layers: **bronze** keeps every field as published (text); **silver** is typed and"
        " cleaned; **gold** holds what the jobs derive (aggregates, features, candidates,"
        " cases, scores, runs). JSON documents next to the tables (`*.json`) hold run settings"
        " and aggregates.",
    ]
    for layer in ("bronze", "silver", "gold"):
        parts.append(f"## {layer.capitalize()}")
        for name, (description, columns) in TABLES.items():
            if not name.startswith(layer):
                continue
            location = name
            if name == "gold/stream/runs/<run>/scores" or name == "gold/stream/runs/<run>/alerts":
                run = _stream_run(paths)
                directory = paths.stream_run_dir(run) / name.rsplit("/", 1)[1] if run else None
            else:
                directory = _resolve(paths, name)
            schema = _schema(directory) if directory else None
            if schema is None:
                continue
            if name == "gold/features/transactions" or (
                name == "gold/stream/runs/<run>/scores" and len(schema) > 20
            ):
                features = set(spec.get("features", []))
                kept = [(c, t) for c, t in schema if c not in features]
                schema = [*kept, ("<every feature>", "float")]
            if name.endswith("shap_test"):
                schema = [(c, t) for c, t in schema if not c.startswith("shap_")] + [
                    ("shap_<feature>, shap_bias", "float")
                ]
            if name.endswith("/queue") or name == "gold/cases/cases":
                schema = [
                    (c, t) for c, t in schema if not (c.startswith("rule_") and c not in columns)
                ] + ([("rule_<scenario>", "double")] if name == "gold/cases/cases" else [])
            rows = [
                [
                    f"`{c}`",
                    f"`{t}`",
                    columns.get(c)
                    or COMMON_COLUMNS.get(c)
                    or (
                        "every feature of the feature table, as computed online"
                        if c == "<every feature>" and "stream" in name
                        else "the features below"
                        if c == "<every feature>"
                        else "the case's score from each rule scenario"
                        if c == "rule_<scenario>"
                        else "SHAP contribution of each feature, and the bias"
                        if c.startswith("shap_<")
                        else "-"
                    ),
                ]
                for c, t in schema
            ]
            parts.append(
                f"### `{location}`\n\n{description}\n\n"
                + table(["column", "type", "meaning"], rows, "lll")
            )
        if layer == "gold":
            parts.append("### `gold/profile/*`\n\n" + PROFILE_NOTE)
    shared = []
    for name, (description, columns) in SHARED_TABLES.items():
        schema = _schema(data_dir / "lake" / name)
        if schema is None:
            continue
        rows = [
            [f"`{c}`", f"`{t}`", columns.get(c) or COMMON_COLUMNS.get(c) or "-"] for c, t in schema
        ]
        shared.append(
            f"### `{name}`\n\n{description}\n\n" + table(["column", "type", "meaning"], rows, "lll")
        )
    if shared:
        parts.append(
            "## Screening tables\n\nUnder `data/lake/`, shared by every dataset. The lists are"
            " public data of the US government; the bench's names are perturbed list names and"
            " open-data names, assigned to the simulator's entities synthetically."
        )
        parts += shared
    groups = spec.get("groups") or {}
    if groups:
        parts.append(
            "## Feature groups\n\nEvery feature is a float (NaN when undefined) computed from the"
            " transaction's own fields and from rows strictly before its minute. `s_` is the"
            " sender, `r_` the receiver. Windows: "
            + ", ".join(f"{k} ({v} minutes)" for k, v in (spec.get("windows_min") or {}).items())
            + ". The model leaves out "
            + ", ".join(f"`{x}`" for x in _excluded())
            + " (they act as a clock)."
        )
        for group, names in groups.items():
            parts.append(
                f"### {group} ({len(names)})\n\n"
                + table(
                    ["feature", "meaning"],
                    [[f"`{f}`", describe_feature(f)] for f in names],
                    "ll",
                )
            )
    return _write(path, "\n\n".join(parts))


def _excluded() -> list[str]:
    from fincrime.model import NONSTATIONARY

    return sorted(NONSTATIONARY)


# README results --------------------------------------------------------------------------

README_START = "<!-- results: generated by `fincrime reference-docs` from the artefacts -->"
README_END = "<!-- /results -->"


def _f3(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _dataset_results(data_dir: Path, dataset: str, docs_dir: Path) -> dict[str, str]:
    from fincrime.investigation import model_summary, queue_summary, stream_summary

    paths = DatasetPaths(data_dir, dataset)
    validation = paths.gold_dir / "validation"
    perf = _read(validation / "performance.json") or {}
    items = _read(validation / "open_items.json") or {}
    coverage = _read(validation / "coverage.json") or {}
    model = model_summary(paths) or {}
    queue = queue_summary(paths) or {}
    stream = stream_summary(paths) or {}
    service = _read(paths.service_dir / "parity.json") or {}
    run = (model or {}).get("run")
    metrics = _read(paths.model_run_dir(run) / "metrics.json") if run else None
    out: dict[str, str] = {}
    test = model.get("test") or {}
    if test:
        out["Test split: transactions (laundering)"] = (
            f"{n(test['transactions'])} ({n(test['laundering'])})"
        )
    champ = (perf.get("detectors") or {}).get("champion", {}).get("splits", {}).get("test", {})
    interval = (champ.get("intervals") or {}).get("pr_auc")
    if champ:
        out["Champion's test PR-AUC [95% interval]"] = (
            f"{_f3(champ['pr_auc'])} [{_f3(interval[0])}, {_f3(interval[1])}]"
            if interval
            else _f3(champ["pr_auc"])
        )
    seeds = ((items.get("seeds") or {}).get("spread") or {}).get("test_pr_auc")
    if seeds:
        out[f"Over {seeds['n']} seeds (mean ± sd)"] = f"{_f3(seeds['mean'])} ± {_f3(seeds['sd'])}"
    points = test.get("points") or {}
    if points:
        best, b10 = points.get("best_f1", {}), points.get("budget_10", {})
        out["F1 at the threshold fixed on validation"] = _f3(best.get("f1"))
        out["At 10 alerts per 10,000: recall, precision"] = (
            f"{pct(b10.get('recall'))}, {pct(b10.get('precision'))}"
        )
        rules = ((metrics or {}).get("rules") or {}).get("points", {}).get("test:chosen", {})
        out["Attempts detected: model at 10 per 10,000; rules at their tuned thresholds"] = (
            f"{pct(b10.get('attempt_recall'))}; {pct(rules.get('attempt_recall'))}"
            + (
                f" (flagging {n(rules['flagged_transactions'])} transactions)"
                if rules.get("flagged_transactions") is not None
                else ""
            )
        )
    untyped = (coverage.get("detectors") or {}).get("champion_best_f1", {}).get("untyped")
    if untyped:
        out["Untyped laundering flagged at the best-F1 threshold"] = (
            f"{n(untyped['k'])} of {n(untyped['n'])}"
        )
    test_queue = (queue.get("splits") or {}).get("test")
    if test_queue:
        out[f"Queue at {queue['cases_per_day']} cases a day: laundering transfers, attempts"] = (
            f"{pct(test_queue['recall_transactions'])}, {pct(test_queue['recall_attempts'])}"
        )
        out["Laundering transfers found per analyst hour"] = (
            f"{test_queue['transactions_per_hour']:.2f}"
        )
    parity = stream.get("parity")
    if parity:
        out["Streaming: feature values equal to batch, bit for bit"] = pct(
            parity["values_exact"] / max(parity["values_compared"], 1), 4
        )
    throughput = stream.get("throughput") or {}
    latency = stream.get("latency_ms") or {}
    if throughput.get("transactions_per_second"):
        text = f"{n(throughput['transactions_per_second'])} transactions a second"
        if latency:
            text += f"; {latency.get('p50')} / {latency.get('p99')} ms at 60x"
        out["Streaming: throughput; latency p50 / p99"] = text
    if service:
        flips = sum((service.get("decision_flips") or {}).values())
        out["Service scoring: decisions that differ from batch"] = f"{flips}"
    return out


def readme_results(data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> str:
    """The README's results table and the register's counts, from the artefacts."""
    columns = {d: _dataset_results(data_dir, d, docs_dir) for d in datasets}
    labels: list[str] = []
    for values in columns.values():
        labels += [k for k in values if k not in labels]
    rows = [[label] + [columns[d].get(label, "-") for d in datasets] for label in labels]
    parts = [table(["", *datasets], rows, "l" + "r" * len(datasets))]
    register = docs_dir / "validation_findings.yaml"
    if register.exists():
        findings = yaml.safe_load(register.read_text(encoding="utf-8")).get("findings", [])
        severity = {s: sum(f["severity"] == s for f in findings) for s in ("high", "medium", "low")}
        status = {}
        for f in findings:
            status[f.get("status", "open")] = status.get(f.get("status", "open"), 0) + 1
        parts.append(
            f"The independent validation raised {len(findings)} findings ({severity['high']}"
            f" high, {severity['medium']} medium, {severity['low']} low): "
            + ", ".join(f"{v} {k}" for k, v in sorted(status.items()))
            + " ([register](docs/validation_findings.yaml))."
        )
    bench = _read(data_dir / "lake" / "screening" / "eval" / "metrics.json")
    if bench:
        point = bench["results"]["with_attributes"]["points"]["target_recall"]["held_out"]
        parts.append(
            "Sanctions screening on the held-out half of the constructed bench: recall"
            f" {pct(point['recall'])} at {point['population_alerts_per_10k']:.0f} false alerts"
            " per 10,000 screened names."
        )
    return "\n\n".join(parts)


def update_readme(readme: Path, data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> Path:
    """Replace the README's results block (between its markers) with fresh numbers."""
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        raise ValueError(f"{readme} has no results block")
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    body = readme_results(data_dir, datasets, docs_dir)
    readme.write_text(f"{head}{README_START}\n\n{body}\n\n{README_END}{tail}", encoding="utf-8")
    return readme


def write_reference_docs(
    data_dir: Path,
    datasets: Sequence[str],
    docs_dir: Path,
    compose_file: Path,
    readme: Path | None = None,
) -> list[Path]:
    written = [
        write_architecture(compose_file, docs_dir / "architecture.md"),
        write_methodology(data_dir, datasets, docs_dir / "methodology.md"),
        write_data_dictionary(data_dir, datasets[0], docs_dir / "data_dictionary.md"),
    ]
    if readme is not None:
        written.append(update_readme(readme, data_dir, datasets, docs_dir))
    return written
