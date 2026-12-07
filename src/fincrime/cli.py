"""Command-line entry point: ``fincrime <command> [options]``."""

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from fincrime import __version__
from fincrime.datasets import DATASETS, DatasetPaths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fincrime",
        description="Anti-money-laundering transaction monitoring on IBM AMLworld data.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("FINCRIME_DATA_DIR", "data")),
        help="where raw files and the lake are kept (default: $FINCRIME_DATA_DIR or data)",
    )
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    def add_command(name: str, help_text: str, description: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text, description=description)
        command.add_argument("--dataset", required=True, choices=DATASETS)
        return command

    add_command(
        "download",
        "download a dataset's raw files from Kaggle",
        "Fetch <dataset>_Trans.csv, _accounts.csv and _Patterns.txt into <data dir>/raw/<dataset>"
        ", skipping complete files and resuming partial ones, and record their size and SHA-256"
        " in manifest.json.",
    )
    add_command(
        "ingest",
        "convert the raw files to bronze and silver Parquet with Spark",
        "Write <data dir>/lake/<dataset>/bronze (the published text) and silver (typed tables:"
        " transactions, accounts, banks, entities, laundering_patterns, pattern_transactions),"
        " replacing any previous output.",
    )
    add_command(
        "check",
        "run the data quality checks on the silver tables",
        "Write <data dir>/lake/<dataset>/quality/report.json; exit with status 1 if a hard check"
        " fails.",
    )
    add_command(
        "profile",
        "compute the profile aggregates of the silver tables with Spark",
        "Write <data dir>/lake/<dataset>/gold/profile/: aggregate tables (Parquet) of volumes,"
        " laundering prevalence, typologies and graph structure, and summary.json.",
    )
    splits = add_command(
        "splits",
        "compute the temporal train/validation/test split",
        "Write <data dir>/lake/<dataset>/gold/splits.json: the 60/20/20 cut-offs, each split's"
        " prevalence and typology mix, and the alternatives for the rows after the documented"
        " period.",
    )
    _add_split_options(splits)
    pipeline = add_command(
        "pipeline",
        "download, ingest and check as one Prefect flow",
        "Run the fincrime-ingestion flow: download, ingest, check, and optionally profile and"
        " splits, then the rules and their evaluation, then the model's features and training,"
        " then the alert cases and the prioritised queue.",
    )
    pipeline.add_argument(
        "--skip-download", action="store_true", help="use the raw files already on disk"
    )
    pipeline.add_argument(
        "--profile", action="store_true", help="also run profile and splits after check"
    )
    _add_split_options(pipeline)

    pipeline.add_argument(
        "--rules",
        action="store_true",
        help="also run the rules engine and its evaluation (needs splits, or --profile)",
    )
    pipeline.add_argument(
        "--rules-config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP
    )
    pipeline.add_argument(
        "--train",
        action="store_true",
        help="also compute the model's features and train it (needs profile, splits and rules)",
    )
    pipeline.add_argument(
        "--trials", type=int, default=20, help="search trials with --train (default: 20)"
    )
    pipeline.add_argument(
        "--prioritise",
        action="store_true",
        help="also build the alert cases and the prioritised queue (needs the rules, the model"
        " and, optionally, screening)",
    )
    pipeline.add_argument(
        "--settings", type=Path, default=DEFAULT_SETTINGS_FILE, help=SETTINGS_HELP
    )

    rules = add_command(
        "rules",
        "run the transaction monitoring scenarios with Spark",
        "Run every enabled scenario of the scenarios file on the given splits and write"
        " <data dir>/lake/<dataset>/gold/alerts (alerts at the operating thresholds) and"
        " gold/rules/candidates (every candidate down to the most permissive tuning value)."
        " Labels are never read.",
    )
    rules.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    rules.add_argument(
        "--split",
        nargs="+",
        choices=RULE_SPLITS,
        default=list(RULE_SPLITS),
        help=f"splits to run (default: {' '.join(RULE_SPLITS)}); only their partitions are"
        " replaced",
    )
    rules.add_argument(
        "--thresholds",
        choices=("config", "tuned"),
        default="config",
        help="alert at the thresholds of the scenarios file (default) or at those chosen by"
        " rules-eval on the validation split",
    )
    rules_eval = add_command(
        "rules-eval",
        "score the rules and tune their thresholds on the validation split",
        "Sweep each scenario's tuned parameter on the validation split, choose the operating"
        " points, and score them on validation, test and the tail at the transaction, account"
        " and attempt units; write gold/rules/eval (Parquet) and gold/rules/evaluation.json.",
    )
    rules_eval.add_argument(
        "--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP
    )
    features = add_command(
        "features",
        "compute the transaction model's features with Spark",
        "Write <data dir>/lake/<dataset>/gold/features: one row per transaction with its own"
        " fields, its sender's and receiver's history, pair, pattern, graph-snapshot, rule and"
        " segment features, each from rows strictly before the transaction. Labels are never"
        " read.",
    )
    features.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    features.add_argument(
        "--reuse-rule-candidates",
        action="store_true",
        help="keep the rule candidates of gold/features from an earlier run instead of running"
        " the scenarios again",
    )
    train = add_command(
        "train",
        "train and evaluate the LightGBM transaction model",
        "Search LightGBM's hyperparameters on the validation split, fix the operating points on"
        " it, train the ablations and a shuffled-label control, then score test and the tail"
        " once; write <data dir>/lake/<dataset>/gold/model/<run>, the model file under"
        " <data dir>/models and the run to the MLflow store in <data dir>/mlruns.",
    )
    train.add_argument(
        "--trials",
        type=int,
        default=20,
        help="search trials (default: 20); a rerun with the same inputs resumes the search",
    )
    train.add_argument(
        "--search-timeout-min",
        type=float,
        help="stop starting new trials after this many minutes (a rerun carries on)",
    )
    train.add_argument(
        "--negative-rate",
        type=float,
        default=0.25,
        help="share of licit train transactions kept (default: 0.25); laundering is all kept",
    )
    train.add_argument(
        "--validation-negative-rate",
        type=float,
        default=1.0,
        help="share of licit validation transactions used for early stopping and the search"
        " (default: 1.0); thresholds and metrics always use all of validation",
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--shap",
        default="top:100",
        help="test transactions to explain with SHAP: top:<b> (those flagged at a budget of b"
        " per 10,000; default top:100) or all",
    )
    train.add_argument(
        "--start-from",
        choices=DATASETS,
        help="try the hyperparameters of this dataset's latest run as the first trial",
    )
    train.add_argument("--run-name", help="name of the run directory (default: lgbm-<time>)")
    train.add_argument(
        "--rescore",
        metavar="RUN",
        help="fit nothing: score the models of this earlier run on the current feature table,"
        " fix the operating points again on validation and read test once",
    )
    train.add_argument("--no-ablations", action="store_true", help="skip the ablation models")
    train.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    cases = add_command(
        "cases",
        "aggregate rule alerts, model flags and screening hits into cases with Spark",
        "Build one case per account and review day from the rule candidates, the LightGBM"
        " champion's scores, the GNN's scores when present and the screening results; write"
        " <data dir>/lake/<dataset>/gold/cases (cases without labels, their labels apart, and"
        " summary.json).",
    )
    cases.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_FILE, help=SETTINGS_HELP)
    cases.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    prioritise = add_command(
        "prioritise",
        "rank the cases and measure the queue against analyst capacity",
        "Fit the combined case scores on the validation split, write the prioritised queue of"
        " every split with reason codes, then measure each strategy at every capacity; write"
        " <data dir>/lake/<dataset>/gold/prioritisation/<run>. Needs no Spark.",
    )
    prioritise.add_argument(
        "--settings", type=Path, default=DEFAULT_SETTINGS_FILE, help=SETTINGS_HELP
    )
    prioritise.add_argument(
        "--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP
    )
    prioritise.add_argument("--run-name", help="name of the run directory (default: queue-<date>)")
    prioritisation_report = commands.add_parser(
        "prioritisation-report",
        help="render the prioritisation charts and docs/prioritisation.md",
        description="Read the latest gold/prioritisation run and gold/cases/summary.json of the"
        " given datasets and write PNG charts to <docs dir>/figures and the write-up to"
        " <docs dir>/prioritisation.md. Needs no Spark.",
    )
    prioritisation_report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    prioritisation_report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    commands.add_parser(
        "gnn-check",
        help="check PyTorch, CUDA and the GPU for the GNN",
        description="Print the PyTorch, CUDA and PyTorch Geometric versions and the GPU, and run a"
        " small CUDA operation; exit with status 1 if no usable GPU is found.",
    )
    gnn_train = add_command(
        "gnn-train",
        "train and evaluate the graph neural network challenger",
        "Build the transaction graph, train a GNN on the train split's labels (neighbourhoods"
        " made of earlier transactions only), stop early on validation, fix the operating"
        " points on validation, then score test and the tail once; write"
        " <data dir>/lake/<dataset>/gold/gnn/<run>, the checkpoints under"
        " <data dir>/models/<dataset>/gnn/<run> and the run to MLflow. Rerunning the same"
        " command resumes an interrupted run.",
    )
    gnn_train.add_argument("--run-name", help="run directory (default: <arch>-<settings digest>)")
    gnn_train.add_argument("--arch", choices=("pna", "gin"), default="pna")
    gnn_train.add_argument("--hidden", type=int, default=64)
    gnn_train.add_argument(
        "--fanout",
        type=parse_fanout,
        default="20,20:10,10",
        help="most recent outgoing,incoming transactions kept per node, per hop (default:"
        " 20,20:10,10)",
    )
    gnn_train.add_argument("--window-days", type=float, default=7.0)
    gnn_train.add_argument("--batch-size", type=int, default=2048)
    gnn_train.add_argument("--lr", type=float, default=5e-4)
    gnn_train.add_argument("--pos-weight", type=float, default=7.0)
    gnn_train.add_argument(
        "--negative-rate",
        type=float,
        default=0.25,
        help="share of licit train transactions drawn each epoch (default: 0.25)",
    )
    gnn_train.add_argument(
        "--validation-negative-rate",
        type=float,
        default=0.25,
        help="share of licit validation transactions in the early-stopping set (default: 0.25)",
    )
    gnn_train.add_argument("--max-epochs", type=int, default=40)
    gnn_train.add_argument("--patience", type=int, default=6)
    gnn_train.add_argument("--seed", type=int, default=42)
    gnn_train.add_argument("--workers", type=int, default=6, help="sampling processes")
    gnn_train.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    gnn_stack = add_command(
        "gnn-stack",
        "stack the GNN's score into the LightGBM model, out of fold",
        "Train one GNN per temporal fold of train, give every train transaction the score of"
        " the other fold's model and validation, test and the tail the mean of both, and train"
        " LightGBM with the champion's hyperparameters on its features plus that score; write"
        " gold/gnn/<run>/stack.json. Resumable like gnn-train.",
    )
    gnn_stack.add_argument("--run", help="the GNN run (default: the latest gnn-train run)")
    gnn_stack.add_argument("--folds", type=int, default=2)
    gnn_stack.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    gnn_pipeline = add_command(
        "gnn-pipeline",
        "train the GNN and stack it as one Prefect flow",
        "Run the fincrime-gnn flow: gnn-train with the default settings, then gnn-stack."
        " Resumable like both commands.",
    )
    gnn_pipeline.add_argument("--run-name", help="run directory (default: from the settings)")
    gnn_pipeline.add_argument("--no-stack", action="store_true", help="skip gnn-stack")
    gnn_report = commands.add_parser(
        "gnn-report",
        help="render the GNN charts and docs/gnn.md",
        description="Read the latest gold/gnn run of the given datasets, with the LightGBM"
        " champion's and the rules' aggregates, and write PNG charts to <docs dir>/figures and"
        " the write-up to <docs dir>/gnn.md. Needs neither Spark nor PyTorch.",
    )
    gnn_report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    gnn_report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    model_report = commands.add_parser(
        "model-report",
        help="render the model charts and docs/model.md",
        description="Read the latest gold/model run of the given datasets and write PNG charts to"
        " <docs dir>/figures and the write-up to <docs dir>/model.md. Needs no Spark.",
    )
    model_report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    model_report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    rules_report = commands.add_parser(
        "rules-report",
        help="render the rules charts and docs/rules.md",
        description="Read gold/rules/eval of the given datasets and write PNG charts to"
        " <docs dir>/figures and the write-up to <docs dir>/rules.md. Needs no Spark.",
    )
    rules_report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    rules_report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    rules_report.add_argument(
        "--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP
    )

    commands.add_parser(
        "ofac-download",
        help="download the OFAC sanctions lists",
        description="Fetch the SDN and consolidated lists (XML and CSV exports) from OFAC's"
        " Sanctions List Service into <data dir>/raw/ofac and record their size, SHA-256,"
        " publication and publication date in manifest.json.",
    )
    commands.add_parser(
        "ofac-ingest",
        help="convert the OFAC lists to bronze and silver Parquet",
        description="Write <data dir>/lake/ofac/bronze (every record as published), silver"
        " (entries and names, from the XML exports) and quality.json (the XML and CSV exports"
        " reconciled).",
    )
    names_download = commands.add_parser(
        "names-download",
        help="download the open name sources of the screening bench's negatives",
        description="Fetch a seeded sample of GLEIF LEI records (CC0), Wikidata name items by"
        " language (CC0) and the 1990 US census name files (public domain) into"
        " <data dir>/raw/names, and write <data dir>/lake/names/silver. Pages already on disk"
        " are reused.",
    )
    names_download.add_argument(
        "--gleif-pages", type=int, default=3, help="GLEIF pages of 200 per country (default: 3)"
    )
    names_download.add_argument("--seed", type=int, default=42)
    bench = commands.add_parser(
        "screening-bench",
        help="build the screening test bench, tune on one part and score the other once",
        description="Build the constructed bench (perturbed listed names, real unlisted names,"
        " hard negatives) with a fixed seed, screen it, choose the weights, the attribute"
        " adjustments and the thresholds on the tuning part and score the held-out part once;"
        " write <data dir>/lake/screening/bench (the queries, never committed) and eval"
        " (aggregates and the chosen config.json).",
    )
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument(
        "--target-recall",
        type=float,
        default=0.95,
        help="recall on the tuning part that the operating threshold must reach (default: 0.95)",
    )
    bench.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=WORKERS_HELP)
    bench.add_argument(
        "--rescreen", action="store_true", help="screen again even if the bench is unchanged"
    )
    screen = commands.add_parser(
        "screen",
        help="screen names against the sanctions lists",
        description="With --dataset, give a seeded fraction of the dataset's entities a synthetic"
        " name from the held-out bench and write <data dir>/lake/<dataset>/gold/screening"
        " (entities, accounts, summary.json); with --names, screen the names of a CSV file"
        " (columns name and optionally kind, birth_year, country) into --output. Uses the"
        " configuration chosen by screening-bench.",
    )
    target = screen.add_mutually_exclusive_group(required=True)
    target.add_argument("--dataset", choices=DATASETS)
    target.add_argument("--names", type=Path, help="a CSV file of names to screen")
    screen.add_argument("--output", type=Path, help="with --names: a .parquet or .csv file")
    screen.add_argument(
        "--fraction", type=float, default=0.2, help="share of entities screened (default: 0.2)"
    )
    screen.add_argument(
        "--listed-rate",
        type=float,
        default=0.002,
        help="share of screened entities given a perturbed listed name (default: 0.002)",
    )
    screen.add_argument(
        "--hard-rate",
        type=float,
        default=0.02,
        help="share given a hard negative name (default: 0.02)",
    )
    screen.add_argument("--seed", type=int, default=42)
    screen.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=WORKERS_HELP)
    screening_report = commands.add_parser(
        "screening-report",
        help="render the screening charts and docs/screening.md",
        description="Read <data dir>/lake/screening/eval, the OFAC and name-source manifests and,"
        " when present, gold/screening of the given datasets, and write PNG charts to"
        " <docs dir>/figures and the write-up to <docs dir>/screening.md. Needs no Spark.",
    )
    screening_report.add_argument("--dataset", nargs="*", choices=DATASETS, default=[])
    screening_report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    screening_pipeline = commands.add_parser(
        "screening-pipeline",
        help="download the lists, build the bench and screen a dataset as one Prefect flow",
        description="Run the fincrime-screening flow: ofac-download, ofac-ingest, names-download,"
        " screening-bench and, with --dataset, screen.",
    )
    screening_pipeline.add_argument("--dataset", choices=DATASETS)
    screening_pipeline.add_argument(
        "--skip-download", action="store_true", help="use the lists and names already on disk"
    )
    screening_pipeline.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help=WORKERS_HELP
    )

    _add_stream_commands(commands, add_command)
    _add_validation_commands(commands, add_command)
    _add_reference_command(commands)
    _add_investigation_commands(commands, add_command)

    report = commands.add_parser(
        "report",
        help="render the profile charts and docs/eda.md",
        description="Read the gold profiles and splits of the given datasets and write PNG charts"
        " to <docs dir>/figures and the write-up to <docs dir>/eda.md. Needs no Spark.",
    )
    report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    return parser


# Screening runs in worker processes (fork) where the platform has them.
DEFAULT_WORKERS = min(16, os.cpu_count() or 1)
WORKERS_HELP = f"screening processes (default: {DEFAULT_WORKERS})"

# The options of fincrime.splits and fincrime.rules, repeated here so that building the parser
# imports no Spark (a test keeps them in step).
TAIL_POLICIES = ("separate", "test", "drop")
BOUNDARIES = ("timestamp", "day")
RULE_SPLITS = ("validation", "test", "tail")
DEFAULT_RULES_FILE = Path("config/scenarios.yaml")
RULES_CONFIG_HELP = "the scenarios file (default: config/scenarios.yaml)"
DEFAULT_SETTINGS_FILE = Path("config/prioritisation.yaml")
SETTINGS_HELP = "the case queue settings (default: config/prioritisation.yaml)"


def _add_stream_commands(commands: Any, add_command: Callable[..., Any]) -> None:
    """The streaming commands: side tables, replay, online scoring, parity and the report."""
    prepare = add_command(
        "stream-prepare",
        "write the side tables the streaming scorer reads from batch, with Spark",
        "Write <data dir>/lake/<dataset>/gold/stream/side: account ids, the high-degree segment,"
        " the account scenarios' rule candidates with the minute they become usable and the"
        " dollar rates, as the nightly batch publishes them.",
    )
    prepare.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)

    def connection(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--bootstrap",
            help="Kafka bootstrap servers (default: $FINCRIME_KAFKA_BOOTSTRAP or localhost:9094)",
        )
        command.add_argument("--tag", help="suffix of the topic names, to keep replays apart")
        command.add_argument(
            "--split",
            choices=STREAM_SPLITS,
            default="test",
            help="the split whose start (and end) bound the replay (default: test)",
        )
        command.add_argument(
            "--from",
            dest="start",
            type=_minute,
            help="replay from this time (default: split start)",
        )

    produce = add_command(
        "stream-produce",
        "replay silver transactions onto the transactions topic in event-time order",
        "Send the transfers of the range, in timestamp order and without their label, to"
        " transactions.<dataset>[.<tag>] (one partition), at --speedup times the data's clock or"
        " as fast as possible. Needs no Spark.",
    )
    connection(produce)
    produce.add_argument(
        "--to",
        dest="end",
        type=_minute,
        help="replay up to this time, excluded (default: split end)",
    )
    produce.add_argument(
        "--speedup", type=float, help="times faster than the data's clock (default: no pacing)"
    )
    produce.add_argument(
        "--recreate", action="store_true", help="delete and recreate the topics first"
    )
    score = add_command(
        "stream-score",
        "score the transactions topic online and publish alerts",
        "Build the online state from the silver transfers before the range, then consume"
        " transactions.<dataset>[.<tag>], score each transfer with the LightGBM champion and"
        " publish alerts to alerts.<dataset>[.<tag>]; write scores, features, alerts and"
        " measurements to <data dir>/lake/<dataset>/gold/stream/runs/<run>. Rerunning the same"
        " run resumes from its committed offset. Needs no Spark.",
    )
    connection(score)
    score.add_argument("--run", required=True, help="name of the run")
    score.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    score.add_argument(
        "--operating-point",
        default="budget_100",
        help="the champion's operating point that raises model alerts (default: budget_100,"
        " the case trigger of config/prioritisation.yaml)",
    )
    score.add_argument("--batch", type=int, default=2000, help="messages per poll (default 2000)")
    score.add_argument(
        "--idle-timeout",
        type=float,
        default=30.0,
        help="stop after this many seconds without a message (default 30)",
    )
    score.add_argument("--no-features", action="store_true", help="write scores and latencies only")
    score.add_argument("--max-messages", type=int, help="stop after this many transfers")
    score.add_argument(
        "--reset",
        action="store_true",
        help="forget the run first: its committed offsets and its directory (a fresh run)",
    )
    score.add_argument(
        "--first-message-timeout",
        type=float,
        default=900.0,
        help="stop if no message arrives in this many seconds after the start (default 900)",
    )
    topics = add_command(
        "stream-topics",
        "create the transactions and alerts topics of a dataset",
        "Create transactions.<dataset>[.<tag>] (one partition) and alerts.<dataset>[.<tag>]"
        " (three) if they do not exist; with --recreate, delete them first. Needs no Spark.",
    )
    topics.add_argument(
        "--bootstrap",
        help="Kafka bootstrap servers (default: $FINCRIME_KAFKA_BOOTSTRAP or localhost:9094)",
    )
    topics.add_argument("--tag", help="suffix of the topic names")
    topics.add_argument("--recreate", action="store_true", help="delete the topics first")
    score.add_argument(
        "--role",
        choices=("throughput", "latency", "restart"),
        help="what the run measures in docs/streaming.md (recorded in gold/stream/report.json)",
    )
    parity = add_command(
        "stream-parity",
        "compare a streaming run's features and scores with the batch ones",
        "Join the run's features and scores with gold/features and the champion's batch scores"
        " for every transaction, count mismatches by feature and write parity.json into the"
        " run's directory. Needs no Spark.",
    )
    parity.add_argument("--run", required=True, help="the streaming run")
    stream_report = commands.add_parser(
        "stream-report",
        help="render the streaming charts and docs/streaming.md",
        description="Read the streaming runs listed in each dataset's gold/stream/report.json"
        " and write PNG charts to <docs dir>/figures and the write-up to <docs dir>/streaming.md."
        " Needs neither Spark nor Kafka.",
    )
    stream_report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    stream_report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )


VALIDATION_RUN_KINDS = ("seeds", "controls", "hyperparameters", "random_split", "adversarial")
VALIDATION_PARTS = (
    "performance",
    "stability",
    "below_the_line",
    "coverage",
    "dollars",
    "leakage",
    "open_items",
)


def _add_validation_commands(commands: Any, add_command: Callable[..., Any]) -> None:
    """The independent validation: checks, retrainings, transfer and the report."""
    validate = add_command(
        "validate",
        "validate the champion and the other detectors from their artefacts",
        "Read the champion's scores and operating points, the rules' candidates, the case queue,"
        " the GNN's and the streaming run's outputs, and write <data dir>/lake/<dataset>/gold/"
        "validation/<part>.json: out-of-time performance with intervals, score and feature"
        " stability, below-the-line bands, coverage by typology, laundered dollars reached,"
        " leakage checks and the open questions of the earlier work. Needs no Spark; the"
        " leakage part also reads the facts of validate-spark and validate-prefix when present.",
    )
    validate.add_argument(
        "--part",
        nargs="+",
        choices=VALIDATION_PARTS,
        default=list(VALIDATION_PARTS),
        help="parts to compute (default: all)",
    )
    validate.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    validate.add_argument(
        "--settings", type=Path, default=DEFAULT_SETTINGS_FILE, help=SETTINGS_HELP
    )
    validate.add_argument(
        "--reps", type=int, default=500, help="bootstrap resamples (default: 500)"
    )
    add_command(
        "validate-spark",
        "compute the validation facts that need Spark",
        "Write <data dir>/lake/<dataset>/gold/validation/facts: for every scored transaction,"
        " whether its sender, receiver or pair had laundering in train (identity leakage), and"
        " when each high-degree account reached the segment's threshold inside train.",
    )
    prefix = add_command(
        "validate-prefix",
        "rebuild the features on the data cut at a minute and compare them, with Spark",
        "Copy the silver transactions before a cut-off into a scratch lake under"
        " <data dir>/validation/prefix/, rebuild every feature there and compare each feature"
        " of each transaction before the cut-off with gold/features; write"
        " gold/validation/prefix-<cut>.json. A feature that changes reads rows at or after the"
        " cut-off.",
    )
    prefix.add_argument(
        "--cut",
        type=_minute,
        required=True,
        help="the cut-off minute, YYYY-MM-DDTHH:MM (rows at or after it are dropped)",
    )
    prefix.add_argument(
        "--rates",
        choices=("full", "prefix"),
        default="full",
        help="price dollars with the rates of the full data (default; isolates every other"
        " input) or with rates recomputed on the cut data (measures the rates' lookahead)",
    )
    prefix.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    runs = add_command(
        "validate-runs",
        "retrain around the champion: seeds, controls, hyperparameters, splits",
        "Fit models next to the champion without replacing it: other seeds of its protocol,"
        " more shuffled-label controls, a random draw of hyperparameters scored on validation,"
        " a random (time-agnostic) split and label-free split classifiers; write"
        " gold/validation/runs/<run>.json and the model files under"
        " <data dir>/models/<dataset>/validation. A rerun skips what is done.",
    )
    runs.add_argument(
        "--what",
        nargs="+",
        choices=VALIDATION_RUN_KINDS,
        default=list(VALIDATION_RUN_KINDS),
        help="run kinds, in order (default: all)",
    )
    runs.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    runs.add_argument("--control-seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    runs.add_argument("--hp-draws", type=int, default=6)
    transfer = add_command(
        "validate-transfer",
        "score a dataset with another dataset's champion, unchanged",
        "Score every split of <dataset>'s gold/features with the latest model of --model-from,"
        " at that model's own thresholds and at thresholds fixed again on <dataset>'s validation"
        " split; write gold/validation/transfer-<model dataset>.json.",
    )
    transfer.add_argument("--model-from", required=True, choices=DATASETS)
    untyped = add_command(
        "untyped",
        "try detectors aimed at untyped laundering, chosen on validation",
        "Fit a LightGBM on untyped laundering (in no listed attempt) with the champion's"
        " hyperparameters, and evaluate it, the champion and two rules (high-degree senders"
        " paying by cash, cheque, card or bitcoin; accounts with laundering in train) on"
        " untyped laundering against licit transfers: choose on validation, then read test"
        " once; write gold/untyped/untyped.json.",
    )
    untyped.add_argument("--threads", type=int, default=0, help="LightGBM threads (0: all)")
    pipeline = commands.add_parser(
        "validation-pipeline",
        help="run the whole validation as one Prefect flow",
        description="Run the fincrime-validation flow: for each --dataset, validate-spark, the"
        " prefix check at its --cut (full and recomputed rates), validate-runs and validate;"
        " then validate-transfer of --model-from's champion to each --transfer dataset, and the"
        " report with --docs-dir. Resumable like each command.",
    )
    pipeline.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    pipeline.add_argument(
        "--cut",
        nargs="*",
        default=[],
        metavar="DATASET=MINUTE",
        help="prefix-check cut-off per dataset, e.g. HI-Small=2022-09-09T12:00",
    )
    pipeline.add_argument("--transfer", nargs="*", choices=DATASETS, default=[])
    pipeline.add_argument("--model-from", choices=DATASETS)
    pipeline.add_argument(
        "--what", nargs="+", choices=VALIDATION_RUN_KINDS, default=list(VALIDATION_RUN_KINDS)
    )
    pipeline.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    pipeline.add_argument(
        "--settings", type=Path, default=DEFAULT_SETTINGS_FILE, help=SETTINGS_HELP
    )
    pipeline.add_argument("--docs-dir", type=Path, help="also render the report there")
    report = commands.add_parser(
        "validation-report",
        help="render the validation charts, docs/validation.md, the findings and model cards",
        description="Read gold/validation of the given datasets and write PNG charts to"
        " <docs dir>/figures, the write-up to <docs dir>/validation.md, the findings register"
        " to <docs dir>/validation_findings.yaml and the model cards to"
        " <docs dir>/model_cards/. Needs no Spark.",
    )
    report.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    report.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    report.add_argument(
        "--first-run",
        type=Path,
        help="where the validation as first run is kept, with the same lake layout (default:"
        " <data dir>/baseline): the register's findings come from it, their re-check from the"
        " current artefacts",
    )


def _add_reference_command(commands: Any) -> None:
    reference = commands.add_parser(
        "reference-docs",
        help="render docs/architecture.md, docs/methodology.md and docs/data_dictionary.md",
        description="Write the architecture (from docker-compose.yml and the command-line"
        " parser), the methodology (from the splits, the operating points, the queue and the"
        " validation) and the data dictionary (from the lake's Parquet schemas, no rows read;"
        " the first --dataset's layout) to --docs-dir.",
    )
    reference.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
    reference.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="where to write (default: docs)"
    )
    reference.add_argument(
        "--compose-file",
        type=Path,
        default=Path("docker-compose.yml"),
        help="the compose file to describe (default: docker-compose.yml)",
    )
    reference.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="the README whose results block is rewritten (default: README.md)",
    )


INVESTIGATION_COMMANDS = (
    "graph-export",
    "graph-index",
    "graph-sync",
    "serve",
    "api-parity",
    "api-bench",
    "desk-bundle",
    "investigation-report",
    "investigation-pipeline",
)
DEFAULT_BUNDLE_DIR = Path("app/bundle")
SCORE_FROM_HELP = (
    "build the scorer's state up to the start of this split, or to a YYYY-MM-DD[THH:MM] time,"
    " or 'none' for no scorer (default: test)"
)


def _add_investigation_commands(commands: Any, add_command: Callable[..., Any]) -> None:
    """The investigation graph, the service, the desk's bundle and their write-up."""
    add_command(
        "graph-export",
        "write the investigation graph's bulk import files from the lake",
        "Write <data dir>/neo4j/import/<dataset>: CSV files of accounts, entities, banks,"
        " attempts, cases and alerts, the transfers one file a day, and import.args for"
        " neo4j-admin database import full; record counts and timings in gold/graph/export.json."
        " Needs no Spark.",
    )
    add_command(
        "graph-index",
        "create the graph's constraints and indexes after the bulk import",
        "Create the constraints and indexes of the investigation graph in the dataset's Neo4j"
        " database, wait until they are online and write gold/graph/index.json with their"
        " timings and the graph's counts.",
    )
    sync = add_command(
        "graph-sync",
        "add the streaming scorer's alerts to the graph as they arrive",
        "Consume alerts.<dataset>[.<tag>] and add each batch of alerts to the graph (an Alert"
        " node on both ends of the transfer, the streaming score on the transfer), committing"
        " offsets after each batch.",
    )
    sync.add_argument(
        "--bootstrap",
        help="Kafka bootstrap servers (default: $FINCRIME_KAFKA_BOOTSTRAP or localhost:9094)",
    )
    sync.add_argument("--tag", help="suffix of the topic names")
    sync.add_argument("--run", default="sync", help="name of the synchronisation (its group)")
    sync.add_argument(
        "--idle-timeout",
        type=float,
        help="stop after this many seconds without an alert (default: run until stopped)",
    )
    sync.add_argument(
        "--reset", action="store_true", help="read the topic from the start (forget offsets)"
    )
    serve = add_command(
        "serve",
        "run the investigation service (FastAPI)",
        "Serve the case queue, case and account views, the investigation queries and the"
        " scoring endpoint over HTTP; the OpenAPI documentation is at /docs. The graph is the"
        " dataset's Neo4j database ($FINCRIME_NEO4J_URI, $FINCRIME_NEO4J_PASSWORD), or the"
        " desk's bundle with --bundle.",
    )
    serve.add_argument("--host", default="127.0.0.1", help="interface (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    serve.add_argument(
        "--bundle", type=Path, help="answer from this bundle directory instead of Neo4j"
    )
    serve.add_argument("--score-from", default="test", help=SCORE_FROM_HELP)
    serve.add_argument(
        "--operating-point",
        default="budget_100",
        help="the champion's operating point that raises alerts (default: budget_100)",
    )
    serve.add_argument("--config", type=Path, default=DEFAULT_RULES_FILE, help=RULES_CONFIG_HELP)
    serve.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="the findings and model cards"
    )
    parity = add_command(
        "api-parity",
        "score a split through the service and compare with the batch scores",
        "Send the split's silver transfers in event-time order to a running service (started"
        " with --score-from <split>), the first ones one request each and the rest in batches,"
        " and compare each score with the champion's batch score; write"
        " gold/service/parity.json.",
    )
    parity.add_argument("--url", default="http://localhost:8000", help="the service")
    parity.add_argument("--split", choices=STREAM_SPLITS, default="test")
    parity.add_argument(
        "--single", type=int, default=2000, help="transfers sent one per request (default 2000)"
    )
    parity.add_argument("--batch", type=int, default=1000, help="transfers per batch request")
    parity.add_argument("--limit", type=int, help="stop after this many transfers")
    bench = add_command(
        "api-bench",
        "time the service's read endpoints",
        "Time the queue, case, account and investigation endpoints of a running service on a"
        " sample of the queue's cases; write gold/service/bench.json.",
    )
    bench.add_argument("--url", default="http://localhost:8000", help="the service")
    bench.add_argument("--cases", type=int, default=30, help="cases sampled (default 30)")
    for name, help_text, description in (
        (
            "desk-bundle",
            "build the investigator desk's bundle from the lake",
            "Write the bundle directory (default app/bundle): the monitoring results of each"
            " dataset as aggregates and a few example cases with their transfers, pseudonymised,"
            " in the shape of the graph, a manifest and a NOTICE (CDLA-Sharing-1.0). Needs no"
            " Spark.",
        ),
        (
            "investigation-report",
            "render docs/investigation.md from the graph and service measurements",
            "Read gold/graph, gold/service and the bulk import's records of the given datasets"
            " and the bundle's manifest, and write PNG charts to <docs dir>/figures and the"
            " write-up to <docs dir>/investigation.md. Needs no Spark.",
        ),
        (
            "investigation-pipeline",
            "export the graphs, build the bundle and render the write-up as one Prefect flow",
            "Run the fincrime-investigation flow: graph-export of each dataset, desk-bundle"
            " and investigation-report.",
        ),
    ):
        command = commands.add_parser(name, help=help_text, description=description)
        command.add_argument("--dataset", required=True, nargs="+", choices=DATASETS)
        command.add_argument(
            "--docs-dir", type=Path, default=Path("docs"), help="where docs are (default: docs)"
        )
        command.add_argument(
            "--bundle-dir",
            type=Path,
            default=DEFAULT_BUNDLE_DIR,
            help=f"the bundle directory (default: {DEFAULT_BUNDLE_DIR})",
        )


def _score_start(paths: DatasetPaths, value: str) -> datetime | None:
    from fincrime.stream_kafka import split_bounds

    if value == "none":
        return None
    if value in STREAM_SPLITS:
        return split_bounds(paths, value)[0]
    return _minute(value)


def _run_investigation(args: argparse.Namespace, log: logging.Logger, started: float) -> int:
    """The investigation commands: none needs Spark."""
    if args.command == "desk-bundle":
        from fincrime.bundle_build import BundleBuildError, build_bundle

        try:
            manifest = build_bundle(args.data_dir, args.dataset, args.bundle_dir, args.docs_dir)
        except BundleBuildError as error:
            log.error("%s", error)
            return 1
        log.info("bundle written to %s: %s", args.bundle_dir, json.dumps(manifest["totals"]))
    elif args.command == "investigation-report":
        from fincrime.investigation_report import render_investigation_report

        written = render_investigation_report(
            args.data_dir, args.dataset, args.docs_dir, args.bundle_dir
        )
        log.info("wrote %d files to %s", len(written), args.docs_dir)
    elif args.command == "investigation-pipeline":
        from fincrime.flow import investigation_flow

        result = investigation_flow(
            args.dataset,
            str(args.data_dir),
            bundle_dir=str(args.bundle_dir),
            docs_dir=str(args.docs_dir),
        )
        log.info("flow result: %s", json.dumps(result, default=str)[:2000])
    else:
        return _run_dataset_investigation(args, DatasetPaths(args.data_dir, args.dataset), log)
    log.info("%s done in %.1f s", args.command, time.perf_counter() - started)
    return 0


def _run_dataset_investigation(
    args: argparse.Namespace, paths: DatasetPaths, log: logging.Logger
) -> int:
    started = time.perf_counter()
    if args.command == "graph-export":
        from fincrime.graph_export import GraphExportError, export_graph

        try:
            document = export_graph(paths)
        except GraphExportError as error:
            log.error("%s", error)
            return 1
        log.info("graph files written: %s", json.dumps(document["counts"]))
    elif args.command in ("graph-index", "graph-sync"):
        from fincrime.graph_store import Connection, GraphStore, GraphStoreError

        try:
            with GraphStore(Connection.from_env(paths.graph_database)) as store:
                if args.command == "graph-index":
                    from fincrime.graph_store import write_index_record

                    document = write_index_record(paths, store)
                    log.info("indexes online in %.1f s", document["schema"]["online_s"])
                else:
                    from fincrime import stream_kafka as sk
                    from fincrime.graph_store import sync_stream_alerts

                    _, alerts = sk.topic_names(paths.dataset, args.tag)
                    result = sync_stream_alerts(
                        store,
                        sk.bootstrap_servers(args.bootstrap),
                        alerts,
                        group=f"fincrime-graph-{paths.dataset}-{args.run}",
                        run=args.run,
                        idle_timeout_s=args.idle_timeout,
                        reset=args.reset,
                    )
                    log.info("synchronised: %s", json.dumps(result))
        except GraphStoreError as error:
            log.error("%s", error)
            return 1
    elif args.command == "serve":
        import uvicorn

        from fincrime.service import create_app

        app = create_app(*_service_parts(args, paths, log))
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif args.command in ("api-parity", "api-bench"):
        from fincrime.service_bench import ServiceBenchError, api_bench, api_parity

        try:
            if args.command == "api-parity":
                document = api_parity(
                    paths,
                    args.url,
                    split=args.split,
                    single=args.single,
                    batch=args.batch,
                    limit=args.limit,
                )
                log.info(
                    "%d transfers, %d exact, max difference %s, flips %s",
                    document["transfers"],
                    document["scores_exact_float32"],
                    document["score_max_abs_diff"],
                    json.dumps(document["decision_flips"]),
                )
            else:
                document = api_bench(paths, args.url, cases=args.cases)
                log.info("endpoints: %s", json.dumps(document["endpoints"]))
        except ServiceBenchError as error:
            log.error("%s", error)
            return 1
    log.info("%s %s done in %.1f s", args.command, args.dataset, time.perf_counter() - started)
    return 0


def _service_parts(args: argparse.Namespace, paths: DatasetPaths, log: logging.Logger):
    """The backend and the scorer ``serve`` was asked for."""
    if args.bundle:
        from fincrime.desk.bundle import BundleBackend

        backend: Any = BundleBackend(args.bundle, paths.dataset)
    else:
        from fincrime.graph_store import Connection, GraphStore
        from fincrime.investigation import GraphBackend

        store = GraphStore(Connection.from_env(paths.graph_database))
        backend = GraphBackend(paths, store, args.docs_dir)
    start = _score_start(paths, args.score_from)
    scorer = None
    if start is not None:
        from fincrime.scenarios import load_rules
        from fincrime.service_scoring import OnlineScorer

        scorer = OnlineScorer(
            paths, load_rules(args.config), start, operating_point=args.operating_point
        )
        log.info("the scorer's state is built up to %s in the background", start.isoformat())
    return backend, scorer


STREAM_SPLITS = ("validation", "test", "tail")


def _minute(text: str) -> datetime:
    """A ``YYYY-MM-DD[THH:MM]`` time."""
    return datetime.fromisoformat(text)


def parse_fanout(text: str) -> tuple[tuple[int, int], ...]:
    """``"20,20:5,5"`` -> ``((20, 20), (5, 5))``: outgoing and incoming edges kept per hop."""
    try:
        hops = tuple(tuple(int(k) for k in hop.split(",")) for hop in text.split(":"))
    except ValueError:
        hops = ()
    if not hops or any(len(h) != 2 or min(h) < 0 for h in hops):
        raise argparse.ArgumentTypeError(f"fanout {text!r} is not like 20,20:5,5")
    return hops  # type: ignore[return-value]


def _add_split_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--tail",
        choices=TAIL_POLICIES,
        default=TAIL_POLICIES[0],
        help="rows after the documented period: a separate set, part of test, or dropped"
        f" (default: {TAIL_POLICIES[0]})",
    )
    command.add_argument(
        "--boundary",
        choices=BOUNDARIES,
        default=BOUNDARIES[0],
        help=f"cut at exact timestamps or at midnights (default: {BOUNDARIES[0]})",
    )


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # httpx logs every request URL, and the download URLs carry signatures.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("py4j").setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    _configure_logging()
    log = logging.getLogger("fincrime")
    started = time.perf_counter()
    # Imports neither Spark nor Prefect.
    from fincrime.queue_settings import SettingsError
    from fincrime.scenarios import ScenarioConfigError

    try:
        return _run(args, log, started)
    except (ScenarioConfigError, SettingsError) as error:
        # An invalid scenarios or settings file is reported as a message, not a traceback.
        log.error("%s", error)
        return 2


def _run(args: argparse.Namespace, log: logging.Logger, started: float) -> int:
    if args.command == "report":
        from fincrime.report import render_report

        written = render_report(args.data_dir, args.dataset, args.docs_dir)
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command == "rules-report":
        from fincrime.rules_report import render_rules_report
        from fincrime.scenarios import load_rules

        written = render_rules_report(
            args.data_dir, args.dataset, args.docs_dir, load_rules(args.config)
        )
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("rules-report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command == "gnn-report":
        from fincrime.gnn_report import render_gnn_report

        written = render_gnn_report(args.data_dir, args.dataset, args.docs_dir)
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("gnn-report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command == "gnn-check":
        from fincrime.gnn_model import GNNError, gnn_check

        try:
            info = gnn_check()
        except GNNError as error:
            log.error("%s", error)
            return 1
        print(json.dumps(info, indent=2))
        return 0
    if args.command in SCREENING_COMMANDS:
        return _run_screening(args, log, started)
    if args.command == "model-report":
        from fincrime.model_report import render_model_report

        written = render_model_report(args.data_dir, args.dataset, args.docs_dir)
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("model-report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command == "prioritisation-report":
        from fincrime.prioritisation_report import render_prioritisation_report

        written = render_prioritisation_report(args.data_dir, args.dataset, args.docs_dir)
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("prioritisation-report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command == "stream-report":
        from fincrime.stream_report import render_stream_report

        written = render_stream_report(args.data_dir, args.dataset, args.docs_dir)
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("stream-report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command == "validation-pipeline":
        from fincrime.flow import validation_flow

        cuts = dict(item.split("=", 1) for item in args.cut)
        result = validation_flow(
            args.dataset,
            str(args.data_dir),
            transfer=args.transfer,
            model_from=args.model_from,
            prefix_cuts=cuts,
            run_kinds=args.what,
            rules_config=str(args.config),
            settings=str(args.settings),
            docs_dir=str(args.docs_dir) if args.docs_dir else None,
        )
        log.info("flow result: %s", json.dumps(result, default=str)[:2000])
        return 0
    if args.command == "reference-docs":
        from fincrime.reference_docs import write_reference_docs

        written = write_reference_docs(
            args.data_dir, args.dataset, args.docs_dir, args.compose_file, args.readme
        )
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        return 0
    if args.command == "validation-report":
        from fincrime.validation_report import render_validation_report

        written = render_validation_report(
            args.data_dir, args.dataset, args.docs_dir, args.first_run
        )
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("validation-report done in %.1f s", time.perf_counter() - started)
        return 0
    if args.command in INVESTIGATION_COMMANDS:
        return _run_investigation(args, log, started)
    paths = DatasetPaths(args.data_dir, args.dataset)
    if args.command in VALIDATION_COMMANDS:
        return _run_validation(args, paths, log, started)
    if args.command in STREAM_COMMANDS:
        return _run_stream(args, paths, log, started)
    if args.command == "prioritise":
        from fincrime.prioritisation import PrioritisationError, run_prioritisation
        from fincrime.queue_settings import load_settings
        from fincrime.scenarios import load_rules

        try:
            document = run_prioritisation(
                paths, load_settings(args.settings), load_rules(args.config), run_name=args.run_name
            )
        except PrioritisationError as error:
            log.error("%s", error)
            return 1
        strategy = document["settings"]["queue_strategy"]
        point = document["operating_point"][strategy]
        for split, values in point.items():
            log.info(
                "%s %s at %d cases a day: %.1f%% of laundering transactions, %.2f per analyst hour",
                strategy,
                split,
                document["settings"]["capacity"]["cases_per_day"],
                100 * (values["recall_transactions"] or 0),
                values["transactions_per_hour"] or 0,
            )
        log.info("prioritise %s done in %.1f s", args.dataset, time.perf_counter() - started)
        return 0

    # Spark and Prefect are imported on demand: downloading needs neither, nor a JVM.
    if args.command == "download":
        from fincrime.download import download_dataset

        manifest = download_dataset(paths)
        for record in manifest["files"].values():
            log.info("%s  %s  %d bytes", record["sha256"], record["name"], record["bytes"])
    elif args.command == "ingest":
        from fincrime.ingest import ingest
        from fincrime.spark import get_spark

        ingest(get_spark(), paths)
    elif args.command == "check":
        from fincrime.checks import run_checks
        from fincrime.spark import get_spark

        report = run_checks(get_spark(), paths)
        report.write(paths.quality_report)
        log.info("quality report written to %s", paths.quality_report)
        if not report.passed:
            names = ", ".join(c.name for c in report.hard_failures)
            log.error("hard checks failed: %s", names)
            return 1
    elif args.command == "profile":
        from fincrime.profiling import run_profile
        from fincrime.spark import get_spark

        summary = run_profile(get_spark(), paths)
        log.info("profile written to %s (%s)", paths.profile_dir, summary["timings_s"])
    elif args.command == "splits":
        from fincrime.spark import get_spark
        from fincrime.splits import build_splits

        build_splits(get_spark(), paths, tail_policy=args.tail, boundary=args.boundary)
        log.info("splits written to %s", paths.splits_file)
    elif args.command == "rules":
        from fincrime.rules import run_rules, tuned_thresholds
        from fincrime.scenarios import load_rules
        from fincrime.spark import get_spark

        rules = load_rules(args.config)
        if args.thresholds == "tuned":
            rules = rules.with_thresholds(tuned_thresholds(paths))
        run = run_rules(get_spark(), paths, rules, splits=args.split, thresholds=args.thresholds)
        log.info("alerts written to %s (%s)", paths.alerts_dir, run["timings_s"])
    elif args.command == "rules-eval":
        from fincrime.rules_eval import evaluate_rules
        from fincrime.scenarios import load_rules
        from fincrime.spark import get_spark

        document = evaluate_rules(get_spark(), paths, load_rules(args.config))
        log.info("evaluation written to %s (%s)", paths.rules_dir, document["timings_s"])
    elif args.command == "features":
        from fincrime.features import build_features
        from fincrime.scenarios import load_rules
        from fincrime.spark import get_spark

        document = build_features(
            get_spark(),
            paths,
            load_rules(args.config),
            reuse_rule_candidates=args.reuse_rule_candidates,
        )
        log.info("features written to %s (%s)", paths.features_dir, document["timings_s"])
    elif args.command == "cases":
        from fincrime.cases import CaseError, run_cases
        from fincrime.queue_settings import load_settings
        from fincrime.scenarios import load_rules
        from fincrime.spark import get_spark

        try:
            summary = run_cases(
                get_spark(), paths, load_rules(args.config), load_settings(args.settings)
            )
        except CaseError as error:
            log.error("%s", error)
            return 1
        for split, values in summary["splits"].items():
            log.info("%s: %d cases (%s)", split, values["cases"], json.dumps(values["by_triggers"]))
        log.info("cases written to %s (%s)", paths.cases_dir, summary["timings_s"])
    elif args.command == "train":
        from fincrime.model import TrainConfig, best_params_of, train_model
        from fincrime.spark import get_spark

        initial = None
        if args.start_from:
            initial = best_params_of(DatasetPaths(args.data_dir, args.start_from))
        config = TrainConfig(
            initial_params=initial,
            initial_params_from=args.start_from,
            trials=args.trials,
            negative_rate=args.negative_rate,
            validation_negative_rate=args.validation_negative_rate,
            seed=args.seed,
            search_timeout_min=args.search_timeout_min,
            shap_rows=args.shap,
            ablations=not args.no_ablations,
            rescore_run=args.rescore,
        )
        document = train_model(
            paths,
            config,
            spark_factory=get_spark,
            run_name=args.run_name,
            log_mlflow=not args.no_mlflow,
        )
        main = document["results"]["main"]
        log.info(
            "run %s: validation PR-AUC %.4f, threshold %.4f; written to %s",
            document["run"],
            main["validation"]["pr_auc"] or 0,
            document["threshold"]["value"],
            paths.model_run_dir(document["run"]),
        )
    elif args.command == "gnn-train":
        from fincrime.gnn_model import GNNConfig, train_gnn

        config = GNNConfig(
            arch=args.arch,
            hidden=args.hidden,
            fanout=args.fanout,
            window_min=round(args.window_days * 1_440),
            batch_size=args.batch_size,
            lr=args.lr,
            pos_weight=args.pos_weight,
            negative_rate=args.negative_rate,
            validation_negative_rate=args.validation_negative_rate,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,
            workers=args.workers,
        )
        document = train_gnn(paths, config, run_name=args.run_name, log_mlflow=not args.no_mlflow)
        result = document["results"]["gnn"]
        log.info(
            "run %s: validation PR-AUC %.4f, test PR-AUC %.4f, best epoch %d; written to %s",
            document["run"],
            result["validation"]["pr_auc"] or 0,
            (result.get("test") or {}).get("pr_auc") or 0,
            document["best_epoch"],
            paths.gold_dir / "gnn" / document["run"],
        )
    elif args.command == "gnn-stack":
        from fincrime.gnn_model import latest_run, stack_gnn

        document = stack_gnn(
            paths, args.run or latest_run(paths), folds=args.folds, log_mlflow=not args.no_mlflow
        )
        log.info(
            "stacked run %s: validation PR-AUC %.4f",
            document["run"],
            document["results"]["stack"]["validation"]["pr_auc"] or 0,
        )
    elif args.command == "gnn-pipeline":
        from fincrime.flow import gnn_flow

        result = gnn_flow(
            args.dataset, str(args.data_dir), run_name=args.run_name, stack=not args.no_stack
        )
        log.info("flow result: %s", json.dumps(result))
    elif args.command == "pipeline":
        from fincrime.flow import QualityCheckFailed, ingestion_flow

        try:
            result = ingestion_flow(
                args.dataset,
                str(args.data_dir),
                skip_download=args.skip_download,
                profile=args.profile,
                tail_policy=args.tail,
                boundary=args.boundary,
                rules=args.rules,
                rules_config=str(args.rules_config),
                train=args.train,
                trials=args.trials,
                prioritise=args.prioritise,
                settings=str(args.settings),
            )
        except QualityCheckFailed as error:
            log.error("%s", error)
            return 1
        log.info("flow result: %s", json.dumps(result))
    log.info("%s %s done in %.1f s", args.command, args.dataset, time.perf_counter() - started)
    return 0


STREAM_COMMANDS = (
    "stream-prepare",
    "stream-produce",
    "stream-score",
    "stream-parity",
    "stream-topics",
)
VALIDATION_COMMANDS = (
    "validate",
    "validate-spark",
    "validate-prefix",
    "validate-runs",
    "validate-transfer",
    "untyped",
)


def _run_validation(
    args: argparse.Namespace, paths: DatasetPaths, log: logging.Logger, started: float
) -> int:
    """The validation commands; only validate-spark and validate-prefix start Spark."""
    if args.command == "validate":
        from fincrime.queue_settings import load_settings
        from fincrime.scenarios import load_rules
        from fincrime.validation import validate

        written = validate(
            paths,
            args.part,
            load_rules(args.config),
            load_settings(args.settings),
            reps=args.reps,
        )
        for part, path in written.items():
            log.info("%s written to %s", part, path)
    elif args.command == "validate-spark":
        from fincrime.spark import get_spark
        from fincrime.validation_spark import validation_facts

        document = validation_facts(get_spark(), paths)
        log.info("facts written (%s)", document["timings_s"])
    elif args.command == "validate-prefix":
        from fincrime.scenarios import load_rules
        from fincrime.spark import get_spark
        from fincrime.validation_spark import prefix_check

        document = prefix_check(
            get_spark(), paths, load_rules(args.config), args.cut, rates=args.rates
        )
        log.info(
            "prefix %s: %d of %d values differ",
            document["cut"],
            document["values_different"],
            document["values_compared"],
        )
    elif args.command == "validate-runs":
        from fincrime.validation_runs import validate_runs

        validate_runs(
            paths,
            args.what,
            seeds=args.seeds,
            control_seeds=args.control_seeds,
            hp_draws=args.hp_draws,
        )
    elif args.command == "validate-transfer":
        from fincrime.validation import transfer

        document = transfer(paths, DatasetPaths(args.data_dir, args.model_from))
        log.info("transfer written (%s rows scored)", document["rows"])
    elif args.command == "untyped":
        from fincrime.untyped import evaluate_untyped

        document = evaluate_untyped(paths, threads=args.threads)
        log.info("untyped detectors: adopted %s", document["adopted"] or "none")
    log.info("%s %s done in %.1f s", args.command, args.dataset, time.perf_counter() - started)
    return 0


def _run_stream(
    args: argparse.Namespace, paths: DatasetPaths, log: logging.Logger, started: float
) -> int:
    """The streaming commands; only stream-prepare needs Spark."""
    if args.command == "stream-prepare":
        from fincrime.scenarios import load_rules
        from fincrime.spark import get_spark
        from fincrime.stream_side import prepare_side_tables

        document = prepare_side_tables(get_spark(), paths, load_rules(args.config))
        log.info("side tables written to %s: %s", paths.stream_side_dir, json.dumps(document))
    elif args.command == "stream-parity":
        from fincrime.stream_parity import ParityError, run_parity

        try:
            document = run_parity(paths, args.run)
        except ParityError as error:
            log.error("%s", error)
            return 1
        log.info("parity: %s", json.dumps(document["summary"]))
    else:
        from fincrime import stream_kafka as sk

        if args.command == "stream-topics":
            bootstrap = sk.bootstrap_servers(args.bootstrap)
            transactions, alerts = sk.topic_names(paths.dataset, args.tag)
            try:
                sk.ensure_topics(
                    bootstrap,
                    {transactions: sk.TRANSACTION_PARTITIONS, alerts: sk.ALERT_PARTITIONS},
                    recreate=args.recreate,
                )
            except sk.StreamError as error:
                log.error("%s", error)
                return 1
            log.info("topics %s and %s ready", transactions, alerts)
            return 0
        low, high = sk.split_bounds(paths, args.split)
        start = args.start or low
        bootstrap = sk.bootstrap_servers(args.bootstrap)
        transactions, alerts = sk.topic_names(paths.dataset, args.tag)
        try:
            if args.command == "stream-produce":
                sk.ensure_topics(
                    bootstrap,
                    {transactions: sk.TRANSACTION_PARTITIONS, alerts: sk.ALERT_PARTITIONS},
                    recreate=args.recreate,
                )
                window = sk.Replay(start, args.end or high, args.speedup)
                result = sk.replay(paths, bootstrap, transactions, window)
                log.info("replay: %s", json.dumps(result))
                sk.write_replay(paths, result)
            else:
                from fincrime.scenarios import load_rules

                if args.reset:
                    sk.reset_run(paths, bootstrap, args.run)
                settings = sk.ScoreSettings(
                    run=args.run,
                    start=start,
                    operating_point=args.operating_point,
                    tag=args.tag,
                    batch_size=args.batch,
                    idle_timeout_s=args.idle_timeout,
                    features=not args.no_features,
                    max_messages=args.max_messages,
                    role=args.role,
                    first_message_timeout_s=args.first_message_timeout,
                )
                document = sk.Scorer(paths, bootstrap, settings, load_rules(args.config)).run()
                log.info("run %s: %s", args.run, json.dumps(document["counts"]))
                if any((paths.stream_run_dir(args.run) / "scores").glob("part-*.parquet")):
                    from fincrime.stream_report import summarise_run

                    summary = summarise_run(paths, args.run)
                    latency = summary["latency"]["produced_to_decided"]["percentiles_ms"]
                    log.info(
                        "%.0f transactions/s; produced to decided p50 %.1f ms, p99 %.1f ms",
                        summary["transactions_per_second"] or 0,
                        latency["p50"],
                        latency["p99"],
                    )
        except sk.StreamError as error:
            log.error("%s", error)
            return 1
    log.info("%s %s done in %.1f s", args.command, args.dataset, time.perf_counter() - started)
    return 0


SCREENING_COMMANDS = (
    "ofac-download",
    "ofac-ingest",
    "names-download",
    "screening-bench",
    "screen",
    "screening-report",
    "screening-pipeline",
)


def _run_screening(args: argparse.Namespace, log: logging.Logger, started: float) -> int:
    """The sanctions screening commands: none of them needs Spark."""
    from fincrime.screening_bench import BenchError

    try:
        if args.command == "ofac-download":
            from fincrime.ofac import OfacPaths, download_lists

            manifest = download_lists(OfacPaths(args.data_dir))
            for name, record in manifest["files"].items():
                log.info("%s  %s  %d bytes", record["sha256"], name, record["bytes"])
            log.info("publications: %s", json.dumps(manifest["publications"]))
        elif args.command == "ofac-ingest":
            from fincrime.ofac import OfacPaths, ingest_lists

            report = ingest_lists(OfacPaths(args.data_dir))
            log.info("entries by type: %s", json.dumps(report["entries_by_type"]))
            log.info("reconciliation: %s", json.dumps(report["reconciliation"]))
        elif args.command == "names-download":
            from fincrime.name_sources import NamePaths, build_name_tables, download_names

            paths = NamePaths(args.data_dir)
            download_names(paths, gleif_pages_per_country=args.gleif_pages, seed=args.seed)
            log.info("name tables: %s", json.dumps(build_name_tables(paths)))
        elif args.command == "screening-bench":
            from fincrime.screening_bench import BenchSettings, run_bench

            settings = BenchSettings(
                seed=args.seed, target_recall=args.target_recall, workers=args.workers
            )
            document = run_bench(args.data_dir, settings, reuse_pairs=not args.rescreen)
            chosen = document["results"]["with_attributes"]
            held = chosen["points"]["target_recall"]["held_out"]
            log.info(
                "threshold %.2f: held-out recall %.3f, %.1f population alerts per 10k; %s",
                chosen["thresholds"]["target_recall"],
                held["recall"],
                held["population_alerts_per_10k"],
                json.dumps(document["throughput"]),
            )
        elif args.command == "screen" and args.dataset:
            from fincrime.screening_gold import screen_dataset

            summary = screen_dataset(
                DatasetPaths(args.data_dir, args.dataset),
                fraction=args.fraction,
                listed_rate=args.listed_rate,
                hard_rate=args.hard_rate,
                seed=args.seed,
                workers=args.workers,
            )
            log.info("screening summary: %s", json.dumps(summary))
        elif args.command == "screen":
            from fincrime.screening_gold import screen_file

            if args.output is None:
                log.error("--names needs --output")
                return 2
            result = screen_file(args.data_dir, args.names, args.output, args.workers)
            log.info("%s", json.dumps(result))
        elif args.command == "screening-report":
            from fincrime.screening_report import render_screening_report

            written = render_screening_report(args.data_dir, args.dataset, args.docs_dir)
            log.info("wrote %d files to %s", len(written), args.docs_dir)
        elif args.command == "screening-pipeline":
            from fincrime.flow import screening_flow

            result = screening_flow(
                str(args.data_dir),
                dataset=args.dataset,
                download=not args.skip_download,
                workers=args.workers,
            )
            log.info("flow result: %s", json.dumps(result))
    except BenchError as error:
        log.error("%s", error)
        return 1
    log.info("%s done in %.1f s", args.command, time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
