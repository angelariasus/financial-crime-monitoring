"""Command-line entry point: ``fincrime <command> [options]``."""

import argparse
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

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
        " splits.",
    )
    pipeline.add_argument(
        "--skip-download", action="store_true", help="use the raw files already on disk"
    )
    pipeline.add_argument(
        "--profile", action="store_true", help="also run profile and splits after check"
    )
    _add_split_options(pipeline)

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


# The options of fincrime.splits, repeated here so that building the parser imports no Spark
# (a test keeps the two in step).
TAIL_POLICIES = ("separate", "test", "drop")
BOUNDARIES = ("timestamp", "day")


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
    if args.command == "report":
        from fincrime.report import render_report

        written = render_report(args.data_dir, args.dataset, args.docs_dir)
        log.info("wrote %d files to %s", len(written), args.docs_dir)
        log.info("report done in %.1f s", time.perf_counter() - started)
        return 0
    paths = DatasetPaths(args.data_dir, args.dataset)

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
            )
        except QualityCheckFailed as error:
            log.error("%s", error)
            return 1
        log.info("flow result: %s", json.dumps(result))
    log.info("%s %s done in %.1f s", args.command, args.dataset, time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
