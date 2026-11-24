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
    pipeline = add_command(
        "pipeline",
        "download, ingest and check as one Prefect flow",
        "Run the fincrime-ingestion flow: download, ingest, check.",
    )
    pipeline.add_argument(
        "--skip-download", action="store_true", help="use the raw files already on disk"
    )
    return parser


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
    paths = DatasetPaths(args.data_dir, args.dataset)
    started = time.perf_counter()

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
    elif args.command == "pipeline":
        from fincrime.flow import QualityCheckFailed, ingestion_flow

        try:
            result = ingestion_flow(
                args.dataset, str(args.data_dir), skip_download=args.skip_download
            )
        except QualityCheckFailed as error:
            log.error("%s", error)
            return 1
        log.info("flow result: %s", json.dumps(result))
    log.info("%s %s done in %.1f s", args.command, args.dataset, time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
