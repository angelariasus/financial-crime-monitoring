"""The data pipeline as a Prefect flow: download, ingest, check, then optionally profile and
splits, and the rules engine with its evaluation.

It runs in-process like any Python function. Without ``PREFECT_API_URL`` set, Prefect records
the run in a temporary local API that it starts and stops itself, so no server is needed.
The steps write files, so their results are never cached: each run does the work again.
"""

from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from fincrime import checks, download, ingest, profiling, rules_eval, scenarios, splits
from fincrime import rules as rules_engine
from fincrime.datasets import DatasetPaths
from fincrime.spark import get_spark


class QualityCheckFailed(RuntimeError):
    """At least one hard data quality check failed."""


@task(name="download", cache_policy=NO_CACHE)
def download_task(paths: DatasetPaths) -> dict:
    return download.download_dataset(paths)


@task(name="ingest", cache_policy=NO_CACHE)
def ingest_task(paths: DatasetPaths) -> dict[str, float]:
    return ingest.ingest(get_spark(), paths)


@task(name="check", cache_policy=NO_CACHE)
def check_task(paths: DatasetPaths) -> dict:
    report = checks.run_checks(get_spark(), paths)
    report.write(paths.quality_report)
    if not report.passed:
        names = ", ".join(c.name for c in report.hard_failures)
        raise QualityCheckFailed(f"hard checks failed: {names} (see {paths.quality_report})")
    return report.to_dict()


@task(name="profile", cache_policy=NO_CACHE)
def profile_task(paths: DatasetPaths) -> dict[str, float]:
    return profiling.run_profile(get_spark(), paths)["timings_s"]


@task(name="splits", cache_policy=NO_CACHE)
def splits_task(paths: DatasetPaths, tail_policy: str, boundary: str) -> dict:
    document = splits.build_splits(get_spark(), paths, tail_policy=tail_policy, boundary=boundary)
    return document["cutoffs"]


@task(name="rules", cache_policy=NO_CACHE)
def rules_task(paths: DatasetPaths, rules_config: str) -> dict[str, float]:
    ruleset = scenarios.load_rules(Path(rules_config))
    return rules_engine.run_rules(get_spark(), paths, ruleset)["timings_s"]


@task(name="rules-eval", cache_policy=NO_CACHE)
def rules_eval_task(paths: DatasetPaths, rules_config: str) -> dict:
    ruleset = scenarios.load_rules(Path(rules_config))
    document = rules_eval.evaluate_rules(get_spark(), paths, ruleset)
    return {"chosen": document["chosen"], "timings": document["timings_s"]}


@flow(name="fincrime-ingestion")
def ingestion_flow(
    dataset: str,
    data_dir: str = "data",
    skip_download: bool = False,
    profile: bool = False,
    tail_policy: str = splits.DEFAULT_TAIL_POLICY,
    boundary: str = splits.DEFAULT_BOUNDARY,
    rules: bool = False,
    rules_config: str = str(scenarios.DEFAULT_RULES_FILE),
) -> dict:
    """Bring one dataset from Kaggle to checked silver tables; with ``profile``, also write the
    gold profile and the evaluation splits; with ``rules``, run the scenarios of
    ``rules_config`` and evaluate them (the splits must exist, from this run or an earlier one)."""
    paths = DatasetPaths(Path(data_dir), dataset)
    logger = get_run_logger()
    if not skip_download:
        download_task(paths)
    timings = ingest_task(paths)
    report = check_task(paths)
    logger.info("%s: ingested in %s; quality report at %s", dataset, timings, paths.quality_report)
    result: dict = {"timings": timings, "passed": report["passed"]}
    if profile:
        result["profile_timings"] = profile_task(paths)
        result["cutoffs"] = splits_task(paths, tail_policy, boundary)
        logger.info(
            "%s: profile at %s, splits at %s", dataset, paths.profile_dir, paths.splits_file
        )
    if rules:
        result["rules_timings"] = rules_task(paths, rules_config)
        result["rules_eval"] = rules_eval_task(paths, rules_config)
        logger.info(
            "%s: alerts at %s, evaluation at %s", dataset, paths.alerts_dir, paths.rules_dir
        )
    return result
