"""The data pipeline as a Prefect flow: download, ingest, check, then optionally profile and
splits, the rules engine with its evaluation, the transaction model (features, then
training), and the alert cases with their prioritised queue.

It runs in-process like any Python function. Without ``PREFECT_API_URL`` set, Prefect records
the run in a temporary local API that it starts and stops itself, so no server is needed.
The steps write files, so their results are never cached: each run does the work again.

``gnn_flow`` is a second flow for the graph neural network challenger: it trains the GNN and
stacks its score into LightGBM. It needs PyTorch, not Spark, and runs in the gnn image
(``fincrime gnn-pipeline``); the features and the LightGBM champion must exist.

``screening_flow`` is the sanctions screening (``fincrime screening-pipeline``): the OFAC lists
and the open name sources, the test bench with its tuning and held-out evaluation, and the
screening of a dataset's entities under synthetic names. It needs neither Spark nor PyTorch.

``validation_flow`` is the independent validation (``fincrime validation-pipeline``): the Spark
facts and the prefix check of the features, the retrainings around the champion, the parts of
``fincrime validate``, the transfer of a champion to another dataset and the report.
``investigation_flow`` builds the investigation layer's files (``fincrime
investigation-pipeline``): the graph's bulk import files of each dataset, the desk's bundle and
the write-up. It needs neither Spark nor a database.
"""

import importlib
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from fincrime import (
    cases,
    checks,
    download,
    features,
    ingest,
    model,
    prioritisation,
    profiling,
    queue_settings,
    rules_eval,
    scenarios,
    splits,
)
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


@task(name="features", cache_policy=NO_CACHE)
def features_task(paths: DatasetPaths, rules_config: str) -> dict[str, float]:
    ruleset = scenarios.load_rules(Path(rules_config))
    return features.build_features(get_spark(), paths, ruleset)["timings_s"]


@task(name="train", cache_policy=NO_CACHE)
def train_task(paths: DatasetPaths, trials: int) -> dict:
    document = model.train_model(paths, model.TrainConfig(trials=trials), spark_factory=get_spark)
    return {"run": document["run"], "threshold": document["threshold"]["value"]}


@task(name="cases", cache_policy=NO_CACHE)
def cases_task(paths: DatasetPaths, rules_config: str, settings_file: str) -> dict:
    ruleset = scenarios.load_rules(Path(rules_config))
    settings = queue_settings.load_settings(Path(settings_file))
    summary = cases.run_cases(get_spark(), paths, ruleset, settings)
    return {split: values["cases"] for split, values in summary["splits"].items()}


@task(name="prioritise", cache_policy=NO_CACHE)
def prioritise_task(paths: DatasetPaths, rules_config: str, settings_file: str) -> dict:
    ruleset = scenarios.load_rules(Path(rules_config))
    settings = queue_settings.load_settings(Path(settings_file))
    document = prioritisation.run_prioritisation(paths, settings, ruleset)
    return {"run": document["run"], "queue": document["queue"]}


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
    train: bool = False,
    trials: int = 20,
    prioritise: bool = False,
    settings: str = str(queue_settings.DEFAULT_SETTINGS_FILE),
) -> dict:
    """Bring one dataset from Kaggle to checked silver tables; with ``profile``, also write the
    gold profile and the evaluation splits; with ``rules``, run the scenarios of
    ``rules_config`` and evaluate them (the splits must exist, from this run or an earlier one);
    with ``train``, compute the model's features and train it (the profile, the splits and,
    for the comparison, the rules evaluation must exist); with ``prioritise``, build the alert
    cases and the prioritised queue of ``settings`` (the rules and the model must exist)."""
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
    if train:
        result["feature_timings"] = features_task(paths, rules_config)
        result["model"] = train_task(paths, trials)
        logger.info("%s: model run %s at %s", dataset, result["model"]["run"], paths.model_dir)
    if prioritise:
        result["cases"] = cases_task(paths, rules_config, settings)
        result["prioritisation"] = prioritise_task(paths, rules_config, settings)
        logger.info(
            "%s: queue run %s at %s",
            dataset,
            result["prioritisation"]["run"],
            paths.prioritisation_dir,
        )
    return result


def _gnn_model():
    """``fincrime.gnn_model``, imported on demand: the flow module itself needs no PyTorch."""
    return importlib.import_module("fincrime.gnn_model")


@task(name="gnn-train", cache_policy=NO_CACHE)
def gnn_train_task(paths: DatasetPaths, run_name: str | None) -> dict:
    gnn_model = _gnn_model()
    document = gnn_model.train_gnn(paths, gnn_model.GNNConfig(), run_name=run_name)
    return {"run": document["run"], "threshold": document["threshold"]["value"]}


@task(name="gnn-stack", cache_policy=NO_CACHE)
def gnn_stack_task(paths: DatasetPaths, run: str) -> dict:
    document = _gnn_model().stack_gnn(paths, run)
    return {"run": document["run"], "threshold": document["threshold"]["value"]}


@flow(name="fincrime-gnn")
def gnn_flow(
    dataset: str, data_dir: str = "data", run_name: str | None = None, stack: bool = True
) -> dict:
    """Train the GNN challenger with the default settings (resuming ``run_name`` if it was
    interrupted) and, with ``stack``, stack its score into LightGBM."""
    paths = DatasetPaths(Path(data_dir), dataset)
    logger = get_run_logger()
    result = {"gnn": gnn_train_task(paths, run_name)}
    logger.info("%s: GNN run %s", dataset, result["gnn"]["run"])
    if stack:
        result["stack"] = gnn_stack_task(paths, result["gnn"]["run"])
    return result


@task(name="ofac-download", cache_policy=NO_CACHE)
def ofac_download_task(data_dir: Path) -> dict:
    from fincrime import ofac

    return ofac.download_lists(ofac.OfacPaths(data_dir))["publications"]


@task(name="ofac-ingest", cache_policy=NO_CACHE)
def ofac_ingest_task(data_dir: Path) -> dict:
    from fincrime import ofac

    return ofac.ingest_lists(ofac.OfacPaths(data_dir))["entries_by_type"]


@task(name="names-download", cache_policy=NO_CACHE)
def names_download_task(data_dir: Path) -> dict:
    from fincrime import name_sources

    paths = name_sources.NamePaths(data_dir)
    name_sources.download_names(paths)
    return name_sources.build_name_tables(paths)


@task(name="screening-bench", cache_policy=NO_CACHE)
def screening_bench_task(data_dir: Path, workers: int) -> dict:
    from fincrime import screening_bench

    document = screening_bench.run_bench(data_dir, screening_bench.BenchSettings(workers=workers))
    chosen = document["results"]["with_attributes"]
    return {
        "threshold": chosen["thresholds"]["target_recall"],
        "held_out_recall": chosen["points"]["target_recall"]["held_out"]["recall"],
        "queries_per_second": document["throughput"]["queries_per_second"],
    }


@task(name="screen", cache_policy=NO_CACHE)
def screen_task(paths: DatasetPaths, workers: int) -> dict:
    from fincrime import screening_gold

    summary = screening_gold.screen_dataset(paths, workers=workers)
    return {"screened": summary["entities_screened"], "alerts": summary["alerts"]}


@flow(name="fincrime-screening")
def screening_flow(
    data_dir: str = "data", dataset: str | None = None, download: bool = True, workers: int = 1
) -> dict:
    """Sanctions screening: download and ingest the OFAC lists and the open name sources (unless
    ``download`` is off and they are on disk), build the bench, tune and evaluate, and with
    ``dataset`` screen its entities under synthetic names into gold/screening."""
    root = Path(data_dir)
    logger = get_run_logger()
    result: dict = {}
    if download:
        result["publications"] = ofac_download_task(root)
    result["entries"] = ofac_ingest_task(root)
    if download:
        result["names"] = names_download_task(root)
    result["bench"] = screening_bench_task(root, workers)
    logger.info("screening bench: %s", result["bench"])
    if dataset:
        result["screen"] = screen_task(DatasetPaths(root, dataset), workers)
    return result


# The independent validation ---------------------------------------------------------------------


@task(name="validate-spark", cache_policy=NO_CACHE)
def validate_spark_task(paths: DatasetPaths) -> dict:
    from fincrime import validation_spark

    return validation_spark.validation_facts(get_spark(), paths)["timings_s"]


@task(name="validate-prefix", cache_policy=NO_CACHE)
def validate_prefix_task(paths: DatasetPaths, rules_config: str, cut: str, rates: str) -> dict:
    from datetime import datetime

    from fincrime import validation_spark

    document = validation_spark.prefix_check(
        get_spark(),
        paths,
        scenarios.load_rules(Path(rules_config)),
        datetime.fromisoformat(cut),
        rates=rates,
    )
    return {k: document[k] for k in ("cut", "rates", "values_compared", "values_different")}


@task(name="validate-runs", cache_policy=NO_CACHE)
def validate_runs_task(paths: DatasetPaths, kinds: list[str]) -> list[str]:
    from fincrime import validation_runs

    return list(validation_runs.validate_runs(paths, kinds))


@task(name="validate-transfer", cache_policy=NO_CACHE)
def validate_transfer_task(paths: DatasetPaths, source: DatasetPaths) -> dict:
    from fincrime import validation

    document = validation.transfer(paths, source)
    return {"rows": document["rows"], "prevalence": document["prevalence"]}


@task(name="validate", cache_policy=NO_CACHE)
def validate_task(paths: DatasetPaths, rules_config: str, settings_file: str) -> list[str]:
    from fincrime import validation

    written = validation.validate(
        paths,
        validation.PARTS,
        scenarios.load_rules(Path(rules_config)),
        queue_settings.load_settings(Path(settings_file)),
    )
    return sorted(written)


@flow(name="fincrime-validation")
def validation_flow(
    datasets: list[str],
    data_dir: str = "data",
    *,
    transfer: list[str] | None = None,
    model_from: str | None = None,
    prefix_cuts: dict[str, str] | None = None,
    run_kinds: list[str] | None = None,
    rules_config: str = "config/scenarios.yaml",
    settings: str = "config/prioritisation.yaml",
    docs_dir: str | None = None,
) -> dict:
    """The independent validation of ``datasets`` (which went through the whole pipeline): the
    Spark facts, the prefix check at each dataset's cut (with the full data's rates and with
    rates recomputed on the cut data), the retrainings, the transfer of ``model_from``'s
    champion to each dataset of ``transfer``, the validation parts and, with ``docs_dir``, the
    report. Every step skips or overwrites what an earlier run wrote, so a rerun resumes."""
    from fincrime import validation_runs

    root = Path(data_dir)
    logger = get_run_logger()
    result: dict = {}
    for dataset in datasets:
        paths = DatasetPaths(root, dataset)
        entry: dict = {"facts": validate_spark_task(paths)}
        cut = (prefix_cuts or {}).get(dataset)
        if cut:
            entry["prefix"] = [
                validate_prefix_task(paths, rules_config, cut, rates)
                for rates in ("full", "prefix")
            ]
        entry["runs"] = validate_runs_task(paths, run_kinds or list(validation_runs.RUN_KINDS))
        entry["parts"] = validate_task(paths, rules_config, settings)
        logger.info("%s: validated", dataset)
        result[dataset] = entry
    for dataset in transfer or []:
        if model_from:
            result[f"{dataset}<-{model_from}"] = validate_transfer_task(
                DatasetPaths(root, dataset), DatasetPaths(root, model_from)
            )
    if docs_dir:
        from fincrime.validation_report import render_validation_report

        names = [*datasets, *(transfer or [])]
        result["report"] = [str(p) for p in render_validation_report(root, names, Path(docs_dir))]
    return result


@task(name="graph-export", cache_policy=NO_CACHE)
def graph_export_task(paths: DatasetPaths) -> dict:
    from fincrime import graph_export

    document = graph_export.export_graph(paths)
    return {"counts": document["counts"], "timings_s": document["timings_s"]}


@task(name="desk-bundle", cache_policy=NO_CACHE)
def desk_bundle_task(data_dir: Path, datasets: list[str], bundle_dir: Path, docs_dir: Path) -> dict:
    from fincrime import bundle_build

    return bundle_build.build_bundle(data_dir, datasets, bundle_dir, docs_dir)["totals"]


@task(name="investigation-report", cache_policy=NO_CACHE)
def investigation_report_task(
    data_dir: Path, datasets: list[str], docs_dir: Path, bundle_dir: Path
) -> list[str]:
    from fincrime import investigation_report

    written = investigation_report.render_investigation_report(
        data_dir, datasets, docs_dir, bundle_dir
    )
    return [str(p) for p in written]


@flow(name="fincrime-investigation")
def investigation_flow(
    datasets: list[str],
    data_dir: str = "data",
    *,
    bundle_dir: str = "app/bundle",
    docs_dir: str = "docs",
) -> dict:
    """The investigation layer's files from the lake: each dataset's bulk import files for the
    graph, the desk's bundle and the write-up. The bulk import itself runs in the Neo4j image
    (the ``neo4j-import`` compose service), between the export and the write-up's numbers."""
    root = Path(data_dir)
    logger = get_run_logger()
    result: dict = {"graph": {}}
    for dataset in datasets:
        result["graph"][dataset] = graph_export_task(DatasetPaths(root, dataset))
        logger.info("%s: graph files written", dataset)
    result["bundle"] = desk_bundle_task(root, datasets, Path(bundle_dir), Path(docs_dir))
    result["report"] = investigation_report_task(root, datasets, Path(docs_dir), Path(bundle_dir))
    return result
