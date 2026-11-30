import pytest
from prefect.testing.utilities import prefect_test_harness

from fincrime import flow


@pytest.fixture(scope="module", autouse=True)
def prefect_api():
    with prefect_test_harness():
        yield


def test_flow_runs_download_ingest_and_check_in_order(monkeypatch, tmp_path):
    calls: list[str] = []
    monkeypatch.setattr(flow.download, "download_dataset", lambda paths: calls.append("download"))
    monkeypatch.setattr(
        flow.ingest, "ingest", lambda spark, paths: calls.append("ingest") or {"bronze": 0.1}
    )

    class Passing:
        passed = True
        hard_failures = ()

        def write(self, path):
            calls.append("write")

        def to_dict(self):
            return {"passed": True}

    monkeypatch.setattr(flow.checks, "run_checks", lambda spark, paths: Passing())
    monkeypatch.setattr(flow, "get_spark", lambda: None)

    result = flow.ingestion_flow("HI-Small", str(tmp_path))
    assert calls == ["download", "ingest", "write"]
    assert result == {"timings": {"bronze": 0.1}, "passed": True}

    calls.clear()
    flow.ingestion_flow("HI-Small", str(tmp_path), skip_download=True)
    assert calls == ["ingest", "write"]


def test_flow_profiles_and_splits_after_check_when_asked(monkeypatch, tmp_path):
    calls: list[str] = []
    monkeypatch.setattr(flow.ingest, "ingest", lambda spark, paths: calls.append("ingest") or {})

    class Passing:
        passed = True

        def write(self, path):
            calls.append("check")

        def to_dict(self):
            return {"passed": True}

    def profile(spark, paths):
        calls.append("profile")
        return {"timings_s": {"enrich": 1.0}}

    def build_splits(spark, paths, *, tail_policy, boundary):
        calls.append(f"splits:{tail_policy}:{boundary}")
        return {"cutoffs": {"tail_policy": tail_policy}}

    monkeypatch.setattr(flow.checks, "run_checks", lambda spark, paths: Passing())
    monkeypatch.setattr(flow.profiling, "run_profile", profile)
    monkeypatch.setattr(flow.splits, "build_splits", build_splits)
    monkeypatch.setattr(flow, "get_spark", lambda: None)

    result = flow.ingestion_flow(
        "HI-Small", str(tmp_path), skip_download=True, profile=True, tail_policy="test"
    )
    assert calls == ["ingest", "check", "profile", "splits:test:timestamp"]
    assert result["profile_timings"] == {"enrich": 1.0}
    assert result["cutoffs"] == {"tail_policy": "test"}


def test_flow_fails_when_a_hard_check_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(flow.ingest, "ingest", lambda spark, paths: {})
    monkeypatch.setattr(flow, "get_spark", lambda: None)

    class Failing:
        passed = False
        hard_failures = (type("C", (), {"name": "unique_key.transactions"})(),)

        def write(self, path):
            pass

    monkeypatch.setattr(flow.checks, "run_checks", lambda spark, paths: Failing())
    with pytest.raises(flow.QualityCheckFailed, match=r"unique_key\.transactions"):
        flow.ingestion_flow("HI-Small", str(tmp_path), skip_download=True)


def test_flow_runs_the_rules_and_their_evaluation_when_asked(monkeypatch, tmp_path):
    calls: list[str] = []
    monkeypatch.setattr(flow.ingest, "ingest", lambda spark, paths: {})

    class Passing:
        passed = True

        def write(self, path):
            calls.append("check")

        def to_dict(self):
            return {"passed": True}

    def run_rules(spark, paths, ruleset):
        calls.append(f"rules:{len(ruleset.scenarios)}")
        return {"timings_s": {"total": 1.0}}

    def evaluate_rules(spark, paths, ruleset):
        calls.append("rules-eval")
        return {"chosen": [], "timings_s": {"total": 2.0}}

    monkeypatch.setattr(flow.checks, "run_checks", lambda spark, paths: Passing())
    monkeypatch.setattr(flow.rules_engine, "run_rules", run_rules)
    monkeypatch.setattr(flow.rules_eval, "evaluate_rules", evaluate_rules)
    monkeypatch.setattr(flow, "get_spark", lambda: None)

    result = flow.ingestion_flow("HI-Small", str(tmp_path), skip_download=True, rules=True)
    assert calls == ["check", "rules:11", "rules-eval"]
    assert result["rules_timings"] == {"total": 1.0}
    assert result["rules_eval"] == {"chosen": [], "timings": {"total": 2.0}}


def test_flow_builds_features_and_trains_when_asked(monkeypatch, tmp_path):
    calls: list[str] = []
    monkeypatch.setattr(flow.ingest, "ingest", lambda spark, paths: {})

    class Passing:
        passed = True

        def write(self, path):
            calls.append("check")

        def to_dict(self):
            return {"passed": True}

    def build_features(spark, paths, ruleset):
        calls.append(f"features:{len(ruleset.scenarios)}")
        return {"timings_s": {"total": 3.0}}

    def train_model(paths, config, *, spark_factory):
        calls.append(f"train:{config.trials}")
        return {"run": "r1", "threshold": {"value": 0.5}}

    monkeypatch.setattr(flow.checks, "run_checks", lambda spark, paths: Passing())
    monkeypatch.setattr(flow.features, "build_features", build_features)
    monkeypatch.setattr(flow.model, "train_model", train_model)
    monkeypatch.setattr(flow, "get_spark", lambda: None)

    result = flow.ingestion_flow(
        "HI-Small", str(tmp_path), skip_download=True, train=True, trials=3
    )
    assert calls == ["check", "features:11", "train:3"]
    assert result["feature_timings"] == {"total": 3.0}
    assert result["model"] == {"run": "r1", "threshold": 0.5}


def test_flow_builds_cases_and_the_queue_when_asked(monkeypatch, tmp_path):
    calls: list[str] = []
    monkeypatch.setattr(flow.ingest, "ingest", lambda spark, paths: {})

    class Passing:
        passed = True

        def write(self, path):
            calls.append("check")

        def to_dict(self):
            return {"passed": True}

    def run_cases(spark, paths, ruleset, settings):
        calls.append(f"cases:{settings.queue_strategy}")
        return {"splits": {"validation": {"cases": 7}}}

    def run_prioritisation(paths, settings, ruleset):
        calls.append(f"prioritise:{len(settings.strategies)}")
        return {"run": "q1", "queue": {"validation": {"cases": 7}}}

    monkeypatch.setattr(flow.checks, "run_checks", lambda spark, paths: Passing())
    monkeypatch.setattr(flow.cases, "run_cases", run_cases)
    monkeypatch.setattr(flow.prioritisation, "run_prioritisation", run_prioritisation)
    monkeypatch.setattr(flow, "get_spark", lambda: None)

    result = flow.ingestion_flow("HI-Small", str(tmp_path), skip_download=True, prioritise=True)
    assert calls == ["check", "cases:combined_screening", "prioritise:6"]
    assert result["cases"] == {"validation": 7}
    assert result["prioritisation"]["run"] == "q1"


def test_gnn_flow_trains_then_stacks(monkeypatch, tmp_path):
    import sys
    import types

    calls: list[str] = []

    def train_gnn(paths, config, *, run_name):
        calls.append(f"train:{run_name}")
        return {"run": "pna-x", "threshold": {"value": 1.5}}

    def stack_gnn(paths, run):
        calls.append(f"stack:{run}")
        return {"run": run, "threshold": {"value": 0.7}}

    fake = types.SimpleNamespace(GNNConfig=lambda: None, train_gnn=train_gnn, stack_gnn=stack_gnn)
    monkeypatch.setitem(sys.modules, "fincrime.gnn_model", fake)
    result = flow.gnn_flow("HI-Small", str(tmp_path), run_name="r")
    assert calls == ["train:r", "stack:pna-x"]
    assert result == {
        "gnn": {"run": "pna-x", "threshold": 1.5},
        "stack": {"run": "pna-x", "threshold": 0.7},
    }
    calls.clear()
    flow.gnn_flow("HI-Small", str(tmp_path), stack=False)
    assert calls == ["train:None"]


def test_screening_flow_downloads_builds_the_bench_and_screens(monkeypatch, tmp_path):
    from fincrime import name_sources, ofac, screening_bench, screening_gold

    calls: list[str] = []
    monkeypatch.setattr(
        ofac, "download_lists", lambda paths: calls.append("ofac-download") or {"publications": {}}
    )
    monkeypatch.setattr(
        ofac, "ingest_lists", lambda paths: calls.append("ofac-ingest") or {"entries_by_type": {}}
    )
    monkeypatch.setattr(name_sources, "download_names", lambda paths: calls.append("names"))
    monkeypatch.setattr(name_sources, "build_name_tables", lambda paths: {"companies": 1})
    point = {"held_out": {"recall": 0.9}}
    document = {
        "results": {
            "with_attributes": {
                "thresholds": {"target_recall": 0.8},
                "points": {"target_recall": point},
            }
        },
        "throughput": {"queries_per_second": 100.0},
    }

    def bench(data_dir, settings):
        calls.append(f"bench:{settings.workers}")
        return document

    monkeypatch.setattr(screening_bench, "run_bench", bench)

    def screen(paths, workers):
        calls.append(f"screen:{paths.dataset}")
        return {"entities_screened": 5, "alerts": 1}

    monkeypatch.setattr(screening_gold, "screen_dataset", screen)
    result = flow.screening_flow(str(tmp_path), dataset="HI-Small", workers=2)
    assert calls == ["ofac-download", "ofac-ingest", "names", "bench:2", "screen:HI-Small"]
    assert result["bench"] == {
        "threshold": 0.8,
        "held_out_recall": 0.9,
        "queries_per_second": 100.0,
    }
    assert result["screen"] == {"screened": 5, "alerts": 1}

    calls.clear()
    flow.screening_flow(str(tmp_path), download=False)
    assert calls == ["ofac-ingest", "bench:1"]


def test_investigation_flow_exports_each_graph_then_bundles_and_reports(monkeypatch, tmp_path):
    from fincrime import bundle_build, graph_export, investigation_report

    calls: list[str] = []
    monkeypatch.setattr(
        graph_export,
        "export_graph",
        lambda paths: calls.append(f"export {paths.dataset}") or {"counts": {}, "timings_s": {}},
    )
    monkeypatch.setattr(
        bundle_build,
        "build_bundle",
        lambda data_dir, datasets, out, docs: calls.append("bundle") or {"totals": {"cases": 6}},
    )
    monkeypatch.setattr(
        investigation_report,
        "render_investigation_report",
        lambda data_dir, datasets, docs, bundle: calls.append("report") or [docs / "x.md"],
    )
    result = flow.investigation_flow(["HI-Small", "HI-Medium"], str(tmp_path))
    assert calls == ["export HI-Small", "export HI-Medium", "bundle", "report"]
    assert result["bundle"] == {"cases": 6}
