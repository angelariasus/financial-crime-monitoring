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
