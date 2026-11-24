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
