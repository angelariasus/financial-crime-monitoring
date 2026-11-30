"""The investigation service through FastAPI's TestClient: the bundle backend on made-up
data, the errors, and the scoring endpoint against the batch scores of made-up features."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from fincrime.desk.bundle import BundleBackend
from fincrime.service import create_app

from .test_bundle import built  # noqa: F401  (the module's bundle fixture)


@pytest.fixture(scope="module")
def client(built):  # noqa: F811
    _, _, out, _ = built
    return TestClient(create_app(BundleBackend(out, "HI-Small")))


def test_health_and_the_openapi_document(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["mode"] == "bundle" and health["scorer"] is None
    schema = client.get("/openapi.json").json()
    for path in (
        "/queue",
        "/cases/{case_id}",
        "/cases/{case_id}/subgraph",
        "/cases/{case_id}/fan",
        "/accounts/{key}",
        "/accounts/{key}/subgraph",
        "/investigate/paths",
        "/investigate/cycles",
        "/investigate/shared-counterparties",
        "/score",
        "/score/batch",
    ):
        assert path in schema["paths"], path


def test_the_queue_and_a_case(client):
    queue = client.get("/queue", params={"split": "test", "capacity_only": False}).json()
    assert [c["rank"] for c in queue["cases"]] == [1, 2, 3] and queue["cases_per_day"] == 2
    days = client.get("/queue/days", params={"split": "test"}).json()
    assert days[0]["within_capacity"] == 2
    first = queue["cases"][0]
    case = client.get(f"/cases/{first['case_id']}").json()
    assert case["case"]["typologies"] == ["CYCLE"]
    assert {r["kind"] for r in case["case"]["reasons"]} == {"priority", "model"}
    assert all(t["time"] for t in case["transfers"])
    sub = client.get(f"/cases/{first['case_id']}/subgraph").json()
    assert any(n["focus"] for n in sub["subgraph"]["nodes"])
    fan = client.get(f"/cases/{queue['cases'][1]['case_id']}/fan").json()
    assert fan["fan_out"] == 3


def test_accounts_and_the_investigation_queries(client):
    case = client.get("/queue", params={"split": "test"}).json()["cases"][0]
    detail = client.get(f"/cases/{case['case_id']}").json()
    subject = case["account_key"]
    window = {
        "start": detail["case"]["window_start_time"],
        "end": detail["case"]["window_end_time"],
    }
    assert client.get(f"/accounts/{subject}").json()["account"]["key"] == subject
    assert client.get("/accounts", params={"prefix": subject[:6]}).json()[0]["key"] == subject
    sub = client.get(f"/accounts/{subject}/subgraph", params={"hops": 2, **window}).json()
    assert sub["edges"] and not sub["truncated"]
    # Without a window, the day of the account's latest transfer.
    assert client.get(f"/accounts/{subject}/subgraph").status_code == 200
    cycles = client.get("/investigate/cycles", params={"key": subject, "hops": 3, **window}).json()
    assert any(len(p) == 3 for p in cycles["paths"])
    target = cycles["paths"][0][0]["target"]
    paths = client.get(
        "/investigate/paths", params={"source": subject, "target": target, **window}
    ).json()
    assert paths["paths"][0][0]["target"] == target
    shared = client.get("/investigate/shared-counterparties", params={"key": subject, **window})
    assert shared.status_code == 200
    assert client.get("/alerts/stream").json() == []


def test_errors_are_reported_with_their_status(client):
    assert client.get("/cases/nope").status_code == 404
    assert client.get("/accounts/nope").status_code == 404
    assert client.get("/queue", params={"split": "train"}).status_code == 422
    assert client.get("/accounts", params={"prefix": "A"}).status_code == 422
    window = {"start": "2030-01-04T00:00", "end": "2030-01-03T00:00"}
    case = client.get("/queue", params={"split": "test"}).json()["cases"][0]
    bad = client.get(f"/accounts/{case['account_key']}/subgraph", params=window)
    assert bad.status_code == 422
    long = {"start": "2030-01-01", "end": "2030-03-01"}
    assert client.get(f"/accounts/{case['account_key']}/subgraph", params=long).status_code == 422
    # No scorer behind this service, and invalid transfers are refused before scoring.
    transfer = made_up_transfer("x1", "2030-01-04T10:00")
    assert client.post("/score", json=transfer).status_code == 503
    assert client.post("/score", json={**transfer, "amount_paid": "-1"}).status_code == 422
    assert (
        client.post("/score", json={**transfer, "timestamp": "2030-01-04T10:00:30"}).status_code
        == 422
    )
    assert client.post("/score", json={**transfer, "extra": 1}).status_code == 422


def test_a_graph_failure_is_a_503(built):  # noqa: F811
    from fincrime.graph_store import GraphStoreError

    _, _, out, _ = built
    backend = BundleBackend(out, "HI-Small")

    def broken(*args, **kwargs):
        raise GraphStoreError("Neo4j is unreachable")

    backend.case = broken
    response = TestClient(create_app(backend)).get("/cases/anything")
    assert response.status_code == 503 and "unreachable" in response.json()["detail"]


def made_up_transfer(tid: str, when: str, sender: str = "70:10000A010") -> dict:
    bank, account = sender.split(":")
    return {
        "transaction_id": tid,
        "timestamp": when,
        "sender_bank_id": int(bank),
        "sender_account": account,
        "receiver_bank_id": 4321,
        "receiver_account": "10000A040",
        "amount_paid": "100.00",
        "payment_currency": "US Dollar",
        "amount_received": "100.00",
        "receiving_currency": "US Dollar",
        "payment_format": "ACH",
    }


# Scoring parity: the service against the batch features ---------------------------------------


class _NoGraph:
    """A backend for a service that only scores."""

    mode = "scoring"
    dataset = "HI-Small"

    def health(self):
        return {}

    def summary(self):
        return {}


@pytest.fixture(scope="module")
def scoring(spark, tmp_path_factory):
    """Made-up features (Spark), a small LightGBM as the champion, a scorer warmed up to the
    start of the test split."""
    import lightgbm as lgb

    from fincrime import features, stream_side
    from fincrime.service_scoring import OnlineScorer
    from fincrime.stream_state import FeatureSpec

    from .test_features import CUTOFFS, lake, made_up_rows, made_up_rules

    ruleset = made_up_rules()
    paths = lake(spark, tmp_path_factory.mktemp("scoring") / "data", made_up_rows(), labelled=True)
    features.build_features(spark, paths, ruleset)
    stream_side.prepare_side_tables(spark, paths, ruleset)
    table = pq.read_table(paths.features_table)
    spec = FeatureSpec.read(paths.features_file)
    names = list(spec.names)[:40]
    X = np.column_stack(
        [table.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names]
    )
    y = np.random.default_rng(1).random(len(X)) < 0.3
    booster = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_leaves": 7, "min_data_in_leaf": 5},
        lgb.Dataset(X, label=y, feature_name=names),
        num_boost_round=8,
    )
    run = "tiny"
    (paths.model_files_dir / run).mkdir(parents=True, exist_ok=True)
    booster.save_model(str(paths.model_files_dir / run / "model.txt"))
    batch = dict(zip(table.column("transaction_id").to_pylist(), booster.predict(X), strict=True))
    threshold = float(np.quantile(list(batch.values()), 0.8))
    paths.model_run_dir(run).mkdir(parents=True, exist_ok=True)
    (paths.model_run_dir(run) / "metrics.json").write_text(
        json.dumps({"operating_points": {"main": [{"name": "budget_100", "threshold": threshold}]}})
    )
    paths.latest_model_file.write_text(json.dumps({"run": run}))
    scorer = OnlineScorer(paths, ruleset, CUTOFFS.test_start)
    return paths, scorer, batch, threshold, CUTOFFS


def _range(paths, low, high):
    from fincrime.stream_side import silver_batches, transfers_of

    out = []
    for chunk in silver_batches(paths, low, high):
        out += transfers_of(chunk)
    return out


def test_the_scoring_endpoint_matches_the_batch_scores(scoring):
    paths, scorer, batch, threshold, cutoffs = scoring
    client = TestClient(create_app(_NoGraph(), scorer))
    transfers = _range(paths, cutoffs.test_start, cutoffs.tail_end)
    payload = [t._asdict() for t in transfers]
    assert client.post("/score", json=payload[0]).status_code == 503  # not built yet
    scorer.warm_up()
    assert client.get("/health").json()["scorer"]["state"] == "ready"
    results = [client.post("/score", json=p).json() for p in payload[:5]]
    response = client.post("/score/batch", params={"explain": 3}, json={"transfers": payload[5:]})
    assert response.status_code == 200
    results += response.json()["results"]
    assert [r["transaction_id"] for r in results] == [t.transaction_id for t in transfers]
    api = np.asarray([r["score"] for r in results])
    reference = np.asarray([batch[r["transaction_id"]] for r in results])
    assert np.max(np.abs(api - reference)) < 1e-6
    assert [r["decisions"]["budget_100"] for r in results] == list(reference >= threshold)
    assert all(r["alert"] == (r["score"] >= threshold or bool(r["rule_hits"])) for r in results)
    explained = [r for r in results[5:] if r["contributions"]]
    assert explained and all(c["contribution"] > 0 for r in explained for c in r["contributions"])
    # The state moved on: an earlier transfer, or one scored already, is refused.
    late = {**payload[0], "transaction_id": "late-one"}
    assert client.post("/score", json=late).status_code == 409
    assert client.post("/score", json=payload[-1]).status_code == 409
    assert client.get("/health").json()["scorer"]["counts"]["scored"] == len(results)


def test_the_parity_document_of_a_service(scoring, monkeypatch):
    """``api_parity`` against the service in process: every score equal, no decision moved."""
    from fincrime import service_bench
    from fincrime.service_scoring import OnlineScorer

    from .test_features import made_up_rules

    paths, _, batch, _, cutoffs = scoring
    scorer = OnlineScorer(paths, made_up_rules(), cutoffs.test_start)
    scorer.warm_up()
    app = create_app(_NoGraph(), scorer)
    scores_dir = paths.model_run_dir("tiny") / "scores"
    scores_dir.mkdir(exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "transaction_id": list(batch),
                "score_main": pa.array(list(batch.values()), pa.float32()),
            }
        ),
        scores_dir / "all.parquet",
    )
    monkeypatch.setattr(service_bench, "_client", lambda url, timeout_s: _Closing(TestClient(app)))
    document = service_bench.api_parity(paths, "http://test", single=3, batch=4)
    assert document["transfers"] == document["with_batch_score"] > 3
    assert document["decision_flips"] == {"budget_100": 0}
    assert document["score_max_abs_diff"] < 1e-6
    assert document["single"]["requests"] == 3 and document["batch"]["requests"] > 0
    assert json.loads((paths.service_dir / "parity.json").read_text())["split"] == "test"
    # A service whose scorer has scored already is refused: its state is not the batch's.
    with pytest.raises(service_bench.ServiceBenchError, match="restart"):
        service_bench.api_parity(paths, "http://test")


class _Closing:
    def __init__(self, client):
        self.client = client

    def __enter__(self):
        return self.client

    def __exit__(self, *_):
        return False
