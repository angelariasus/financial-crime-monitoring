"""Measurements of a running investigation service: scoring parity and endpoint latencies.

* ``fincrime api-parity`` replays a split's silver transfers, in event-time order and without
  their label, to a service whose scorer was built up to the split's start
  (``fincrime serve --score-from <split>``): the first ones one request each (the latency of
  ``POST /score``), the rest in batches (``POST /score/batch``). It compares every score with
  the champion's batch score of the same transaction (``gold/model/<run>/scores``), counts the
  operating-point decisions that differ and writes ``gold/service/parity.json``.
* ``fincrime api-bench`` times the read endpoints (queue, case, account, the investigation
  queries) on cases of the queue and writes ``gold/service/bench.json``.

Both talk to the service over HTTP only, as a client would.
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as pds

from fincrime.datasets import DatasetPaths
from fincrime.stream_kafka import split_bounds
from fincrime.stream_side import silver_batches, transfers_of

log = logging.getLogger(__name__)


class ServiceBenchError(RuntimeError):
    """The service is not in the state the measurement needs."""


def percentiles(values_ms: Sequence[float]) -> dict[str, float | None]:
    if not values_ms:
        return {"count": 0}
    a = np.asarray(values_ms, dtype=np.float64)
    out: dict[str, Any] = {"count": len(a), "mean": round(float(a.mean()), 2)}
    for q in (50, 90, 95, 99, 99.9):
        out[f"p{q:g}"] = round(float(np.percentile(a, q)), 2)
    out["max"] = round(float(a.max()), 2)
    return out


def _client(url: str, timeout_s: float):
    import httpx

    return httpx.Client(base_url=url.rstrip("/"), timeout=timeout_s)


def wait_ready(url: str, *, timeout_s: float = 7200.0, poll_s: float = 10.0) -> dict[str, Any]:
    """Wait until the service's scorer is ready; its health document."""
    import httpx

    deadline = time.monotonic() + timeout_s
    with _client(url, 30.0) as client:
        while True:
            try:
                health = client.get("/health").json()
                scorer = health.get("scorer") or {}
                if scorer.get("state") == "ready":
                    return health
                if scorer.get("state") == "failed":
                    raise ServiceBenchError(f"the scorer failed: {scorer.get('error')}")
            except httpx.HTTPError as error:
                log.info("service not up yet (%s)", error)
            if time.monotonic() > deadline:
                raise ServiceBenchError("the scorer did not become ready in time")
            time.sleep(poll_s)


def _batch_scores(paths: DatasetPaths) -> tuple[Any, dict[str, float], str]:
    """The champion's batch scores (a pyarrow table), its thresholds and its run."""
    run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
    table = pds.dataset(paths.model_run_dir(run) / "scores", format="parquet").to_table(
        columns=["transaction_id", "score_main"]
    )
    metrics = json.loads((paths.model_run_dir(run) / "metrics.json").read_text("utf-8"))
    thresholds = {p["name"]: float(p["threshold"]) for p in metrics["operating_points"]["main"]}
    return table, thresholds, run


def api_parity(
    paths: DatasetPaths,
    url: str,
    *,
    split: str = "test",
    single: int = 2_000,
    batch: int = 1_000,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score a split through the service and compare with the batch scores."""
    health = wait_ready(url)
    scorer = health["scorer"]
    low, high = split_bounds(paths, split)
    if datetime.fromisoformat(scorer["start"]) != low:
        raise ServiceBenchError(
            f"the service's scorer starts at {scorer['start']}, the {split} split at"
            f" {low.isoformat()}: start it with --score-from {split}"
        )
    if scorer["counts"]["scored"]:
        raise ServiceBenchError("the service has scored transfers already: restart it")
    batch_scores, thresholds, run = _batch_scores(paths)
    ids: list[str] = []
    api: list[float] = []
    single_ms: list[float] = []
    batch_ms: list[float] = []
    alerts = 0
    started = time.perf_counter()
    pending: list[dict[str, Any]] = []

    def send_batch(client: Any) -> None:
        nonlocal alerts
        t = time.perf_counter()
        response = client.post("/score/batch", json={"transfers": pending})
        batch_ms.append((time.perf_counter() - t) * 1000)
        response.raise_for_status()
        for row in response.json()["results"]:
            ids.append(row["transaction_id"])
            api.append(row["score"])
            alerts += row["alert"]
        pending.clear()

    sent = 0
    with _client(url, 300.0) as client:
        for chunk in silver_batches(paths, low, high):
            for transfer in transfers_of(chunk):
                if limit is not None and sent >= limit:
                    break
                payload = transfer._asdict()
                sent += 1
                if sent <= single:
                    t = time.perf_counter()
                    response = client.post("/score", json=payload)
                    single_ms.append((time.perf_counter() - t) * 1000)
                    response.raise_for_status()
                    row = response.json()
                    ids.append(row["transaction_id"])
                    api.append(row["score"])
                    alerts += row["alert"]
                    continue
                pending.append(payload)
                if len(pending) >= batch:
                    send_batch(client)
            if sent % 100_000 < chunk.num_rows:
                log.info("scored %d transfers through the service", sent)
        if pending:
            send_batch(client)
        final = client.get("/health").json()["scorer"]
    seconds = time.perf_counter() - started
    api_scores = np.asarray(api, dtype=np.float64)
    import pyarrow as pa
    import pyarrow.compute as pc

    at = pc.index_in(pa.array(ids, pa.string()), value_set=batch_scores["transaction_id"])
    found = at.is_valid().to_numpy(zero_copy_only=False)
    reference64 = (
        pc.take(batch_scores["score_main"], at)
        .cast(pa.float64())
        .to_numpy(zero_copy_only=False)
        .astype(np.float64)
    )
    reference = reference64.astype(np.float32)
    ours = api_scores.astype(np.float32)
    diff = np.abs(ours[found].astype(np.float64) - reference[found].astype(np.float64))
    flips = {
        name: int(np.sum((ours[found] >= t) != (reference[found] >= t)))
        for name, t in thresholds.items()
    }
    batch_rows = max(len(ids) - len(single_ms), 0)
    document = {
        "dataset": paths.dataset,
        "split": split,
        "url": url,
        "model_run": run,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "transfers": len(ids),
        "with_batch_score": int(found.sum()),
        "scores_exact_float32": int(np.sum(diff == 0)),
        "scores_exact_float64": int(np.sum(api_scores[found] == reference64[found])),
        "score_max_abs_diff": float(diff.max()) if len(diff) else None,
        "decision_flips": flips,
        "alerts": alerts,
        "single": {"requests": len(single_ms), "latency_ms": percentiles(single_ms)},
        "batch": {
            "size": batch,
            "requests": len(batch_ms),
            "latency_ms": percentiles(batch_ms),
            "transfers_per_second": round(batch_rows / (sum(batch_ms) / 1000), 1)
            if batch_ms
            else None,
        },
        "seconds": round(seconds, 1),
        "scorer": {
            "warm_up_s": scorer["timings_s"].get("warm_up_s"),
            "warm_up_transfers": scorer["counts"]["warm_up_transfers"],
            "scored": final["counts"]["scored"],
            "refused": final["counts"]["refused"],
        },
    }
    paths.service_dir.mkdir(parents=True, exist_ok=True)
    (paths.service_dir / "parity.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return document


def api_bench(
    paths: DatasetPaths, url: str, *, cases: int = 30, split: str = "test"
) -> dict[str, Any]:
    """Time the read endpoints on ``cases`` cases of the queue (each request once after a
    warm-up request per endpoint)."""
    timings: dict[str, list[float]] = {}

    def timed(client: Any, name: str, path: str, **params: Any) -> Any:
        t = time.perf_counter()
        response = client.get(path, params=params)
        timings.setdefault(name, []).append((time.perf_counter() - t) * 1000)
        response.raise_for_status()
        return response.json()

    with _client(url, 120.0) as client:
        health = client.get("/health").json()
        days = timed(client, "queue_days", "/queue/days", split=split)
        queue = []
        for day in days:
            queue += timed(client, "queue", "/queue", split=split, day=day["review_day"])["cases"]
        step = max(len(queue) // cases, 1)
        sample = queue[::step][:cases]
        # One request per endpoint first: the first query of a kind is planned by the server.
        first = sample[0]
        warm: list[tuple[str, Callable[[], Any]]] = [
            ("case", lambda: client.get(f"/cases/{first['case_id']}")),
            ("account", lambda: client.get(f"/accounts/{first['account_key']}")),
        ]
        for _, call in warm:
            call()
        for case in sample:
            detail = timed(client, "case", f"/cases/{case['case_id']}")
            key = case["account_key"]
            window = {
                "start": detail["case"]["window_start_time"],
                "end": detail["case"]["window_end_time"],
            }
            timed(client, "case_subgraph", f"/cases/{case['case_id']}/subgraph")
            timed(client, "fan", f"/cases/{case['case_id']}/fan")
            timed(client, "account", f"/accounts/{key}")
            timed(client, "search", "/accounts", prefix=key[: max(len(key) - 3, 2)])
            timed(client, "neighbourhood", f"/accounts/{key}/subgraph", hops=2, **window)
            timed(client, "cycles", "/investigate/cycles", key=key, hops=4, **window)
            timed(client, "shared", "/investigate/shared-counterparties", key=key, **window)
            others = [t for t in detail["transfers"] if t["source"] == key]
            if others:
                timed(
                    client,
                    "paths",
                    "/investigate/paths",
                    source=key,
                    target=others[-1]["target"],
                    hops=3,
                    **window,
                )
    document = {
        "dataset": paths.dataset,
        "url": url,
        "mode": health.get("mode"),
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "cases": len(sample),
        "endpoints": {name: percentiles(values) for name, values in timings.items()},
    }
    paths.service_dir.mkdir(parents=True, exist_ok=True)
    (paths.service_dir / "bench.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return document


def read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
