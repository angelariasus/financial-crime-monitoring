"""The investigation service: a FastAPI application over the graph and the online scorer.

``fincrime serve --dataset <name>`` runs it with uvicorn. It reads the investigation graph in
Neo4j (``fincrime.investigation.GraphBackend``), or the desk's bundle with ``--bundle``
(``fincrime.desk.bundle.BundleBackend``: the same answers, without a database), and scores
transfers with the streaming scorer's state (``fincrime.service_scoring.OnlineScorer``), which
it builds in the background at start-up: ``/health`` reports when it is ready.

The OpenAPI documentation is at ``/docs`` (and ``/openapi.json``).
"""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from fincrime import __version__
from fincrime.desk.graph_ops import iso_to_minute
from fincrime.service_models import (
    AccountDetail,
    AccountNode,
    Alert,
    CaseDetail,
    CaseSubgraph,
    Fan,
    Health,
    Paths,
    Queue,
    QueueDay,
    ScoreBatchIn,
    ScoreBatchOut,
    ScoreOut,
    Shared,
    Subgraph,
    TransferIn,
)

log = logging.getLogger(__name__)

SPLITS = ("validation", "test", "tail")
Split = Annotated[str, Query(pattern="^(validation|test|tail)$")]
Time = Annotated[str | None, Query(description="YYYY-MM-DD[THH:MM], the data's clock (UTC)")]
Hops = Annotated[int, Query(ge=1, le=4)]


class GraphUnavailable(RuntimeError):
    """The backend cannot answer (the graph is down)."""


def _window(start: str | None, end: str | None, fallback: Callable[[], Any]) -> tuple[int, int]:
    try:
        if start and end:
            low, high = iso_to_minute(start), iso_to_minute(end)
        else:
            window = fallback()
            if window is None:
                raise HTTPException(404, "no transfers to centre a window on")
            low = iso_to_minute(start) if start else window[0]
            high = iso_to_minute(end) if end else window[1]
    except ValueError as error:
        raise HTTPException(422, f"start/end: {error}") from error
    if high <= low:
        raise HTTPException(422, "end must be after start")
    if high - low > 31 * 1440:
        raise HTTPException(422, "the window is at most 31 days")
    return low, high


def create_app(backend: Any, scorer: Any = None, *, dataset: str | None = None) -> FastAPI:
    """The application over ``backend`` (GraphBackend or BundleBackend) and ``scorer``."""
    name = dataset or backend.dataset

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if scorer is not None and scorer.state == "new":
            scorer.warm_up_in_background()
        yield

    app = FastAPI(
        title="fincrime investigation service",
        version=__version__,
        summary="Case queue, case and account views, graph investigation queries and online"
        " scoring of the AML transaction monitoring on IBM AMLworld synthetic data.",
        lifespan=lifespan,
    )
    app.state.backend = backend
    app.state.scorer = scorer

    @app.exception_handler(GraphUnavailable)
    async def unavailable(request: Request, error: GraphUnavailable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    def call(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        from fincrime.graph_store import GraphStoreError

        try:
            return method(*args, **kwargs)
        except GraphStoreError as error:
            raise GraphUnavailable(str(error)) from error

    def found(value: Any, what: str) -> Any:
        if value is None:
            raise HTTPException(404, f"{what} not found")
        return value

    # Service -------------------------------------------------------------------------------

    @app.get("/health", response_model=Health, tags=["service"])
    def health() -> dict[str, Any]:
        """Whether the graph answers and the scorer's state is built ("ok"), and the
        scorer's counts."""
        try:
            graph = {"ok": True, **backend.health()}
        except Exception as error:
            graph = {"ok": False, "error": str(error)}
        status = scorer.status() if scorer is not None else None
        ready = graph["ok"] and (status is None or status["state"] == "ready")
        return {
            "status": "ok" if ready else "degraded",
            "dataset": name,
            "mode": backend.mode,
            "version": __version__,
            "graph": graph,
            "scorer": status,
        }

    @app.get("/summary", tags=["service"])
    def summary() -> dict[str, Any]:
        """The monitoring results: queue at capacity, the champion, streaming, findings."""
        return backend.summary()

    # The queue -----------------------------------------------------------------------------

    @app.get("/queue/days", response_model=list[QueueDay], tags=["queue"])
    def queue_days(split: Split = "test") -> list[dict[str, Any]]:
        """The review days of a split: cases opened, cases within capacity, analyst minutes."""
        return call(backend.queue_days, split)

    @app.get("/queue", response_model=Queue, tags=["queue"])
    def queue(
        split: Split = "test",
        day: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
        capacity_only: bool = True,
        trigger: Annotated[str | None, Query(pattern="^(rules|model|screening)$")] = None,
        typology: str | None = None,
        min_priority: Annotated[float, Query(ge=0.0, le=1.0)] = 0.0,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> dict[str, Any]:
        """The ranked cases of a split, by review day then rank, as the prioritisation
        produced them; ``capacity_only`` keeps the cases within the analysts' capacity."""
        cases = call(
            backend.queue,
            split,
            day=day,
            capacity_only=capacity_only,
            trigger=trigger,
            typology=typology,
            min_priority=min_priority,
            offset=offset,
            limit=limit,
        )
        summary = backend.summary().get("queue") or {}
        return {
            "dataset": name,
            "split": split,
            "day": day,
            "cases_per_day": summary.get("cases_per_day"),
            "cases": cases,
        }

    @app.get("/cases/{case_id}", response_model=CaseDetail, tags=["cases"])
    def case(case_id: str) -> dict[str, Any]:
        """A case: rank, scores, reason codes, the rule alerts and the subject's transfers
        in the case window (with the batch score and, as labels, laundering and typology)."""
        return found(call(backend.case, case_id), f"case {case_id}")

    @app.get("/cases/{case_id}/subgraph", response_model=CaseSubgraph, tags=["investigation"])
    def case_subgraph(
        case_id: str,
        max_edges: Annotated[int, Query(ge=1, le=2000)] = 200,
        max_alerts: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> dict[str, Any]:
        """The subgraph of a case: the subject's transfers in the case window, those among
        its counterparties and the alerts on all of them."""
        result = call(backend.case_subgraph, case_id, max_edges=max_edges, max_alerts=max_alerts)
        return found(result, f"case {case_id}")

    @app.get("/cases/{case_id}/fan", response_model=Fan, tags=["investigation"])
    def fan(
        case_id: str,
        lookback_days: Annotated[int, Query(ge=1, le=7)] = 1,
        max_transactions: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        """Fan-in and fan-out around a case: the subject's counterparties by direction."""
        result = call(
            backend.fan, case_id, lookback_days=lookback_days, max_transactions=max_transactions
        )
        return found(result, f"case {case_id}")

    # Accounts ------------------------------------------------------------------------------

    @app.get("/accounts", response_model=list[AccountNode], tags=["accounts"])
    def search(
        prefix: Annotated[str, Query(min_length=2, max_length=64)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> list[dict[str, Any]]:
        """Accounts whose key (<bank id>:<account>) or account number starts with ``prefix``."""
        return call(backend.search_accounts, prefix, limit)

    @app.get("/accounts/{key}", response_model=AccountDetail, tags=["accounts"])
    def account(key: str) -> dict[str, Any]:
        """An account: holder type, bank, cases, alerts, attempts (labels) and activity."""
        return found(call(backend.account, key), f"account {key}")

    @app.get("/accounts/{key}/subgraph", response_model=Subgraph, tags=["investigation"])
    def neighbourhood(
        key: str,
        start: Time = None,
        end: Time = None,
        hops: Hops = 2,
        per_node: Annotated[int, Query(ge=1, le=200)] = 25,
        max_edges: Annotated[int, Query(ge=1, le=2000)] = 400,
    ) -> dict[str, Any]:
        """The k-hop neighbourhood of an account within a time window (default: the day of its
        latest transfer); high-degree accounts are not expanded."""
        low, high = _window(start, end, lambda: call(backend.default_window, key))
        return call(
            backend.neighbourhood,
            key,
            low,
            high,
            hops=hops,
            per_node=per_node,
            max_edges=max_edges,
        )

    # Investigation queries -----------------------------------------------------------------

    @app.get("/investigate/paths", response_model=Paths, tags=["investigation"])
    def money_paths(
        source: str,
        target: str,
        start: Time = None,
        end: Time = None,
        hops: Hops = 4,
        limit: Annotated[int, Query(ge=1, le=200)] = 25,
    ) -> dict[str, Any]:
        """Money paths from ``source`` to ``target``: chains of transfers in time order."""
        low, high = _window(start, end, lambda: call(backend.default_window, source))
        return call(backend.money_paths, source, target, low, high, hops=hops, limit=limit)

    @app.get("/investigate/cycles", response_model=Paths, tags=["investigation"])
    def cycles(
        key: str,
        start: Time = None,
        end: Time = None,
        hops: Annotated[int, Query(ge=2, le=6)] = 5,
        ordered: bool = True,
        limit: Annotated[int, Query(ge=1, le=200)] = 25,
    ) -> dict[str, Any]:
        """Cycles of transfers that leave ``key`` and come back to it."""
        low, high = _window(start, end, lambda: call(backend.default_window, key))
        return call(backend.cycles, key, low, high, hops=hops, ordered=ordered, limit=limit)

    @app.get("/investigate/shared-counterparties", response_model=Shared, tags=["investigation"])
    def shared(
        key: str,
        start: Time = None,
        end: Time = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        max_shared: Annotated[int, Query(ge=1, le=50)] = 10,
    ) -> dict[str, Any]:
        """Other alerted accounts that share counterparties with ``key``."""
        low, high = _window(start, end, lambda: call(backend.default_window, key))
        return call(
            backend.shared_counterparties, key, low, high, limit=limit, max_shared=max_shared
        )

    @app.get("/alerts/stream", response_model=list[Alert], tags=["investigation"])
    def stream_alerts(limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict[str, Any]]:
        """The latest alerts of the streaming scorer, as synchronised into the graph."""
        return call(backend.stream_alerts, limit)

    # Scoring -------------------------------------------------------------------------------

    def scored(transfers: list[TransferIn], explain: int) -> list[dict[str, Any]]:
        from fincrime.service_scoring import OutOfOrder, ScoringUnavailable
        from fincrime.stream_state import StreamStateError, Transfer

        if scorer is None:
            raise HTTPException(503, "this service runs without a scorer")
        try:
            return scorer.score([Transfer(**t.model_dump()) for t in transfers], explain=explain)
        except ScoringUnavailable as error:
            raise HTTPException(503, str(error), headers={"Retry-After": "30"}) from error
        except OutOfOrder as error:
            raise HTTPException(409, str(error)) from error
        except StreamStateError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/score", response_model=ScoreOut, tags=["scoring"])
    def score(
        transfer: TransferIn, explain: Annotated[int, Query(ge=0, le=10)] = 0
    ) -> dict[str, Any]:
        """Score one transfer with the online state and the champion, as the streaming scorer
        does, and add it to the state. Transfers must arrive in event-time order."""
        return scored([transfer], explain)[0]

    @app.post("/score/batch", response_model=ScoreBatchOut, tags=["scoring"])
    def score_batch(
        batch: ScoreBatchIn, explain: Annotated[int, Query(ge=0, le=10)] = 0
    ) -> dict[str, Any]:
        """Score transfers in event-time order, as one stretch of the stream."""
        return {"results": scored(batch.transfers, explain)}

    return app
