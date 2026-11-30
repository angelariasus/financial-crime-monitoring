"""The desk's live mode: the investigation service over HTTP, behind the backends' interface.

``ApiClient`` has the methods of ``fincrime.desk.bundle.BundleBackend`` and returns what the
service's endpoints return, so the desk's pages do not know which mode they run in.
"""

from typing import Any

from fincrime.desk.graph_ops import minute_to_iso


class ApiError(RuntimeError):
    """The service answered with an error or could not be reached."""


class ApiClient:
    mode = "live"

    def __init__(self, url: str, *, timeout_s: float = 60.0, client: Any = None) -> None:
        import httpx

        self.url = url.rstrip("/")
        self.http = client or httpx.Client(base_url=self.url, timeout=timeout_s)
        self._health: dict[str, Any] | None = None

    def _get(self, path: str, **params: Any) -> Any:
        import httpx

        query = {k: v for k, v in params.items() if v is not None}
        try:
            response = self.http.get(path, params=query)
        except httpx.HTTPError as error:
            raise ApiError(f"the service at {self.url} is unreachable: {error}") from error
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text
            raise ApiError(f"{path}: {response.status_code} {detail}")
        return response.json()

    @property
    def dataset(self) -> str:
        return self.health_document()["dataset"]

    def health_document(self) -> dict[str, Any]:
        self._health = self._get("/health")
        return self._health

    def health(self) -> dict[str, Any]:
        return self.health_document()

    def summary(self) -> dict[str, Any]:
        return self._get("/summary")

    def queue_days(self, split: str) -> list[dict[str, Any]]:
        return self._get("/queue/days", split=split)

    def queue(self, split: str, **filters: Any) -> list[dict[str, Any]]:
        return self._get("/queue", split=split, **filters)["cases"]

    def case(self, case_id: str) -> dict[str, Any] | None:
        return self._get(f"/cases/{case_id}")

    def case_subgraph(self, case_id: str, **params: Any) -> dict[str, Any] | None:
        return self._get(f"/cases/{case_id}/subgraph", **params)

    def fan(self, case_id: str, **params: Any) -> dict[str, Any] | None:
        return self._get(f"/cases/{case_id}/fan", **params)

    def account(self, key: str) -> dict[str, Any] | None:
        return self._get(f"/accounts/{key}")

    def search_accounts(self, prefix: str, limit: int = 20) -> list[dict[str, Any]]:
        return self._get("/accounts", prefix=prefix, limit=limit) or []

    def default_window(self, key: str) -> tuple[int, int] | None:
        return None  # the service centres the window itself

    def neighbourhood(self, key: str, start: int, end: int, **params: Any) -> dict[str, Any]:
        return self._get(
            f"/accounts/{key}/subgraph",
            start=minute_to_iso(start),
            end=minute_to_iso(end),
            **params,
        )

    def money_paths(
        self, source: str, target: str, start: int, end: int, **params: Any
    ) -> dict[str, Any]:
        return self._get(
            "/investigate/paths",
            source=source,
            target=target,
            start=minute_to_iso(start),
            end=minute_to_iso(end),
            **params,
        )

    def cycles(self, key: str, start: int, end: int, **params: Any) -> dict[str, Any]:
        return self._get(
            "/investigate/cycles",
            key=key,
            start=minute_to_iso(start),
            end=minute_to_iso(end),
            **params,
        )

    def shared_counterparties(
        self, key: str, start: int, end: int, **params: Any
    ) -> dict[str, Any]:
        return self._get(
            "/investigate/shared-counterparties",
            key=key,
            start=minute_to_iso(start),
            end=minute_to_iso(end),
            **params,
        )

    def stream_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._get("/alerts/stream", limit=limit) or []
