"""Scoring one transfer at a time behind the service, with the streaming scorer's state.

The scoring endpoint is the streaming scorer without Kafka: the same online state
(``fincrime.stream_state.Engine``), built the same way from the silver transfers before a start
time, the same LightGBM champion and thresholds (``fincrime.stream_kafka.Champion``) and the same
alert reasons. A transfer posted to the service is described against the state frozen at the
start of its minute, scored, and then added to the state, exactly as it would be if it arrived
on the transactions topic; so the service's scores are the streaming scores, which match the
batch ones (``fincrime stream-parity``), and ``fincrime api-parity`` checks the service itself.

Transfers must come in event-time order, as on the one-partition topic: one earlier than the
state's open minute is refused (it would be described against a state that already holds later
transfers), and so is a transaction id the service has scored already.
"""

import contextlib
import logging
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from fincrime.datasets import DatasetPaths
from fincrime.desk.graph_ops import minute_to_iso
from fincrime.reasons import describe_feature, format_value, read_codes
from fincrime.stream_kafka import Champion, _alert
from fincrime.stream_side import load_side, silver_batches, transfers_of
from fincrime.stream_state import Engine, FeatureSpec, Transfer, minute_of

log = logging.getLogger(__name__)


class ScoringUnavailable(RuntimeError):
    """The state is still being built, or it failed to build."""


class OutOfOrder(ValueError):
    """A transfer before the state's open minute, or one scored already."""


class OnlineScorer:
    """The online state warmed up to ``start`` and the champion that scores on it."""

    def __init__(
        self,
        paths: DatasetPaths,
        ruleset: Any,
        start: datetime,
        *,
        operating_point: str = "budget_100",
        model_run: str | None = None,
    ) -> None:
        self.paths = paths
        self.start = start
        self.spec = FeatureSpec.read(paths.features_file)
        self.engine = Engine(self.spec, load_side(paths), ruleset)
        self.champion = Champion.load(paths, self.spec, model_run)
        if operating_point not in self.champion.thresholds:
            raise ValueError(f"no operating point {operating_point!r} in the champion")
        self.operating_point = operating_point
        self.threshold = self.champion.thresholds[operating_point]
        self.rules = {r.id: r for r in self.engine.rules}
        self.codes = read_codes(paths)
        self.names = [self.spec.names[i] for i in self.champion.columns]
        self.state = "new"
        self.error: str | None = None
        self.timings: dict[str, float] = {}
        self.counts = {"warm_up_transfers": 0, "scored": 0, "alerts": 0, "refused": 0}
        self.seen: set[str] = set()
        self.lock = threading.Lock()

    # Building the state --------------------------------------------------------------------

    def warm_up(self) -> None:
        """Absorb every silver transfer before ``start`` (the streaming scorer's warm-up)."""
        self.state = "warming"
        started = time.perf_counter()
        try:
            n = 0
            for batch in silver_batches(self.paths, None, self.start):
                for transfer in transfers_of(batch):
                    self.engine.absorb(transfer)
                n += batch.num_rows
                self.counts["warm_up_transfers"] = n
            self.engine.settle()
        except Exception as error:
            self.state = "failed"
            self.error = f"{type(error).__name__}: {error}"
            log.exception("the scoring state failed to build")
            raise
        self.timings["warm_up_s"] = round(time.perf_counter() - started, 1)
        self.state = "ready"
        log.info("scoring state built from %d transfers in %.1f s", n, self.timings["warm_up_s"])

    def warm_up_in_background(self) -> threading.Thread:
        thread = threading.Thread(target=self._warm_quietly, name="scorer-warm-up", daemon=True)
        thread.start()
        return thread

    def _warm_quietly(self) -> None:
        # A failure is recorded in self.error, which the service reports.
        with contextlib.suppress(Exception):
            self.warm_up()

    def status(self) -> dict[str, Any]:
        open_minute = self.engine.open_minute
        return {
            "state": self.state,
            "error": self.error,
            "start": self.start.isoformat(timespec="minutes"),
            "open_minute": open_minute,
            "open_time": minute_to_iso(open_minute),
            "champion": self.champion.run,
            "operating_point": self.operating_point,
            "threshold": self.threshold,
            "timings_s": self.timings,
            "counts": dict(self.counts),
        }

    # Scoring -------------------------------------------------------------------------------

    def score(self, transfers: Sequence[Transfer], *, explain: int = 0) -> list[dict[str, Any]]:
        """Describe, score and absorb ``transfers`` (in event-time order); the decisions."""
        if self.state != "ready":
            raise ScoringUnavailable(self.error or f"the scoring state is {self.state}")
        with self.lock:
            minutes = [minute_of(t.timestamp) for t in transfers]
            floor = self.engine.open_minute
            ids = [t.transaction_id for t in transfers]
            for i, minute in enumerate(minutes):
                if floor is not None and minute < floor:
                    self.counts["refused"] += len(transfers)
                    raise OutOfOrder(
                        f"transfer {ids[i]} at {transfers[i].timestamp} is before the state's"
                        f" open minute; transfers must arrive in event-time order"
                    )
                floor = minute
            repeated = [i for i in ids if i in self.seen]
            if repeated or len(set(ids)) != len(ids):
                self.counts["refused"] += len(transfers)
                raise OutOfOrder(f"transaction ids scored already: {repeated[:5] or 'repeats'}")
            described = [self.engine.describe(t) for t in transfers]
            self.seen.update(ids)
            X = np.asarray([d.values for d in described], dtype=np.float32)
            scores = self.champion.score(X) if len(X) else np.zeros(0)
            contributions = self._contributions(X, explain) if explain and len(X) else None
        out = []
        for i, (item, score) in enumerate(zip(described, scores, strict=True)):
            score = float(score)
            model_hit = score >= self.threshold
            alert = _alert(item, score, model_hit, self.operating_point, self.threshold, self.rules)
            decisions = {name: score >= t for name, t in self.champion.thresholds.items()}
            row = {
                "transaction_id": item.transaction_id,
                "time": transfers[i].timestamp,
                "sender": item.sender,
                "receiver": item.receiver,
                "amount_usd": item.amount_usd,
                "score": score,
                "operating_point": self.operating_point,
                "threshold": self.threshold,
                "alert": bool(model_hit or item.rule_hits),
                "decisions": decisions,
                "rule_hits": list(item.rule_hits),
                "reasons": alert["reasons"],
            }
            if contributions is not None:
                row["contributions"] = contributions[i]
            out.append(row)
            self.counts["alerts"] += row["alert"]
        self.counts["scored"] += len(out)
        return out

    def _contributions(self, X: np.ndarray, k: int) -> list[list[dict[str, Any]]]:
        """The champion's ``k`` largest positive SHAP values of each row, as reason codes do."""
        columns = X[:, self.champion.columns]
        shap = self.champion.booster.predict(columns, pred_contrib=True)
        out = []
        for row, values in zip(shap, columns, strict=True):
            order = np.argsort(-row[:-1], kind="stable")
            top = []
            for j in order[:k]:
                if row[j] <= 0:
                    break
                name = self.names[j]
                top.append(
                    {
                        "feature": name,
                        "description": describe_feature(name),
                        "value": None if np.isnan(values[j]) else float(values[j]),
                        "shown": format_value(name, float(values[j]), self.codes),
                        "contribution": float(row[j]),
                    }
                )
            out.append(top)
        return out
