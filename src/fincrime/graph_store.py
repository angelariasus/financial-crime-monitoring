"""The investigation graph in Neo4j: connection, schema, incremental loads and queries.

The bulk load is ``neo4j-admin database import full`` (``fincrime.graph_export``); this module
holds what runs against a live server through the Python driver:

* ``GraphStore.apply_schema`` creates the constraints and indexes (``cypher/schema.cypher``)
  and waits for them (``fincrime graph-index``);
* ``GraphStore.load_export`` loads the same CSV files with batched ``UNWIND`` statements, for
  small graphs (the tests' made-up ones) where an offline import is not worth it;
* ``GraphStore.upsert_stream_alerts`` and ``sync_stream_alerts`` add the streaming scorer's
  alerts as they arrive (``fincrime graph-sync``), a batch at a time;
* ``GraphStore.run`` runs a named query of ``fincrime.cypher`` and returns plain dicts.

The connection comes from ``FINCRIME_NEO4J_URI``, ``FINCRIME_NEO4J_USER`` and
``FINCRIME_NEO4J_PASSWORD``; the defaults match docker-compose.yml on a local machine.
"""

import contextlib
import csv
import json
import logging
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from fincrime import cypher
from fincrime.graph_export import (
    ARRAY_DELIMITER,
    NODE_FILES,
    RELATIONSHIP_FILES,
    TRANSFER_DIR,
    TRANSFER_HEADER,
)

log = logging.getLogger(__name__)

DEFAULT_URI = "bolt://localhost:7687"
DEFAULT_USER = "neo4j"
# The local default of docker-compose.yml; set FINCRIME_NEO4J_PASSWORD anywhere else.
DEFAULT_PASSWORD = "fincrime-local"
BATCH = 5_000
# The property that identifies the nodes of each id space of the import files.
ID_PROPERTIES = {
    "Account": "key",
    "Entity": "entity_id",
    "Bank": "bank_id",
    "Attempt": "attempt_id",
    "Case": "case_id",
    "Alert": "alert_id",
}


class GraphStoreError(RuntimeError):
    """The graph is unreachable or a query failed."""


@dataclass(frozen=True)
class Connection:
    uri: str = DEFAULT_URI
    user: str = DEFAULT_USER
    password: str = DEFAULT_PASSWORD
    database: str | None = None

    @classmethod
    def from_env(cls, database: str | None = None) -> "Connection":
        return cls(
            uri=os.environ.get("FINCRIME_NEO4J_URI", DEFAULT_URI),
            user=os.environ.get("FINCRIME_NEO4J_USER", DEFAULT_USER),
            password=os.environ.get("FINCRIME_NEO4J_PASSWORD", DEFAULT_PASSWORD),
            database=os.environ.get("FINCRIME_NEO4J_DATABASE", database),
        )


def plain(value: Any) -> Any:
    """Driver values as JSON-ready Python: temporal types as ISO text, recursively."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if hasattr(value, "iso_format"):
        return value.iso_format()
    if isinstance(value, date | datetime):
        return value.isoformat()
    return value


class GraphStore:
    """A driver for one database, with the project's queries."""

    def __init__(self, connection: Connection, *, timeout_s: float = 30.0) -> None:
        from neo4j import GraphDatabase

        self.connection = connection
        self.timeout_s = timeout_s
        self.driver = GraphDatabase.driver(
            connection.uri,
            auth=(connection.user, connection.password),
            connection_acquisition_timeout=10.0,
            max_connection_pool_size=20,
            # Warnings about properties a query names that the graph lacks are not errors.
            notifications_min_severity="OFF",
        )

    def close(self) -> None:
        self.driver.close()

    def __enter__(self) -> "GraphStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def ping(self) -> dict[str, Any]:
        """The server's version and the database served (raises when unreachable)."""
        info = self.driver.get_server_info()
        rows = self.execute("CALL db.info() YIELD name RETURN name")
        return {"server": info.agent, "database": rows[0]["name"] if rows else None}

    def execute(
        self,
        text: str,
        parameters: Mapping[str, Any] | None = None,
        *,
        write: bool = False,
        timeout_s: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run one statement in a managed transaction; the records as dicts."""
        from neo4j import unit_of_work
        from neo4j.exceptions import ClientError, Neo4jError, ServiceUnavailable

        @unit_of_work(timeout=timeout_s or self.timeout_s)
        def work(tx: Any) -> list[dict[str, Any]]:
            return [plain(r.data()) for r in tx.run(text, dict(parameters or {}))]

        try:
            with self.driver.session(database=self.connection.database) as session:
                if write:
                    return session.execute_write(work)
                return session.execute_read(work)
        except ServiceUnavailable as error:
            raise GraphStoreError(f"Neo4j is unreachable at {self.connection.uri}") from error
        except ClientError as error:
            raise GraphStoreError(f"{error.code}: {error.message}") from error
        except Neo4jError as error:
            raise GraphStoreError(str(error)) from error

    def run(self, name: str, parameters: Mapping[str, Any] | None = None, **tokens: Any):
        """Run the named query of ``fincrime.cypher``."""
        return self.execute(cypher.query(name, **tokens), parameters)

    # Schema --------------------------------------------------------------------------------

    def apply_schema(self, *, wait_s: int = 7200) -> dict[str, Any]:
        """Create the constraints and indexes, wait until they are online, time both."""
        started = time.perf_counter()
        statements = cypher.statements("schema")
        for statement in statements:
            self.execute(statement, write=True, timeout_s=wait_s)
        created = time.perf_counter() - started
        self.execute(f"CALL db.awaitIndexes({int(wait_s)})", timeout_s=wait_s + 60)
        indexes = self.execute(
            "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, state"
            " RETURN name, type, entityType, labelsOrTypes, properties, state ORDER BY name"
        )
        return {
            "statements": len(statements),
            "create_s": round(created, 1),
            "online_s": round(time.perf_counter() - started, 1),
            "indexes": indexes,
        }

    def counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {"node": {}, "relationship": {}}
        for row in self.run("counts"):
            out[row["what"]][row["kind"]] = row["n"]
        return out

    # Incremental loads ---------------------------------------------------------------------

    def clear(self) -> None:
        """Delete everything, in batches (for the tests' throwaway database only)."""
        while True:
            rows = self.execute(
                "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS n", write=True
            )
            if not rows or rows[0]["n"] == 0:
                return

    def load_export(self, directory: Path, *, batch: int = BATCH) -> dict[str, int]:
        """Load the CSV files of ``graph_export`` with ``UNWIND`` batches (small graphs)."""
        loaded: dict[str, int] = {}
        for label, name in NODE_FILES.items():
            loaded[label] = self._load_nodes(label, read_csv(directory / name), batch)
        for kind, name in RELATIONSHIP_FILES.items():
            loaded[kind] = self._load_relationships(kind, read_csv(directory / name), batch)
        header = directory / TRANSFER_HEADER
        rows: list[dict[str, Any]] = []
        for part in sorted((directory / TRANSFER_DIR).glob("*.csv")):
            rows += read_csv(part, header=header)
        loaded["TRANSFER"] = self._load_relationships("TRANSFER", rows, batch)
        return loaded

    def _load_nodes(self, label: str, rows: list[dict[str, Any]], batch: int) -> int:
        id_property = ID_PROPERTIES[label]
        statement = (
            f"UNWIND $rows AS row CREATE (n:{label}) SET n = row.properties,"
            f" n.{id_property} = row.id"
        )
        for chunk in chunks(rows, batch):
            payload = [{"id": r.pop("__id"), "properties": r} for r in chunk]
            self.execute(statement, {"rows": payload}, write=True)
        return len(rows)

    def _load_relationships(self, kind: str, rows: list[dict[str, Any]], batch: int) -> int:
        if not rows:
            return 0
        start_space, end_space = rows[0]["__start_space"], rows[0]["__end_space"]
        statement = (
            f"UNWIND $rows AS row"
            f" MATCH (a:{start_space} {{{ID_PROPERTIES[start_space]}: row.start}})"
            f" MATCH (b:{end_space} {{{ID_PROPERTIES[end_space]}: row.end}})"
            f" CREATE (a)-[r:{kind}]->(b) SET r = row.properties"
        )
        for chunk in chunks(rows, batch):
            payload = []
            for r in chunk:
                start, end = r.pop("__start"), r.pop("__end")
                r.pop("__start_space")
                r.pop("__end_space")
                payload.append({"start": start, "end": end, "properties": r})
            self.execute(statement, {"rows": payload}, write=True)
        return len(rows)

    def upsert_stream_alerts(self, alerts: Sequence[Mapping[str, Any]], run: str) -> int:
        """Add or update streaming alerts (``stream_kafka`` alert messages)."""
        rows = [stream_alert_row(a) for a in alerts]
        done = 0
        for chunk in chunks(rows, 500):
            result = self.execute(
                cypher.query("upsert_stream_alerts"), {"rows": chunk, "run": run}, write=True
            )
            done += result[0]["alerts"] if result else 0
        return done


def stream_alert_row(alert: Mapping[str, Any]) -> dict[str, Any]:
    """An alert message of the streaming scorer as the upsert's row."""
    reasons = alert.get("reasons") or []
    if isinstance(reasons, str):
        reasons = json.loads(reasons)
    return {
        "alert_id": f"stream:{alert['transaction_id']}",
        "transaction_id": alert["transaction_id"],
        "event_minute": int(alert["event_minute"]),
        "sender": alert["sender"],
        "receiver": alert["receiver"],
        "amount_usd": alert.get("amount_usd"),
        "score": float(alert["score"]),
        "model": any(r.get("kind") == "model" for r in reasons),
        "rules": [r["code"] for r in reasons if r.get("kind") == "rule"],
        "reasons": json.dumps(reasons, separators=(",", ":")),
    }


def chunks(rows: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


# Reading the import files ------------------------------------------------------------------


def _convert(kind: str, text: str) -> Any:
    if kind.endswith("[]"):
        base = kind[:-2]
        return [_convert(base, v) for v in text.split(ARRAY_DELIMITER)] if text else None
    if kind in ("long", "int"):
        return int(text)
    if kind in ("double", "float"):
        return float(text)
    if kind == "boolean":
        return text.lower() == "true"
    return text


def read_csv(path: Path, *, header: Path | None = None) -> list[dict[str, Any]]:
    """Rows of an import file as typed dicts. Id columns become ``__id`` / ``__start`` /
    ``__end`` (with their id spaces); empty fields are left out, as the import leaves them."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if header is not None:
            with header.open(encoding="utf-8", newline="") as h:
                columns = next(csv.reader(h))
        else:
            columns = next(reader)
        parsed = [_column(c) for c in columns]
        rows = []
        for record in reader:
            row: dict[str, Any] = {}
            for (name, kind, role, space), text in zip(parsed, record, strict=True):
                if role:
                    # Banks and attempts are found by their whole-number property.
                    row[f"__{role}"] = int(text) if space in ("Bank", "Attempt") else text
                    if role != "id":
                        row[f"__{role}_space"] = space
                    elif name:
                        row[name] = text
                    continue
                if text != "":
                    row[name] = _convert(kind, text)
            rows.append(row)
    return rows


def _column(header: str) -> tuple[str, str, str | None, str | None]:
    """``name:type`` of an import header: (name, type, id role, id space)."""
    name, _, kind = header.partition(":")
    for role, tag in (("id", "ID"), ("start", "START_ID"), ("end", "END_ID")):
        if kind.startswith(f"{tag}("):
            return name, kind, role, kind[len(tag) + 1 : -1]
    return name, kind or "string", None, None


def sync_stream_alerts(
    store: GraphStore,
    bootstrap: str,
    topic: str,
    *,
    group: str,
    run: str,
    idle_timeout_s: float | None = None,
    batch: int = 500,
    reset: bool = False,
    poll_s: float = 1.0,
) -> dict[str, Any]:
    """Consume the alerts topic and upsert each batch into the graph; commit after each.

    Runs until ``idle_timeout_s`` passes without a message (None: until stopped)."""
    from confluent_kafka import Consumer, KafkaException
    from confluent_kafka.admin import AdminClient

    if reset:
        admin = AdminClient({"bootstrap.servers": bootstrap})
        futures = admin.delete_consumer_groups([group], request_timeout=15)
        for future in futures.values():
            with contextlib.suppress(KafkaException):  # no such group yet
                future.result()
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": group,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([topic])
    synced = messages = 0
    last = time.monotonic()
    started = time.perf_counter()
    try:
        while True:
            polled = consumer.consume(batch, poll_s)
            if not polled:
                if idle_timeout_s is not None and time.monotonic() - last > idle_timeout_s:
                    break
                continue
            last = time.monotonic()
            alerts = []
            for message in polled:
                if message.error():
                    if message.error().retriable():
                        continue
                    raise KafkaException(message.error())
                alerts.append(json.loads(message.value()))
            if alerts:
                synced += store.upsert_stream_alerts(alerts, run)
                messages += len(alerts)
            consumer.commit(asynchronous=False)
            log.info("synchronised %d alerts (%d messages)", synced, messages)
    finally:
        consumer.close()
    return {
        "topic": topic,
        "messages": messages,
        "alerts": synced,
        "seconds": round(time.perf_counter() - started, 1),
    }


def schema_names() -> set[str]:
    """The names of the constraints and indexes of ``cypher/schema.cypher``."""
    return {s.split()[2] for s in cypher.statements("schema")}


def write_index_record(paths: Any, store: GraphStore) -> dict[str, Any]:
    """Apply the schema, count the graph and write ``gold/graph/index.json``.

    Applying the schema again to a graph that has it is quick and creates nothing: the
    record then keeps the timings of the run that created it."""
    path = paths.graph_dir / "index.json"
    existing = {r["name"] for r in store.execute("SHOW INDEXES YIELD name RETURN name")}
    created = not schema_names() <= existing
    schema = store.apply_schema()
    schema["created"] = created
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if not created and earlier and earlier.get("schema", {}).get("created", True):
        schema = {**earlier["schema"], "reapplied_s": schema["online_s"]}
    started = time.perf_counter()
    counts = store.counts()
    document = {
        "dataset": paths.dataset,
        "database": paths.graph_database,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "server": store.ping(),
        "schema": schema,
        "counts": counts,
        "count_s": round(time.perf_counter() - started, 1),
    }
    paths.graph_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    return document
