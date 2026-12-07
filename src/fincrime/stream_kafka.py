"""Transaction monitoring online: transfers on a Kafka topic, scored one by one, alerts out.

Three commands use this module, all against a broker of the compose ``streaming`` profile:

* ``fincrime stream-produce`` replays silver transfers onto ``transactions.<dataset>[.<tag>]``
  in event-time order, at a speed-up of the data's clock or as fast as the broker takes them.
  Each message carries the published fields only (``stream_side.PAYLOAD_COLUMNS``; never the
  label), the transfer's event time as the Kafka timestamp and the wall-clock time it was sent
  in a ``produced_ns`` header.
* ``fincrime stream-score`` builds the online state (``fincrime.stream_state``) from the silver
  transfers before the replayed range, consumes the topic, describes each transfer, scores it
  with the LightGBM champion and publishes an alert to ``alerts.<dataset>[.<tag>]`` when the
  score reaches the threshold of an operating point fixed on validation or a transaction rule
  fires at its configured threshold. Scores, features and latencies go to Parquet parts under
  ``gold/stream/runs/<run>/`` (the alerts too: the case layer's input).

**One partition.** The transactions topic has a single partition. A transfer changes the state
of two accounts and its pattern features read a third account's (the accounts that paid the
sender and then reached the receiver), so no account key partitions the work without a
cross-partition exchange of state; and the tie rule needs a total event-time order (a minute is
complete when a later minute arrives). One partition gives both, at the throughput of one
consumer, which ``stream-report`` measures. The alerts topic has several partitions keyed by
the sender: what reads alerts scales out.

**Restarts.** Offsets are committed only after the parts up to them are written and every alert
before them is acknowledged. A restarted scorer rebuilds its state as a Kafka Streams
application restores a store from its changelog: from silver up to the replayed range, then
from the topic itself up to the committed offset without scoring; parts beyond that offset are
removed and scored again. Alerts are delivered at least once (an alert sent after the last
commit is sent again); their ``alert_id`` is the transaction id, so a reader can drop repeats.
"""

import gc
import json
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.stream_side import PAYLOAD_COLUMNS, load_side, silver_batches, transfers_of
from fincrime.stream_state import Engine, FeatureSpec, Scored, Transfer, minute_of

log = logging.getLogger(__name__)

DEFAULT_BOOTSTRAP = "localhost:9094"
TRANSACTION_PARTITIONS = 1
ALERT_PARTITIONS = 3
PRODUCED_HEADER = "produced_ns"
# Kept until deleted, and messages stamped with their event time whatever its distance from
# now: a replay of 2022 (or of made-up rows dated in the future) is not "late" or "early".
_NO_LIMIT = str(2**63 - 1)
TOPIC_CONFIG = {
    "retention.ms": "-1",
    "retention.bytes": "-1",
    "message.timestamp.before.max.ms": _NO_LIMIT,
    "message.timestamp.after.max.ms": _NO_LIMIT,
}


def freeze_state() -> None:
    """Move the state built so far out of the garbage collector's reach (``gc.freeze``): it
    lives as long as the process, and a full collection that walked its millions of objects
    would stall scoring for seconds."""
    gc.collect()
    gc.freeze()


class StreamError(RuntimeError):
    """The stream cannot run (no broker, no topic, inputs missing)."""


def bootstrap_servers(value: str | None = None) -> str:
    return value or os.environ.get("FINCRIME_KAFKA_BOOTSTRAP", DEFAULT_BOOTSTRAP)


def topic_names(dataset: str, tag: str | None = None) -> tuple[str, str]:
    """The transactions and alerts topics of a dataset (and of a tagged replay)."""
    suffix = f"{dataset}.{tag}" if tag else dataset
    return f"transactions.{suffix}", f"alerts.{suffix}"


def ensure_topics(bootstrap: str, topics: dict[str, int], *, recreate: bool = False) -> None:
    """Create the topics (name -> partitions) that do not exist; with ``recreate``, delete them
    first. Data are kept until the topic is deleted."""
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=15).topics)
    if recreate:
        doomed = [t for t in topics if t in existing]
        if doomed:
            for future in admin.delete_topics(doomed, operation_timeout=30).values():
                future.result()
            deadline = time.monotonic() + 60
            while set(doomed) & set(admin.list_topics(timeout=15).topics):
                if time.monotonic() > deadline:
                    raise StreamError(f"topics {doomed} were not deleted")
                time.sleep(0.5)
            existing -= set(doomed)
    wanted = [
        NewTopic(
            name,
            num_partitions=partitions,
            replication_factor=1,
            config=TOPIC_CONFIG,
        )
        for name, partitions in topics.items()
        if name not in existing
    ]
    if wanted:
        for future in admin.create_topics(wanted, operation_timeout=30).values():
            future.result()
    # New topics take a moment to appear in the metadata.
    deadline = time.monotonic() + 60
    metadata = admin.list_topics(timeout=15).topics
    while not all(name in metadata for name in topics):
        if time.monotonic() > deadline:
            raise StreamError(f"topics {sorted(set(topics) - set(metadata))} did not appear")
        time.sleep(0.5)
        metadata = admin.list_topics(timeout=15).topics
    for name, partitions in topics.items():
        found = len(metadata[name].partitions)
        if found != partitions:
            raise StreamError(f"topic {name} has {found} partitions, expected {partitions}")


def encode(transfer: Transfer) -> bytes:
    return json.dumps(transfer._asdict(), separators=(",", ":")).encode()


def decode(value: bytes) -> Transfer:
    return Transfer(**json.loads(value))


# Producer ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Replay:
    """What to replay: ``start <= timestamp < end``, at ``speedup`` times the data's clock
    (None: as fast as possible)."""

    start: datetime
    end: datetime
    speedup: float | None = None


def pacing_offsets(minutes: np.ndarray, first_minute: int, speedup: float) -> np.ndarray:
    """Seconds after the replay's start at which each transfer is sent: its minute, plus its
    rank among the transfers of that minute spread evenly over it, divided by ``speedup``."""
    minutes = np.asarray(minutes, dtype=np.int64)
    if len(minutes) == 0:
        return np.zeros(0)
    starts = np.r_[0, np.nonzero(np.diff(minutes))[0] + 1]
    counts = np.diff(np.r_[starts, len(minutes)])
    rank = np.arange(len(minutes)) - np.repeat(starts, counts)
    share = rank / np.repeat(counts, counts)
    return ((minutes - first_minute) + share) * 60.0 / speedup


def replay(
    paths: DatasetPaths,
    bootstrap: str,
    topic: str,
    window: Replay,
    *,
    producer: Any = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send the silver transfers of ``window`` to ``topic`` in event-time order."""
    if producer is None:
        from confluent_kafka import Producer

        paced = window.speedup is not None
        producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "enable.idempotence": True,
                "compression.type": "lz4",
                "linger.ms": 1 if paced else 20,
                "batch.size": 1_000_000,
                "queue.buffering.max.messages": 500_000,
            }
        )
    sent = 0
    failed: list[str] = []

    def delivered(error: Any, message: Any) -> None:
        if error is not None:
            failed.append(str(error))

    payload_bytes = 0
    behind_max = 0.0
    started = clock()
    paced_from: float | None = None
    first_minute: int | None = None
    for batch in silver_batches(paths, window.start, window.end, batch_rows=1 << 30):
        transfers = transfers_of(batch)
        minutes = np.fromiter((minute_of(t.timestamp) for t in transfers), np.int64, len(transfers))
        if first_minute is None:
            first_minute = int(minutes[0])
        offsets = (
            pacing_offsets(minutes, first_minute, window.speedup)
            if window.speedup is not None
            else None
        )
        for i, transfer in enumerate(transfers):
            if offsets is not None:
                if paced_from is None:
                    # The clock of a paced replay starts with its first transfer, after the
                    # first day's rows are read.
                    paced_from = clock()
                wait = paced_from + offsets[i] - clock()
                if wait > 0.0005:
                    sleep(wait)
                else:
                    behind_max = max(behind_max, -wait)
            value = encode(transfer)
            payload_bytes += len(value)
            key = f"{transfer.sender_bank_id}:{transfer.sender_account}".encode()
            while True:
                try:
                    producer.produce(
                        topic,
                        value=value,
                        key=key,
                        timestamp=int(minutes[i]) * 60_000,
                        headers=[(PRODUCED_HEADER, str(time.time_ns()).encode())],
                        on_delivery=delivered,
                    )
                    break
                except BufferError:
                    producer.poll(0.05)
            sent += 1
            if sent % 1000 == 0:
                producer.poll(0)
        log.info("sent %d transfers (to %s)", sent, transfers[-1].timestamp)
    remaining = producer.flush(120)
    if remaining:
        raise StreamError(f"{remaining} transfers were not acknowledged")
    if failed:
        raise StreamError(f"{len(failed)} transfers were rejected, the first: {failed[0]}")
    seconds = clock() - started
    return {
        "topic": topic,
        "start": window.start.isoformat(),
        "end": window.end.isoformat(),
        "speedup": window.speedup,
        "transfers": sent,
        "seconds": round(seconds, 2),
        "transfers_per_second": round(sent / seconds, 1) if seconds > 0 else None,
        "mean_payload_bytes": round(payload_bytes / sent, 1) if sent else None,
        "max_behind_schedule_s": round(behind_max, 3) if window.speedup is not None else None,
        "columns": list(PAYLOAD_COLUMNS),
    }


# Scorer --------------------------------------------------------------------------------------


@dataclass
class ScoreSettings:
    run: str
    start: datetime
    operating_point: str = "budget_100"
    tag: str | None = None
    batch_size: int = 2000
    poll_timeout_s: float = 0.01
    idle_timeout_s: float = 30.0
    # How long to wait for the first message (a paced replay may start after the scorer).
    first_message_timeout_s: float = 900.0
    flush_rows: int = 100_000
    flush_seconds: float = 10.0
    sample_seconds: float = 1.0
    features: bool = True
    max_messages: int | None = None
    model_run: str | None = None
    # What the run measures in the write-up: throughput (an unpaced replay) or latency.
    role: str | None = None


@dataclass
class Champion:
    """The LightGBM champion: booster, its columns among the features, its thresholds."""

    run: str
    booster: Any
    columns: list[int]
    thresholds: dict[str, float]

    @classmethod
    def load(cls, paths: DatasetPaths, spec: FeatureSpec, run: str | None = None) -> "Champion":
        import lightgbm as lgb

        if run is None:
            if not paths.latest_model_file.exists():
                raise StreamError(f"{paths.latest_model_file} not found; run: fincrime train")
            run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
        booster = lgb.Booster(model_file=str(paths.model_files_dir / run / "model.txt"))
        names = booster.feature_name()
        position = {n: i for i, n in enumerate(spec.names)}
        missing = [n for n in names if n not in position]
        if missing:
            raise StreamError(f"the champion reads features the stream lacks: {missing}")
        metrics = json.loads((paths.model_run_dir(run) / "metrics.json").read_text("utf-8"))
        thresholds = {p["name"]: float(p["threshold"]) for p in metrics["operating_points"]["main"]}
        return cls(run, booster, [position[n] for n in names], thresholds)

    def score(self, X: np.ndarray) -> np.ndarray:
        threads = 1 if len(X) < 64 else 0
        params = {"num_threads": threads} if threads else {}
        return self.booster.predict(X[:, self.columns], **params)


def machine() -> dict[str, Any]:
    """Where a run ran: cores, memory and kernel as the container sees them, and versions."""
    import platform

    import confluent_kafka
    import lightgbm

    memory = None
    try:
        with open("/proc/meminfo", encoding="ascii") as info:
            for line in info:
                if line.startswith("MemTotal:"):
                    memory = round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return {
        "cpus": os.cpu_count(),
        "memory_gib": memory,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "confluent_kafka": _first(confluent_kafka.version()),
        "librdkafka": _first(confluent_kafka.libversion()),
        "lightgbm": lightgbm.__version__,
    }


def _first(version: Any) -> str:
    return version[0] if isinstance(version, tuple) else str(version)


def _rss_gib() -> float | None:
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        return None
    return None


def _peak_rss_gib() -> float | None:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    except (ImportError, AttributeError):
        return None


def _committed(consumer: Any, tp: Any, attempts: int = 30) -> int:
    """The group's committed offset of ``tp`` (-1 for none), waiting while the broker sets up
    the group coordinator (the first group of a new broker creates the offsets topic)."""
    from confluent_kafka import KafkaException

    for attempt in range(attempts):
        try:
            return consumer.committed([tp], timeout=15)[0].offset
        except KafkaException as error:
            if attempt == attempts - 1 or not error.args[0].retriable():
                raise
            log.info("waiting for the group coordinator (%s)", error.args[0].str())
            time.sleep(2)
    raise StreamError("no committed offset")


def _part_range(path: Path) -> tuple[int, int]:
    _, first, last = path.stem.split("-")
    return int(first), int(last)


def score_group(dataset: str, run: str) -> str:
    """The consumer group of a scoring run (its committed offsets)."""
    return f"fincrime-score-{dataset}-{run}"


def reset_run(paths: DatasetPaths, bootstrap: str, run: str) -> None:
    """Forget a run: delete its consumer group (its committed offsets) and its directory, so
    that the next ``stream-score`` of that run starts afresh."""
    import shutil

    from confluent_kafka import KafkaException
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": bootstrap})
    for future in admin.delete_consumer_groups(
        [score_group(paths.dataset, run)], request_timeout=15
    ).values():
        try:
            future.result()
        except KafkaException as error:
            log.info("no committed offsets to forget (%s)", error.args[0].str())
    shutil.rmtree(paths.stream_run_dir(run), ignore_errors=True)


def remove_stale_parts(run_dir: Path, committed: int) -> int:
    """Delete the parts of offsets at or after ``committed`` (written, never committed)."""
    removed = 0
    for sub in ("scores", "alerts"):
        for part in sorted((run_dir / sub).glob("part-*.parquet")):
            if _part_range(part)[0] >= committed:
                part.unlink()
                removed += 1
    return removed


@dataclass
class _Pending:
    """Rows scored since the last flush."""

    offsets: list[int] = field(default_factory=list)
    scored: list[Scored] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    scores: list[np.ndarray] = field(default_factory=list)
    produced: list[int] = field(default_factory=list)
    consumed: list[int] = field(default_factory=list)
    decided: list[int] = field(default_factory=list)
    alerts: list[dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.offsets)


def _alert(
    item: Scored,
    score: float,
    model_hit: bool,
    point: str,
    threshold: float,
    rules: dict[str, Any],
) -> dict[str, Any]:
    reasons = []
    if model_hit:
        reasons.append(
            {
                "kind": "model",
                "code": point,
                "text": f"champion score at or above the {point} threshold set on validation",
                "value": score,
                "threshold": threshold,
            }
        )
    for rule_id in item.rule_hits:
        rule = rules[rule_id]
        reasons.append(
            {
                "kind": "rule",
                "code": rule_id,
                "text": rule.name,
                "severity": rule.severity,
                "value": item.amount_usd,
                "threshold": rule.threshold,
            }
        )
    return {
        "alert_id": item.transaction_id,
        "transaction_id": item.transaction_id,
        "event_minute": item.minute,
        "sender": item.sender,
        "receiver": item.receiver,
        "amount_usd": item.amount_usd,
        "score": score,
        "reasons": reasons,
    }


class Scorer:
    """The consumer: state, champion, sinks and measurements of one run."""

    def __init__(
        self, paths: DatasetPaths, bootstrap: str, settings: ScoreSettings, ruleset: Any
    ) -> None:
        self.paths = paths
        self.bootstrap = bootstrap
        self.settings = settings
        self.topic, self.alerts_topic = topic_names(paths.dataset, settings.tag)
        self.run_dir = paths.stream_run_dir(settings.run)
        self.spec = FeatureSpec.read(paths.features_file)
        self.side = load_side(paths)
        self.engine = Engine(self.spec, self.side, ruleset)
        self.champion = Champion.load(paths, self.spec, settings.model_run)
        if settings.operating_point not in self.champion.thresholds:
            raise StreamError(f"no operating point {settings.operating_point!r} in the champion")
        self.threshold = self.champion.thresholds[settings.operating_point]
        self.rules = {r.id: r for r in self.engine.rules}
        self.acked: dict[str, int] = {}
        self.timings: dict[str, float] = {}
        self.counts: dict[str, int] = {"scored": 0, "alerts": 0, "model_alerts": 0}

    # Building the state --------------------------------------------------------------------

    def warm_up(self) -> int:
        """Absorb every silver transfer before the replayed range."""
        started = time.perf_counter()
        n = 0
        for batch in silver_batches(self.paths, None, self.settings.start):
            for transfer in transfers_of(batch):
                self.engine.absorb(transfer)
            n += batch.num_rows
            if n % 1_000_000 < batch.num_rows:
                log.info("state built from %d transfers (%s)", n, transfer.timestamp)
        self.engine.settle()
        freeze_state()
        self.timings["warm_up_s"] = round(time.perf_counter() - started, 1)
        self.counts["warm_up_transfers"] = n
        log.info("state built from %d transfers in %.1f s", n, self.timings["warm_up_s"])
        return n

    # The loop -------------------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        from confluent_kafka import OFFSET_BEGINNING, Consumer, KafkaException, Producer
        from confluent_kafka import TopicPartition as TP

        s = self.settings
        # The scorer may start before the producer (a paced replay): it creates both topics.
        ensure_topics(
            self.bootstrap,
            {self.topic: TRANSACTION_PARTITIONS, self.alerts_topic: ALERT_PARTITIONS},
        )
        consumer = Consumer(
            {
                "bootstrap.servers": self.bootstrap,
                "group.id": score_group(self.paths.dataset, s.run),
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
                "enable.partition.eof": False,
                "fetch.wait.max.ms": 5,
            }
        )
        producer = Producer(
            {
                "bootstrap.servers": self.bootstrap,
                "enable.idempotence": True,
                "linger.ms": 2,
                "compression.type": "lz4",
            }
        )
        metadata = consumer.list_topics(self.topic, timeout=15).topics.get(self.topic)
        if metadata is None or metadata.error is not None or not metadata.partitions:
            raise StreamError(f"topic {self.topic} not found; run: fincrime stream-produce")
        tp = TP(self.topic, 0)
        committed = _committed(consumer, tp)
        committed = max(committed, 0)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("scores", "alerts"):
            (self.run_dir / sub).mkdir(exist_ok=True)
        removed = remove_stale_parts(self.run_dir, committed)
        samples_path = self.run_dir / "samples.jsonl"
        if committed == 0:
            samples_path.unlink(missing_ok=True)
            (self.run_dir / "resumes.jsonl").unlink(missing_ok=True)
        self.warm_up()
        consumer.assign([TP(self.topic, 0, OFFSET_BEGINNING)])
        restored = 0
        if committed > 0:
            started = time.perf_counter()
            while restored < committed:
                for message in consumer.consume(min(10_000, committed - restored), 1.0):
                    if message.error():
                        raise KafkaException(message.error())
                    if message.offset() >= committed:
                        raise StreamError("restore went past the committed offset")
                    self.engine.absorb(decode(message.value()))
                    restored += 1
            self.timings["restore_s"] = round(time.perf_counter() - started, 1)
            log.info("restored %d transfers from the topic", restored)
        self.counts["restored_transfers"] = restored
        self.counts["stale_parts_removed"] = removed
        if committed > 0:
            with (self.run_dir / "resumes.jsonl").open("a", encoding="utf-8") as resumes:
                record = {
                    "committed_offset": committed,
                    "restored_transfers": restored,
                    "restore_s": self.timings.get("restore_s"),
                    "warm_up_s": self.timings.get("warm_up_s"),
                    "stale_parts_removed": removed,
                }
                resumes.write(json.dumps(record) + "\n")
        self._write_run(state="running", committed=committed)

        pending = _Pending()
        last_flush = time.monotonic()
        last_sample = 0.0
        last_message = time.monotonic()
        first_consumed: int | None = None
        last_decided: int | None = None
        position = committed
        scored_total = 0
        # The champion scores one batch on its own threads (LightGBM releases the GIL) while
        # this thread decodes and describes the next.
        executor = ThreadPoolExecutor(max_workers=1)
        # Parts are written and offsets committed on another thread, so that a flush does not
        # hold up the transfers arriving meanwhile.
        flusher = ThreadPoolExecutor(max_workers=1)
        flushing: Any = None
        described = scored_total
        inflight: tuple[Any, dict[str, Any]] | None = None
        with samples_path.open("a", encoding="utf-8") as samples:
            while True:
                timeout = 0 if inflight is not None else s.poll_timeout_s
                wanted = s.batch_size
                if s.max_messages is not None:
                    wanted = min(wanted, s.max_messages - described)
                messages = consumer.consume(wanted, timeout) if wanted > 0 else []
                described += len(messages)
                now = time.monotonic()
                batch = None
                if messages:
                    last_message = now
                    batch = self._describe(messages, KafkaException)
                    if first_consumed is None:
                        first_consumed = batch["consumed_ns"]
                producer.poll(0)
                if inflight is not None:
                    future, previous = inflight
                    previous["scores"] = future.result()
                    last_decided = self._decide(previous, pending, producer)
                    scored_total += len(previous["scored"])
                    position = previous["offsets"][-1] + 1
                    inflight = None
                if batch is not None:
                    inflight = (executor.submit(self.champion.score, batch["X"]), batch)
                elif inflight is None:
                    waited = now - last_message
                    if scored_total and waited > s.idle_timeout_s:
                        break
                    if not scored_total and waited > s.first_message_timeout_s:
                        break
                if pending and (
                    len(pending) >= s.flush_rows or now - last_flush >= s.flush_seconds
                ):
                    if flushing is not None:
                        flushing.result()
                    flushing = flusher.submit(self._flush, pending, producer, consumer, tp)
                    pending = _Pending()
                    last_flush = time.monotonic()
                if now - last_sample >= s.sample_seconds:
                    last_sample = now
                    _, high = consumer.get_watermark_offsets(tp, timeout=5, cached=False)
                    sample = {
                        "wall_ns": time.time_ns(),
                        "scored": scored_total,
                        "position": position,
                        "high_watermark": high,
                        "lag": max(high - position, 0),
                        "rss_gib": _rss_gib(),
                    }
                    samples.write(json.dumps(sample) + "\n")
                    samples.flush()
                if s.max_messages is not None and described >= s.max_messages and not inflight:
                    break
            if flushing is not None:
                flushing.result()
            if pending:
                producer.flush(60)
                self._flush(pending, producer, consumer, tp)
        executor.shutdown()
        flusher.shutdown()
        consumer.close()
        self.counts["scored"] = scored_total
        busy_s = (last_decided - first_consumed) / 1e9 if first_consumed and last_decided else 0
        self.timings["scoring_s"] = round(busy_s, 2)
        document = self._write_run(state="done", committed=position)
        if s.role:
            register_run(self.paths, s.role, s.run)
        return document

    def _describe(self, messages: list[Any], error_type: type) -> dict[str, Any]:
        """Decode and describe a polled batch; the features as a float32 matrix."""
        consumed_ns = time.time_ns()
        scored: list[Scored] = []
        produced: list[int] = []
        offsets: list[int] = []
        for message in messages:
            if message.error():
                raise error_type(message.error())
            scored.append(self.engine.describe(decode(message.value())))
            sent = 0
            for key, value in message.headers() or ():
                if key == PRODUCED_HEADER:
                    sent = int(value)
            produced.append(sent)
            offsets.append(message.offset())
        X = np.asarray([i.values for i in scored], dtype=np.float32)
        return {
            "scored": scored,
            "produced": produced,
            "offsets": offsets,
            "consumed_ns": consumed_ns,
            "X": X,
        }

    def _decide(self, batch: dict[str, Any], pending: "_Pending", producer: Any) -> int:
        """Alerts of a scored batch; add it to the rows of the next flush."""
        s = self.settings
        decided_ns = time.time_ns()
        scores = batch["scores"]
        for item, score, produced in zip(batch["scored"], scores, batch["produced"], strict=True):
            model_hit = bool(score >= self.threshold)
            if model_hit or item.rule_hits:
                alert = _alert(
                    item, float(score), model_hit, s.operating_point, self.threshold, self.rules
                )
                alert["produced_ns"] = produced
                alert["decided_ns"] = decided_ns
                producer.produce(
                    self.alerts_topic,
                    value=json.dumps(alert, separators=(",", ":")).encode(),
                    key=item.sender.encode(),
                    on_delivery=lambda e, m, tid=item.transaction_id: self._ack(e, tid),
                )
                pending.alerts.append(alert)
                self.counts["model_alerts"] += model_hit
        producer.poll(0)
        n = len(batch["scored"])
        pending.offsets += batch["offsets"]
        pending.scored += batch["scored"]
        pending.values.append(batch["X"])
        pending.scores.append(scores)
        pending.produced += batch["produced"]
        pending.consumed += [batch["consumed_ns"]] * n
        pending.decided += [decided_ns] * n
        return decided_ns

    def _ack(self, error: Any, transaction_id: str) -> None:
        if error is None:
            self.acked[transaction_id] = time.time_ns()

    def _flush(self, pending: _Pending, producer: Any, consumer: Any, tp: Any) -> None:
        from confluent_kafka import TopicPartition as TP

        # Every alert of the part acknowledged first (the scoring thread serves the delivery
        # callbacks), so that a committed offset never has an alert still in flight.
        deadline = time.monotonic() + 120
        for alert in pending.alerts:
            while alert["transaction_id"] not in self.acked:
                if time.monotonic() > deadline:
                    raise StreamError("alerts were not acknowledged in time")
                time.sleep(0.001)
        first, last = pending.offsets[0], pending.offsets[-1]
        name = f"part-{first:012d}-{last:012d}.parquet"
        columns: dict[str, Any] = {
            "offset": pa.array(pending.offsets, pa.int64()),
            "transaction_id": pa.array([i.transaction_id for i in pending.scored], pa.string()),
            "minute": pa.array([i.minute for i in pending.scored], pa.int64()),
            "sender": pa.array([i.sender for i in pending.scored], pa.string()),
            "receiver": pa.array([i.receiver for i in pending.scored], pa.string()),
            "score": pa.array(np.concatenate(pending.scores).astype(np.float64), pa.float64()),
            "produced_ns": pa.array(pending.produced, pa.int64()),
            "consumed_ns": pa.array(pending.consumed, pa.int64()),
            "decided_ns": pa.array(pending.decided, pa.int64()),
        }
        if self.settings.features:
            X = np.concatenate(pending.values)
            for j, name_j in enumerate(self.spec.names):
                columns[name_j] = pa.array(X[:, j], pa.float32())
        pq.write_table(pa.table(columns), self.run_dir / "scores" / name)
        if pending.alerts:
            acked = [self.acked.pop(a["transaction_id"], None) for a in pending.alerts]
            alerts = pa.table(
                {
                    "alert_id": [a["alert_id"] for a in pending.alerts],
                    "transaction_id": [a["transaction_id"] for a in pending.alerts],
                    "event_minute": pa.array(
                        [a["event_minute"] for a in pending.alerts], pa.int64()
                    ),
                    "sender": [a["sender"] for a in pending.alerts],
                    "receiver": [a["receiver"] for a in pending.alerts],
                    "amount_usd": pa.array([a["amount_usd"] for a in pending.alerts], pa.float64()),
                    "score": pa.array([a["score"] for a in pending.alerts], pa.float64()),
                    "model": [
                        any(r["kind"] == "model" for r in a["reasons"]) for a in pending.alerts
                    ],
                    "rules": [
                        [r["code"] for r in a["reasons"] if r["kind"] == "rule"]
                        for a in pending.alerts
                    ],
                    "reasons": [json.dumps(a["reasons"]) for a in pending.alerts],
                    "produced_ns": pa.array([a["produced_ns"] for a in pending.alerts], pa.int64()),
                    "decided_ns": pa.array([a["decided_ns"] for a in pending.alerts], pa.int64()),
                    "acked_ns": pa.array(acked, pa.int64()),
                }
            )
            pq.write_table(alerts, self.run_dir / "alerts" / name)
            self.counts["alerts"] += len(pending.alerts)
        consumer.commit(offsets=[TP(tp.topic, 0, last + 1)], asynchronous=False)

    def _write_run(self, *, state: str, committed: int) -> dict[str, Any]:
        settings = asdict(self.settings)
        settings["start"] = self.settings.start.isoformat()
        document = {
            "dataset": self.paths.dataset,
            "run": self.settings.run,
            "state": state,
            "written_at": datetime.now().isoformat(timespec="seconds"),
            "settings": settings,
            "topics": {"transactions": self.topic, "alerts": self.alerts_topic},
            "partitions": {"transactions": TRANSACTION_PARTITIONS, "alerts": ALERT_PARTITIONS},
            "champion": {
                "run": self.champion.run,
                "operating_point": self.settings.operating_point,
                "threshold": self.threshold,
                "features": len(self.champion.columns),
            },
            "committed_offset": committed,
            "counts": self.counts,
            "timings_s": self.timings,
            "state_stats": self.engine.stats(),
            "rss_gib": _rss_gib(),
            "peak_rss_gib": _peak_rss_gib(),
            "machine": machine(),
        }
        (self.run_dir / "run.json").write_text(json.dumps(document, indent=2) + "\n", "utf-8")
        return document


def register_run(paths: DatasetPaths, role: str, run: str) -> None:
    """Record which run the write-up reads for a role (``gold/stream/report.json``)."""
    path = paths.stream_dir / "report.json"
    roles = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    roles[role] = run
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(roles, indent=2) + "\n", encoding="utf-8")


def split_bounds(paths: DatasetPaths, split: str = "test") -> tuple[datetime, datetime]:
    """The bounds of a split from ``gold/splits.json`` (no Spark)."""
    document = json.loads(paths.splits_file.read_text(encoding="utf-8"))
    cutoffs = document["cutoffs"]
    names = {
        "train": ("start", "validation_start"),
        "validation": ("validation_start", "test_start"),
        "test": ("test_start", "test_end"),
        "tail": ("test_end", "tail_end"),
    }
    low, high = names[split]
    return datetime.fromisoformat(cutoffs[low]), datetime.fromisoformat(cutoffs[high])


def write_replay(paths: DatasetPaths, result: dict[str, Any]) -> Path:
    """Keep a replay's summary next to the runs that consume it."""
    out = paths.stream_dir / "replays"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['topic']}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path
