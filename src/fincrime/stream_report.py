"""Aggregates, charts and ``docs/streaming.md`` of the streaming runs.

``summarise_run`` reduces one run of ``fincrime stream-score`` to ``summary.json`` in its
directory: latency percentiles and histograms (from the parts' timestamps), throughput, the
consumer lag, memory and throughput over time (from ``samples.jsonl``), the alerts by reason,
the state's size and the machine. ``fincrime stream-report --dataset HI-Small HI-Medium`` reads,
for each dataset, the runs named in ``gold/stream/report.json`` (a ``throughput`` run of an
unpaced replay, with its ``parity.json``, and a ``latency`` run of a paced one), and writes
``docs/figures/streaming_*.png`` and ``docs/streaming.md``. Only aggregates reach the output:
no transaction, account or score.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from fincrime.datasets import DatasetPaths
from fincrime.report import INK, MUTED, SECONDARY, _figure, _style

STREAM_FIGURES = (
    "streaming_architecture",
    "streaming_latency",
    "streaming_throughput",
    "streaming_parity",
)
PERCENTILES = (50, 90, 95, 99, 99.9)
DATASET_COLORS = {"HI-Small": "#2a78d6", "HI-Medium": "#eb6834"}
SERIES_POINTS = 400


class MissingStreamRunError(FileNotFoundError):
    """A dataset has no streaming run of a role yet."""


# Summaries of one run --------------------------------------------------------------------------


def _distribution(ms: np.ndarray) -> dict[str, Any]:
    ms = np.asarray(ms, dtype=np.float64)
    ms = ms[np.isfinite(ms)]
    if len(ms) == 0:
        return {"count": 0}
    edges = np.logspace(-1, 7, 81)
    counts, _ = np.histogram(np.clip(ms, edges[0], edges[-1]), bins=edges)
    return {
        "count": len(ms),
        "mean_ms": float(ms.mean()),
        "max_ms": float(ms.max()),
        "percentiles_ms": {f"p{p:g}": float(np.percentile(ms, p)) for p in PERCENTILES},
        "histogram": {"edges_ms": edges.tolist(), "counts": counts.tolist()},
    }


def _downsample(rows: list[dict[str, Any]], n: int = SERIES_POINTS) -> list[dict[str, Any]]:
    if len(rows) <= n:
        return rows
    keep = np.unique(np.linspace(0, len(rows) - 1, n).round().astype(int))
    return [rows[i] for i in keep]


def summarise_run(paths: DatasetPaths, run: str) -> dict[str, Any]:
    """Write and return ``summary.json`` of a streaming run."""
    run_dir = paths.stream_run_dir(run)
    document = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    parts = sorted((run_dir / "scores").glob("part-*.parquet"))
    columns = ["produced_ns", "consumed_ns", "decided_ns", "minute"]
    table = pa.concat_tables(pq.read_table(p, columns=columns) for p in parts)
    produced = table.column("produced_ns").to_numpy()
    consumed = table.column("consumed_ns").to_numpy()
    decided = table.column("decided_ns").to_numpy()
    minutes = table.column("minute").to_numpy()
    seconds = (decided.max() - consumed.min()) / 1e9
    summary: dict[str, Any] = {
        "dataset": paths.dataset,
        "run": run,
        "transactions": len(decided),
        "event_minutes": int(minutes.max() - minutes.min() + 1),
        "first_minute": int(minutes.min()),
        "scoring_seconds": float(seconds),
        "transactions_per_second": float(len(decided) / seconds) if seconds > 0 else None,
        "latency": {
            "produced_to_decided": _distribution((decided - produced) / 1e6),
            "produced_to_consumed": _distribution((consumed - produced) / 1e6),
            "consumed_to_decided": _distribution((decided - consumed) / 1e6),
        },
    }
    alert_parts = sorted((run_dir / "alerts").glob("part-*.parquet"))
    if alert_parts:
        alerts = pa.concat_tables(pq.read_table(p) for p in alert_parts)
        a_produced = alerts.column("produced_ns").to_numpy()
        acked = alerts.column("acked_ns").to_numpy(zero_copy_only=False).astype(np.float64)
        model = alerts.column("model").to_numpy(zero_copy_only=False)
        by_rule: dict[str, int] = {}
        for rules in alerts.column("rules").to_pylist():
            for rule in rules:
                by_rule[rule] = by_rule.get(rule, 0) + 1
        summary["alerts"] = {
            "count": alerts.num_rows,
            "model": int(model.sum()),
            "rules_only": int(
                sum(
                    1
                    for m, r in zip(model, alerts.column("rules").to_pylist(), strict=True)
                    if not m and r
                )
            ),
            "by_rule": dict(sorted(by_rule.items())),
            "per_10k": float(alerts.num_rows / len(decided) * 1e4) if len(decided) else None,
            "produced_to_acked": _distribution((acked - a_produced) / 1e6),
        }
    samples_path = run_dir / "samples.jsonl"
    rows = []
    if samples_path.exists():
        raw = [json.loads(line) for line in samples_path.read_text("utf-8").splitlines() if line]
        if raw:
            t0 = raw[0]["wall_ns"]
            previous = None
            for sample in raw:
                rate = None
                if previous is not None and sample["wall_ns"] > previous["wall_ns"]:
                    rate = (sample["scored"] - previous["scored"]) / (
                        (sample["wall_ns"] - previous["wall_ns"]) / 1e9
                    )
                rows.append(
                    {
                        "t_s": (sample["wall_ns"] - t0) / 1e9,
                        "scored": sample["scored"],
                        "lag": sample["lag"],
                        "rss_gib": sample["rss_gib"],
                        "rate": rate,
                    }
                )
                previous = sample
    lags = [r["lag"] for r in rows]
    rss = [r["rss_gib"] for r in rows if r["rss_gib"] is not None]
    summary["lag"] = {"max": max(lags) if lags else None, "final": lags[-1] if lags else None}
    summary["memory"] = {
        "rss_max_gib": max(rss) if rss else None,
        "peak_rss_gib": document.get("peak_rss_gib"),
        "state": document.get("state_stats"),
    }
    summary["series"] = _downsample(rows)
    summary["counts"] = document["counts"]
    summary["timings_s"] = document["timings_s"]
    summary["machine"] = document.get("machine")
    summary["settings"] = document["settings"]
    summary["champion"] = document["champion"]
    summary["topics"] = document["topics"]
    summary["partitions"] = document["partitions"]
    replay = paths.stream_dir / "replays" / f"{document['topics']['transactions']}.json"
    summary["replay"] = json.loads(replay.read_text("utf-8")) if replay.exists() else None
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


# Loading ---------------------------------------------------------------------------------------


@dataclass
class StreamResult:
    dataset: str
    throughput: dict[str, Any]
    latency: dict[str, Any] | None
    parity: dict[str, Any]
    side: dict[str, Any]
    features: dict[str, Any]
    restart: dict[str, Any] | None = None


def load_stream_result(data_dir: Path, dataset: str) -> StreamResult:
    paths = DatasetPaths(data_dir, dataset)
    roles_file = paths.stream_dir / "report.json"
    if not roles_file.exists():
        raise MissingStreamRunError(
            f"{roles_file} not found; run: fincrime stream-score --dataset {dataset} --role ..."
        )
    roles = json.loads(roles_file.read_text(encoding="utf-8"))
    if "throughput" not in roles:
        raise MissingStreamRunError(f"no throughput run of {dataset} in {roles_file}")

    def summary(run: str) -> dict[str, Any]:
        path = paths.stream_run_dir(run) / "summary.json"
        if not path.exists():
            return summarise_run(paths, run)
        return json.loads(path.read_text(encoding="utf-8"))

    parity_file = paths.stream_run_dir(roles["throughput"]) / "parity.json"
    if not parity_file.exists():
        raise MissingStreamRunError(
            f"{parity_file} not found; run: fincrime stream-parity --dataset {dataset}"
            f" --run {roles['throughput']}"
        )
    latency_parity = None
    if "latency" in roles:
        latency_file = paths.stream_run_dir(roles["latency"]) / "parity.json"
        if latency_file.exists():
            latency_parity = json.loads(latency_file.read_text(encoding="utf-8"))["summary"]
    latency = summary(roles["latency"]) if "latency" in roles else None
    if latency is not None:
        latency["parity_summary"] = latency_parity
    restart = None
    if "restart" in roles:
        run_dir = paths.stream_run_dir(roles["restart"])
        restart = {
            "run": json.loads((run_dir / "run.json").read_text(encoding="utf-8")),
            "resumes": [
                json.loads(line)
                for line in (run_dir / "resumes.jsonl").read_text("utf-8").splitlines()
                if line
            ]
            if (run_dir / "resumes.jsonl").exists()
            else [],
            "parity": json.loads((run_dir / "parity.json").read_text("utf-8"))["summary"]
            if (run_dir / "parity.json").exists()
            else None,
        }
    return StreamResult(
        dataset,
        summary(roles["throughput"]),
        latency,
        json.loads(parity_file.read_text(encoding="utf-8")),
        json.loads((paths.stream_side_dir / "side.json").read_text(encoding="utf-8")),
        json.loads(paths.features_file.read_text(encoding="utf-8")),
        restart,
    )


# Figures -----------------------------------------------------------------------------------


def _save(fig, path: Path) -> Path:
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=144)
    plt.close(fig)
    return path


def architecture_figure(path: Path) -> Path:
    """The pipeline as boxes and arrows (no data)."""
    fig, axes = _figure(1, 1, 10.5, 4.6, "Online scoring: from silver replay to alerts")
    ax = axes[0][0]
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")
    boxes = {
        "silver": (1, 27, 15, 12, "silver\ntransactions\n(Parquet)"),
        "producer": (20, 27, 15, 12, "stream-produce\nevent-time order,\nno label"),
        "topic": (39, 27, 17, 12, "transactions.<ds>\n1 partition\n(Kafka, KRaft)"),
        "scorer": (
            60,
            25,
            19,
            16,
            "stream-score\nonline state\n+ LightGBM champion\n+ transaction rules",
        ),
        "alerts": (83, 30, 16, 9, "alerts.<ds>\n3 partitions"),
        "sink": (83, 17, 16, 9, "Parquet parts\nscores, features,\nalerts"),
        "side": (
            58,
            2,
            23,
            13,
            "nightly batch (Spark)\nrates, high-degree segment,"
            "\nsnapshot graphs,\naccount rule candidates",
        ),
        "warm": (
            20,
            4,
            32,
            10,
            "state built from silver before the range"
            "\n(then the topic up to the\ncommitted offset after a restart)",
        ),
    }
    for _, (x, y, w, h, text) in boxes.items():
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.4,rounding_size=1.2",
                facecolor="#f2f1ec",
                edgecolor=MUTED,
                linewidth=0.8,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=INK)

    def arrow(a, b, label=None, color=SECONDARY, dashed=False, side=False):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=10,
                color=color,
                linewidth=1.0,
                linestyle="--" if dashed else "-",
            )
        )
        if label:
            ax.text(
                (a[0] + b[0]) / 2 + (1.0 if side else 0.0),
                (a[1] + b[1]) / 2 + (0.0 if side else 1.3),
                label,
                ha="left" if side else "center",
                fontsize=6.5,
                color=MUTED,
            )

    arrow((16.5, 33), (19.5, 33))
    arrow((35.5, 33), (38.5, 33), "key: sender")
    arrow((56.5, 33), (59.5, 33))
    arrow((79.5, 35), (82.5, 35), "score or rule")
    arrow((79.5, 29), (82.5, 22))
    arrow((69.5, 15.5), (69.5, 24.5), "published at midnight", dashed=True, side=True)
    arrow((52.5, 9), (64, 24.5), dashed=True)
    return _save(fig, path)


def latency_figure(results: Sequence[StreamResult], path: Path) -> Path:
    fig, axes = _figure(
        1, 2, 10.5, 3.8, "Latency: produced to decided, and to the alert acknowledged"
    )
    for k, key in enumerate(("decided", "alert")):
        ax = axes[0][k]
        for r in results:
            run = r.latency or r.throughput
            dist = (
                run["latency"]["produced_to_decided"]
                if key == "decided"
                else (run.get("alerts") or {}).get("produced_to_acked", {"count": 0})
            )
            if not dist.get("count"):
                continue
            edges = np.asarray(dist["histogram"]["edges_ms"])
            counts = np.asarray(dist["histogram"]["counts"], dtype=float)
            cdf = np.cumsum(counts) / counts.sum()
            label = f"{r.dataset} (x{run['settings'].get('speedup') or _speedup(run):g})"
            ax.step(
                edges[1:], cdf, where="post", color=DATASET_COLORS.get(r.dataset, INK), label=label
            )
            p99 = dist["percentiles_ms"]["p99"]
            ax.axvline(p99, color=DATASET_COLORS.get(r.dataset, INK), linewidth=0.7, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlim(1, 1e4)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("milliseconds (log scale); dotted: p99")
        ax.set_ylabel("share of transactions" if key == "decided" else "share of alerts")
        ax.set_title(
            "every transaction, produced to scored"
            if key == "decided"
            else "alerts, produced to acknowledged by the broker"
        )
        ax.legend(loc="lower right")
    return _save(fig, path)


def _speedup(run: dict[str, Any]) -> float:
    replay = run.get("replay") or {}
    return float(replay.get("speedup") or 0)


def throughput_figure(results: Sequence[StreamResult], path: Path) -> Path:
    fig, axes = _figure(3, 1, 10.5, 7.2, "Unpaced replay: throughput, consumer lag and memory")
    for r in results:
        series = r.throughput["series"]
        # Up to the last sample that scored something: the quiet period before the scorer stops
        # is not throughput.
        last = max(
            (i for i, x in enumerate(series) if i == 0 or x["scored"] > series[i - 1]["scored"]),
            default=0,
        )
        series = series[: last + 1]
        t = np.array([s["t_s"] for s in series]) / 60
        color = DATASET_COLORS.get(r.dataset, INK)
        rate = np.array([np.nan if s["rate"] is None else s["rate"] for s in series])
        axes[0][0].plot(t, rate, color=color, linewidth=0.9, label=r.dataset)
        axes[1][0].plot(t, [s["lag"] / 1e6 for s in series], color=color, linewidth=0.9)
        axes[2][0].plot(t, [s["rss_gib"] for s in series], color=color, linewidth=0.9)
    axes[0][0].set_ylabel("transactions / s")
    axes[0][0].legend(loc="upper right")
    axes[1][0].set_ylabel("lag (M messages)")
    axes[2][0].set_ylabel("scorer RSS (GiB)")
    axes[2][0].set_xlabel("minutes since the first poll")
    for row in axes:
        row[0].set_ylim(bottom=0)
    return _save(fig, path)


GROUP_ORDER = ("own", "history", "pair", "pattern", "graph", "rules", "segment")


def group_parity(r: StreamResult) -> dict[str, dict[str, int]]:
    out = {}
    for group in GROUP_ORDER:
        names = r.features["groups"].get(group, [])
        rows = [r.parity["features"][n] for n in names if n in r.parity["features"]]
        out[group] = {
            "features": len(rows),
            "values": sum(x["rows"] for x in rows),
            "exact": sum(x["exact"] for x in rows),
            "within": sum(x["within_tolerance"] for x in rows),
            "beyond": sum(x["beyond_tolerance"] + x["nan_one_side"] for x in rows),
        }
    return out


def parity_figure(results: Sequence[StreamResult], path: Path) -> Path:
    fig, axes = _figure(
        1, len(results), 10.5, 3.6, "Batch against streaming: values not bit-for-bit equal"
    )
    for k, r in enumerate(results):
        ax = axes[0][k]
        groups = group_parity(r)
        x = np.arange(len(GROUP_ORDER))
        inexact = [
            (g["values"] - g["exact"]) / g["values"] * 1e6 if g["values"] else 0
            for g in groups.values()
        ]
        beyond = [g["beyond"] / g["values"] * 1e6 if g["values"] else 0 for g in groups.values()]
        ax.bar(x - 0.2, inexact, 0.4, color="#9bbfe8", label="not bit for bit")
        ax.bar(x + 0.2, beyond, 0.4, color="#eb6834", label="beyond tolerance")
        for i, g in enumerate(groups.values()):
            for dx, count, height in (
                (-0.2, g["values"] - g["exact"], inexact[i]),
                (0.2, g["beyond"], beyond[i]),
            ):
                if count:
                    ax.text(
                        i + dx, height * 1.4, f"{count:,}", ha="center", va="bottom", fontsize=6
                    )
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(0, 10_000)
        ax.set_xticks(x, GROUP_ORDER, rotation=0, fontsize=7.5)
        ax.set_ylabel("per million values (count on the bar)")
        ax.set_title(f"{r.dataset}: {r.parity['summary']['transactions']:,} transactions")
        if k == 0:
            ax.legend(loc="upper right")
    return _save(fig, path)


def render_stream_report(data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> list[Path]:
    from fincrime.stream_writeup import write_stream_doc

    _style()
    results = [load_stream_result(data_dir, d) for d in datasets]
    figures = docs_dir / "figures"
    written = [
        architecture_figure(figures / "streaming_architecture.png"),
        latency_figure(results, figures / "streaming_latency.png"),
        throughput_figure(results, figures / "streaming_throughput.png"),
        parity_figure(results, figures / "streaming_parity.png"),
    ]
    written.append(write_stream_doc(results, docs_dir / "streaming.md"))
    return written
