"""Charts and the written analysis, from the gold aggregates of one or more datasets.

``fincrime report --dataset HI-Small HI-Medium`` reads ``gold/profile/`` and
``gold/splits.json`` of each dataset (written by ``fincrime profile`` and ``fincrime splits``),
renders PNG charts into ``docs/figures/`` and writes ``docs/eda.md``. It reads only aggregates
(no transaction, account or entity appears in the output) and needs pandas and matplotlib, not
Spark. Every number in the write-up is computed from the aggregates on each run.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import DateFormatter

from fincrime.datasets import DatasetPaths

log = logging.getLogger(__name__)

# Colours (validated for colour-vision deficiency as categorical pairs on the light surface).
DATASET_COLORS = ("#2a78d6", "#eb6834")
LABEL_COLORS = {"licit": "#898781", "typed": "#6250d6", "untyped": "#1baf7a"}
LABEL_NAMES = {
    "licit": "licit",
    "typed": "laundering in a listed attempt",
    "untyped": "laundering in no attempt",
}
INK, SECONDARY, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)
PER = 10_000  # prevalence is shown as laundering transactions per 10,000
SOURCE_NOTE = "Source: IBM AMLworld (CDLA-Sharing-1.0); aggregates only."

FIGURES = (
    "daily_volume",
    "prevalence_by_format_and_currency",
    "amounts",
    "prevalence_by_segment",
    "typology_shapes",
    "payment_format_mix",
    "degree_distribution",
    "splits",
)


class MissingProfileError(FileNotFoundError):
    """A dataset has no gold profile or splits yet."""


@dataclass
class Profile:
    """The gold aggregates of one dataset."""

    dataset: str
    summary: dict[str, Any]
    splits: dict[str, Any]
    paths: DatasetPaths
    _tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._tables:
            self._tables[name] = pd.read_parquet(self.paths.profile_table(name))
        return self._tables[name]


def load_profile(data_dir: Path, dataset: str) -> Profile:
    paths = DatasetPaths(data_dir, dataset)
    for path, command in ((paths.profile_summary, "profile"), (paths.splits_file, "splits")):
        if not path.exists():
            raise MissingProfileError(
                f"{path} not found; run: fincrime {command} --dataset {dataset}"
            )
    summary = json.loads(paths.profile_summary.read_text(encoding="utf-8"))
    splits = json.loads(paths.splits_file.read_text(encoding="utf-8"))
    return Profile(dataset, summary, splits, paths)


# Chart helpers -------------------------------------------------------------------------------


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": SECONDARY,
            "axes.titlesize": 10,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 8,
        }
    )


def _figure(nrows: int, ncols: int, width: float, height: float, title: str):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.99, 0.005, SOURCE_NOTE, ha="right", va="bottom", fontsize=7, color=MUTED)
    return fig, axes


def _save(fig, path: Path) -> Path:
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=144)
    plt.close(fig)
    return path


def per_10k(laundering: Any, transactions: Any) -> Any:
    """Laundering per 10,000 transactions (array-friendly; nan where there are none)."""
    laundering = np.asarray(laundering, dtype=float)
    transactions = np.asarray(transactions, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(transactions > 0, PER * laundering / transactions, np.nan)


def _grouped_barh(ax, categories: Sequence[str], series: dict[str, Sequence[float]]) -> None:
    """Horizontal bars, one group per category and one bar per dataset, first category on top."""
    count = len(series)
    height = 0.8 / max(count, 1)
    positions = np.arange(len(categories))
    for i, (name, values) in enumerate(series.items()):
        offsets = positions - 0.4 + height * (i + 0.5)
        ax.barh(offsets, values, height=height * 0.9, color=DATASET_COLORS[i], label=name)
        # A zero bar is invisible: say it.
        for offset, value in zip(offsets, values, strict=True):
            if value == 0:
                ax.annotate(
                    "0",
                    (0, offset),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7,
                    color=SECONDARY,
                )
    ax.set_yticks(positions, categories)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


# Figures -------------------------------------------------------------------------------------


def figure_daily_volume(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        2, len(profiles), 5.2 * len(profiles), 6.2, f"Daily volume and laundering - {names}"
    )
    for col, profile in enumerate(profiles):
        days = profile.table("daily").sort_values("transaction_date")
        dates = pd.to_datetime(days["transaction_date"])
        top, bottom = axes[0][col], axes[1][col]
        colors = [DATASET_COLORS[col] if w else MUTED for w in days["in_window"]]
        top.bar(dates, days["transactions"] / 1e6, color=colors, width=0.8)
        top.set_title(f"{profile.dataset}: transactions per day (millions)", loc="left")
        bottom.bar(
            dates, per_10k(days["laundering"], days["transactions"]), color=colors, width=0.8
        )
        bottom.set_yscale("log")
        bottom.set_title(
            f"{profile.dataset}: laundering per {PER:,} transactions (log scale)", loc="left"
        )
        cut = profile.splits["cutoffs"]
        for ax in (top, bottom):
            for key, label, drop in (
                ("validation_start", "validation", -10),
                ("test_start", "test", -20),
            ):
                ax.axvline(datetime.fromisoformat(cut[key]), color=INK, linewidth=0.8)
                if ax is top:
                    ax.annotate(
                        label,
                        (datetime.fromisoformat(cut[key]), 1),
                        xycoords=("data", "axes fraction"),
                        xytext=(3, drop),
                        textcoords="offset points",
                        fontsize=7,
                        color=SECONDARY,
                    )
            if cut.get("window_end"):
                ax.axvline(datetime.fromisoformat(cut["window_end"]), color=MUTED, linewidth=0.8)
            ax.xaxis.set_major_formatter(DateFormatter("%m-%d"))
            ax.tick_params(axis="x", labelsize=7)
        top.annotate(
            "grey: after the documented period",
            (0.99, 0.9),
            xycoords="axes fraction",
            ha="right",
            fontsize=7,
            color=SECONDARY,
        )
    return _save(fig, path)


def figure_prevalence_by_format_and_currency(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        1,
        2,
        11,
        5.2,
        f"Laundering per {PER:,} transactions by payment format and currency - {names}",
    )
    for ax, table, key in (
        (axes[0][0], "payment_format", "payment_format"),
        (axes[0][1], "payment_currency", "payment_currency"),
    ):
        first = profiles[0].table(table)
        order = list(
            first.assign(p=per_10k(first["laundering"], first["transactions"])).sort_values(
                "p", ascending=False
            )[key]
        )
        series = {}
        for profile in profiles:
            df = profile.table(table).set_index(key).reindex(order)
            series[profile.dataset] = per_10k(df["laundering"], df["transactions"])
        _grouped_barh(ax, order, series)
        ax.set_xlabel(f"laundering per {PER:,} transactions")
        ax.set_title(
            "by payment format" if key == "payment_format" else "by payment currency", loc="left"
        )
    axes[0][0].legend(loc="lower right")
    return _save(fig, path)


def figure_amounts(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        1, len(profiles) + 1, 4.6 * (len(profiles) + 1), 4.4, f"Amounts in US dollars - {names}"
    )
    for col, profile in enumerate(profiles):
        ax = axes[0][col]
        hist = profile.table("amount_histogram")
        for label, color in LABEL_COLORS.items():
            rows = hist[hist["label"] == label].sort_values("log10_usd")
            if rows.empty:
                continue
            share = rows["transactions"] / rows["transactions"].sum()
            ax.plot(
                10 ** rows["log10_usd"],
                share * 100,
                color=color,
                linewidth=2,
                label=LABEL_NAMES[label],
            )
        ax.set_xscale("log")
        ax.set_xlabel("amount paid, US dollars (quarter-decade bins)")
        ax.set_ylabel("% of the group's transactions")
        ax.set_title(f"{profile.dataset}: distribution by label", loc="left")
    axes[0][0].legend(loc="upper left")
    ax = axes[0][-1]
    bands = profiles[0].table("amount_band").dropna(subset=["band"]).sort_values("band_index")
    order = list(bands["band"])
    series = {}
    for profile in profiles:
        df = profile.table("amount_band").dropna(subset=["band"]).set_index("band").reindex(order)
        series[profile.dataset] = per_10k(df["laundering"], df["transactions"])
    _grouped_barh(ax, order, series)
    ax.set_xlabel(f"laundering per {PER:,} transactions")
    ax.set_title("prevalence by amount band (USD)", loc="left")
    ax.legend(loc="upper right")
    return _save(fig, path)


def segments(profile: Profile) -> list[tuple[str, int, int]]:
    """(segment, transactions, laundering) for the segment chart."""
    rows: list[tuple[str, int, int]] = []
    selfs = profile.table("self_transfers").groupby("is_self")[["transactions", "laundering"]].sum()
    for flag, name in ((True, "self-transfer"), (False, "to another account")):
        if flag in selfs.index:
            rows.append((name, *selfs.loc[flag].astype(int)))
    pairs = (
        profile.table("currency_pair")
        .groupby("cross_currency")[["transactions", "laundering"]]
        .sum()
    )
    for flag, name in ((False, "same currency"), (True, "currency changes in the transfer")):
        if flag in pairs.index:
            rows.append((name, *pairs.loc[flag].astype(int)))
    for _, r in profile.table("bank_route").iterrows():
        rows.append((f"route: {r['route']}", int(r["transactions"]), int(r["laundering"])))
    hubs = profile.table("hub_involvement")
    touching = hubs[hubs["sender_hub"] | hubs["receiver_hub"]]
    others = hubs[~(hubs["sender_hub"] | hubs["receiver_hub"])]
    minimum = profile.summary["graph"]["hub_min_accounts"]
    rows.append(
        (
            f"touches an entity with >= {minimum} accounts",
            int(touching["transactions"].sum()),
            int(touching["laundering"].sum()),
        )
    )
    rows.append(
        (
            "touches no such entity",
            int(others["transactions"].sum()),
            int(others["laundering"].sum()),
        )
    )
    senders = profile.table("high_degree_senders")
    degree = profile.summary["graph"]["high_degree"]
    for flag, name in (
        (True, f"sender has >= {degree:,} counterparties"),
        (False, f"sender has fewer than {degree:,}"),
    ):
        part = senders[senders["high_degree_sender"] == flag]
        rows.append((name, int(part["transactions"].sum()), int(part["laundering"].sum())))
    return rows


def figure_prevalence_by_segment(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(1, 1, 9, 5.6, f"Laundering per {PER:,} transactions by segment - {names}")
    ax = axes[0][0]
    order = [name for name, _, _ in segments(profiles[0])]
    series = {}
    for profile in profiles:
        values = {name: (n, k) for name, n, k in segments(profile)}
        series[profile.dataset] = [
            per_10k(values[o][1], values[o][0]) if o in values else np.nan for o in order
        ]
    _grouped_barh(ax, order, series)
    ax.set_xlabel(f"laundering per {PER:,} transactions")
    ax.legend(loc="lower right")
    return _save(fig, path)


def figure_typology_shapes(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        2, 2, 11, 7.6, f"Laundering attempts by typology (median and quartiles) - {names}"
    )
    panels = (
        ("transactions_per_attempt_q", "transactions per attempt"),
        ("accounts_q", "distinct accounts per attempt"),
        ("duration_hours_q", "hours from first to last transaction"),
        ("cross_bank_hop_share", "share of hops between two banks"),
    )
    order = sorted(profiles[0].table("typologies")["typology"])
    for ax, (column, title) in zip(axes.flat, panels, strict=True):
        count = len(profiles)
        height = 0.8 / count
        positions = np.arange(len(order))
        for i, profile in enumerate(profiles):
            df = profile.table("typologies").set_index("typology").reindex(order)
            offsets = positions - 0.4 + height * (i + 0.5)
            if column.endswith("_q"):
                q = np.vstack([np.asarray(v, dtype=float) for v in df[column]])
                ax.barh(
                    offsets,
                    q[:, 1],
                    height=height * 0.9,
                    color=DATASET_COLORS[i],
                    label=profile.dataset,
                )
                ax.errorbar(
                    q[:, 1],
                    offsets,
                    xerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]],
                    fmt="none",
                    ecolor=INK,
                    elinewidth=0.8,
                    capsize=2,
                )
            else:
                ax.barh(
                    offsets,
                    df[column] * 100,
                    height=height * 0.9,
                    color=DATASET_COLORS[i],
                    label=profile.dataset,
                )
        ax.set_yticks(positions, order)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
        if column == "cross_bank_hop_share":
            ax.set_xlabel("% of the typology's transactions")
    axes[0][0].legend(loc="lower right")
    return _save(fig, path)


def _format_mix(profile: Profile) -> pd.DataFrame:
    """Share of each group's transactions by payment format; rows: licit, untyped, typologies."""
    mix = profile.table("label_payment_format").pivot_table(
        index="group", columns="payment_format", values="transactions", aggfunc="sum", fill_value=0
    )
    rows = [g for g in ("licit", "untyped") if g in mix.index] + sorted(
        g for g in mix.index if g not in ("licit", "untyped", "typed")
    )
    mix = mix.reindex(rows)
    return mix.div(mix.sum(axis=1), axis=0)


def figure_payment_format_mix(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        1,
        len(profiles),
        6 * len(profiles),
        4.8,
        f"Payment format mix by group (% of the row) - {names}",
    )
    columns = sorted(set().union(*(set(_format_mix(p).columns) for p in profiles)))
    for ax, profile in zip(axes[0], profiles, strict=True):
        mix = _format_mix(profile).reindex(columns=columns, fill_value=0)
        ax.imshow(mix.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
        labels = [LABEL_NAMES.get(g, g) if g in ("licit", "untyped") else g for g in mix.index]
        ax.set_yticks(range(len(mix.index)), labels)
        ax.grid(False)
        for (i, j), value in np.ndenumerate(mix.to_numpy()):
            if value >= 0.005:
                ax.text(
                    j,
                    i,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if value > 0.55 else INK,
                )
        ax.set_title(profile.dataset, loc="left")
    return _save(fig, path)


def _ccdf(degrees: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Share of accounts with degree >= k, for k >= 1."""
    rows = degrees[degrees["degree"] >= 1].sort_values("degree")
    counts = rows[column].to_numpy(dtype=float)
    total = degrees[column].sum()
    if not total:
        return np.array([]), np.array([])
    tail = counts[::-1].cumsum()[::-1] / total
    return rows["degree"].to_numpy(), tail


def figure_degree_distribution(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        len(profiles), 2, 10, 3.6 * len(profiles), f"Distinct counterparties per account - {names}"
    )
    for row, profile in enumerate(profiles):
        table = profile.table("degree_distribution").copy()
        table["licit_accounts"] = table["accounts"] - table["laundering_accounts"]
        for col, direction in enumerate(("in", "out")):
            ax = axes[row][col]
            degrees = table[table["direction"] == direction]
            for column, label, color in (
                ("licit_accounts", "accounts without laundering", LABEL_COLORS["licit"]),
                ("laundering_accounts", "accounts with laundering", LABEL_COLORS["typed"]),
            ):
                x, y = _ccdf(degrees, column)
                if len(x):
                    ax.step(x, y, where="post", color=color, linewidth=2, label=label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            word = "senders" if direction == "in" else "receivers"
            ax.set_title(f"{profile.dataset}: {direction}-degree (distinct {word})", loc="left")
            ax.set_xlabel("degree k")
            ax.set_ylabel("share with degree >= k")
    axes[0][0].legend(loc="lower left")
    return _save(fig, path)


def figure_splits(profiles: Sequence[Profile], path: Path) -> Path:
    names = ", ".join(p.dataset for p in profiles)
    fig, axes = _figure(
        1, 2, 11, 4.4, f"Temporal split: laundering per {PER:,} transactions - {names}"
    )
    ax = axes[0][0]
    order = ["train", "validation", "test", "tail"]
    series = {}
    for profile in profiles:
        by = {s["split"]: s for s in profile.splits["splits"]}
        series[profile.dataset] = [
            per_10k(by[o]["laundering"], by[o]["transactions"]) if o in by else np.nan
            for o in order
        ]
    _grouped_barh(ax, order, series)
    ax.set_xscale("log")
    ax.set_xlabel(f"laundering per {PER:,} transactions (log scale)")
    ax.set_title("by split (tail kept apart)", loc="left")
    ax.legend(loc="upper right")
    ax = axes[0][1]
    policies = ["separate", "drop", "test"]
    labels = ["tail apart (chosen)", "tail dropped", "tail kept in test"]
    series = {}
    for profile in profiles:
        options = {o["tail_policy"]: o["splits"]["test"] for o in profile.splits["tail_options"]}
        series[profile.dataset] = [
            per_10k(options[p]["laundering"], options[p]["transactions"]) for p in policies
        ]
    _grouped_barh(ax, labels, series)
    ax.set_xlabel(f"test laundering per {PER:,} transactions")
    ax.set_title("test prevalence under each tail policy", loc="left")
    return _save(fig, path)


FIGURE_BUILDERS = {
    "daily_volume": figure_daily_volume,
    "prevalence_by_format_and_currency": figure_prevalence_by_format_and_currency,
    "amounts": figure_amounts,
    "prevalence_by_segment": figure_prevalence_by_segment,
    "typology_shapes": figure_typology_shapes,
    "payment_format_mix": figure_payment_format_mix,
    "degree_distribution": figure_degree_distribution,
    "splits": figure_splits,
}


def render_report(data_dir: Path, datasets: Sequence[str], docs_dir: Path) -> list[Path]:
    """Render every figure and ``eda.md`` for ``datasets``; return the files written."""
    # Imported here: the write-up builds on this module's profiles and helpers.
    from fincrime.writeup import write_eda

    profiles = [load_profile(data_dir, dataset) for dataset in dict.fromkeys(datasets)]
    _style()
    written = []
    for name in FIGURES:
        written.append(FIGURE_BUILDERS[name](profiles, docs_dir / "figures" / f"{name}.png"))
        log.info("wrote %s", written[-1])
    written.append(write_eda(profiles, docs_dir / "eda.md"))
    return written
