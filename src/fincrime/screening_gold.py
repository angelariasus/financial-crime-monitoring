"""Screening of the AMLworld account holders, with synthetic names, as a gold table.

AMLworld entities carry placeholder names ("Corporation #33520"), which cannot be screened. To
show how screening hits enter the monitoring flow, a seeded fraction of the entities is given a
name from the screening bench's held-out part (``assign_names``):

- corporations and partnerships get company names, sole proprietorships and individuals person
  names;
- a small share (``listed_rate``) gets a perturbed listed name, another (``hard_rate``) a hard
  negative, the rest a population name.

**The assignment is synthetic**: it has nothing to do with the simulation, so a hit says nothing
about the entity's transactions; it only exercises the join. The silver tables are not touched:
``fincrime screen --dataset <name>`` writes ``gold/screening/`` with ``entities.parquet`` (one
row per screened entity: the synthetic name and its origin, the best hit, its score and
whether it alerts), ``accounts.parquet`` (the screening result of each account's holder, the
key the alert prioritisation joins on) and ``summary.json``.
"""

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths
from fincrime.names import ORGANIZATION, PERSON
from fincrime.screening import Screener, ScreeningIndex, queries_from_frame
from fincrime.screening_bench import BenchError, ScreeningPaths, load_config, load_inputs

COMPANY_TYPES = ("Corporation", "Partnership")
PERSON_TYPES = ("Sole Proprietorship", "Individual")


def assign_names(
    entities: pd.DataFrame,
    queries: pd.DataFrame,
    *,
    fraction: float,
    listed_rate: float,
    hard_rate: float,
    seed: int,
) -> pd.DataFrame:
    """Give ``fraction`` of the entities a held-out bench name (see the module docstring)."""
    rng = random.Random(seed)
    held = queries[queries["part"] == "held_out"]
    pools: dict[tuple[str, str], list[int]] = {}
    for kind in (ORGANIZATION, PERSON):
        same = held[held["kind"] == kind]
        pools[(kind, "listed")] = same.index[same["label"] == 1].tolist()
        pools[(kind, "hard")] = same.index[same["category"].str.startswith("hard_")].tolist()
        pools[(kind, "population")] = same.index[
            (same["label"] == 0) & ~same["category"].str.startswith("hard_")
        ].tolist()
    eligible = entities[entities["entity_type"].isin(COMPANY_TYPES + PERSON_TYPES)]
    eligible = eligible.sort_values("entity_id")
    chosen = sorted(rng.sample(range(len(eligible)), round(fraction * len(eligible))))
    rows = []
    for i in chosen:
        entity = eligible.iloc[i]
        kind = ORGANIZATION if entity["entity_type"] in COMPANY_TYPES else PERSON
        draw = rng.random()
        origin = (
            "listed"
            if draw < listed_rate
            else "hard"
            if draw < listed_rate + hard_rate
            else ("population")
        )
        pool = pools[(kind, origin)] or pools[(kind, "population")]
        query = held.loc[rng.choice(pool)]
        rows.append(
            {
                "entity_id": entity["entity_id"],
                "ibm_entity_type": entity["entity_type"],
                "name": query["name"],
                "kind": kind,
                "birth_year": query["birth_year"] if kind == PERSON else None,
                "country": query["country"],
                "name_origin": {"listed": "listed_variant", "hard": "hard_negative"}.get(
                    origin, "population"
                ),
                "bench_category": query["category"],
                "perturbation": query["perturbation"],
                "expected_list": query["source_list"] if query["label"] == 1 else None,
                "expected_uid": query["source_uid"] if query["label"] == 1 else None,
            }
        )
    frame = pd.DataFrame(rows)
    return frame.astype({"birth_year": "Int64", "expected_uid": "Int64"})


def screen_dataset(
    paths: DatasetPaths,
    *,
    fraction: float = 0.2,
    listed_rate: float = 0.002,
    hard_rate: float = 0.02,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, Any]:
    started = time.perf_counter()
    data_dir = paths.data_dir
    bench_queries = ScreeningPaths(data_dir).bench("queries")
    if not bench_queries.exists():
        raise BenchError(f"{bench_queries} not found; run: fincrime screening-bench")
    config = load_config(data_dir)
    queries = pq.read_table(bench_queries).to_pandas().set_index("query_id", drop=False)
    entities = pq.read_table(paths.silver("entities")).to_pandas()
    assigned = assign_names(
        entities,
        queries,
        fraction=fraction,
        listed_rate=listed_rate,
        hard_rate=hard_rate,
        seed=seed,
    )
    inputs = load_inputs(data_dir)
    index = ScreeningIndex(
        inputs["names"],
        inputs["entries"],
        include_weak_aliases=config.include_weak_aliases,
        max_key_postings=config.max_key_postings,
    )
    screener = Screener(index, config)
    pairs, seconds = screener.pair_frame(queries_from_frame(assigned), workers)
    best = screener.results(pairs)
    best = best[best["rank"] == 1].set_index("query")
    out = assigned.copy()
    position = np.arange(len(out))
    out["score"] = best["score"].reindex(position).fillna(0.0).to_numpy()
    out["alert"] = out["score"] >= config.threshold
    for column in ("list", "uid", "entity_type", "matched_name", "matched_name_type"):
        out[f"hit_{column}"] = best[column].reindex(position).to_numpy()
    out["hit_uid"] = out["hit_uid"].astype("Int64")
    out["threshold"] = config.threshold
    out["correct_hit"] = (
        out["expected_uid"].notna()
        & (out["hit_list"] == out["expected_list"])
        & (out["hit_uid"] == out["expected_uid"])
        & out["alert"]
    )

    accounts = pq.read_table(paths.silver("accounts"), columns=["bank_id", "account", "entity_id"])
    accounts = accounts.to_pandas().merge(
        out[["entity_id", "score", "alert", "name_origin"]], on="entity_id", how="inner"
    )
    accounts = accounts.rename(
        columns={
            "score": "screening_score",
            "alert": "screening_alert",
            "name_origin": "screening_name_origin",
        }
    )

    # How many transactions the alerting holders' accounts send or receive: the join the alert
    # prioritisation will make.
    alerted = accounts[accounts["screening_alert"]]
    keys = pa.table({"bank_id": alerted["bank_id"].astype("int32"), "account": alerted["account"]})
    transactions = ds.dataset(paths.silver("transactions"), format="parquet", partitioning="hive")
    touching = 0
    for side in ("sender", "receiver"):
        table = transactions.to_table(columns=[f"{side}_bank_id", f"{side}_account"])
        table = table.rename_columns(["bank_id", "account"])
        table = table.cast(pa.schema([("bank_id", pa.int32()), ("account", pa.string())]))
        touching += table.join(keys, ["bank_id", "account"], join_type="inner").num_rows

    out_dir = paths.gold_dir / "screening"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_dir / "entities.parquet")
    pq.write_table(
        pa.Table.from_pandas(accounts, preserve_index=False), out_dir / "accounts.parquet"
    )
    by_origin = out.groupby("name_origin").agg(
        entities=("entity_id", "size"), alerts=("alert", "sum"), correct=("correct_hit", "sum")
    )
    summary = {
        "dataset": paths.dataset,
        "synthetic": True,
        "settings": {
            "fraction": fraction,
            "listed_rate": listed_rate,
            "hard_rate": hard_rate,
            "seed": seed,
            "workers": workers,
        },
        "threshold": config.threshold,
        "entities_total": len(entities),
        "entities_screened": len(out),
        "screened_by_type": out["ibm_entity_type"].value_counts().to_dict(),
        "by_origin": {k: {c: int(v) for c, v in row.items()} for k, row in by_origin.iterrows()},
        "alerts": int(out["alert"].sum()),
        "alerts_per_10k": 10_000 * float(out["alert"].mean()) if len(out) else None,
        "accounts_screened": len(accounts),
        "accounts_alerted": int(accounts["screening_alert"].sum()),
        "transactions_touching_alerted_accounts": touching,
        "screen_seconds": round(seconds, 1),
        "names_per_second": len(out) / seconds if seconds else None,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def screen_file(data_dir: Path, source: Path, target: Path, workers: int = 1) -> dict[str, Any]:
    """Screen the names of a CSV file (a ``name`` column; optional ``kind``, ``birth_year``,
    ``country``) and write the best entries of each to ``target`` (Parquet or CSV)."""
    config = load_config(data_dir)
    frame = pd.read_csv(source, dtype=str, keep_default_na=False).replace("", None)
    if "name" not in frame:
        raise BenchError(f"{source} has no 'name' column")
    if "birth_year" in frame:
        frame["birth_year"] = pd.to_numeric(frame["birth_year"], errors="coerce").astype("Int64")
    inputs = load_inputs(data_dir)
    index = ScreeningIndex(
        inputs["names"],
        inputs["entries"],
        include_weak_aliases=config.include_weak_aliases,
        max_key_postings=config.max_key_postings,
    )
    screener = Screener(index, config)
    pairs, seconds = screener.pair_frame(queries_from_frame(frame), workers)
    best = screener.results(pairs)
    best = best.rename(columns={"query": "row"})
    best.insert(1, "query_name", frame["name"].to_numpy()[best["row"]])
    keep = [
        "row",
        "query_name",
        "rank",
        "score",
        "alert",
        "list",
        "uid",
        "entity_type",
        "matched_name",
        "matched_name_type",
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".csv":
        best[keep].to_csv(target, index=False)
    else:
        pq.write_table(pa.Table.from_pandas(best[keep], preserve_index=False), target)
    return {
        "names": len(frame),
        "alerts": int(best.loc[best["rank"] == 1, "alert"].sum()),
        "seconds": round(seconds, 2),
    }
