"""Detectors aimed at untyped laundering, chosen on validation and read on test once.

*Untyped* laundering is labelled as laundering but listed in no attempt of the patterns file
(about a third of the positives). The champion ranks it far below the typed kind
(``docs/validation.md``, VAL-01). ``fincrime untyped --dataset <name>`` tries the detectors a
bank could aim at it and writes ``gold/untyped/untyped.json``:

* ``champion``: the champion's own score, for reference;
* ``dedicated``: LightGBM with the champion's hyperparameters on the same features, trained on
  untyped laundering against licit transactions (typed laundering left out of train) and stopped
  early on validation;
* ``hub_corridor``: a rule on the high-degree senders that the exploratory analysis found to
  send a third of the untyped laundering, paying by Cash, Cheque, Credit Card or Bitcoin;
* ``watch_list``: a rule on accounts with laundering confirmed in train, as a bank's case
  history would mark them (either end of the transfer).

Every detector is measured on untyped laundering against licit transactions (typed laundering
left out): a ranking by its PR-AUC and its precision and recall at the volumes of ``VOLUMES``
alerts per 10,000 transactions, a rule by the precision and recall of the alerts it raises.
**The choice is made on validation only**: a detector would join the case queue if, at a volume
within ``ADOPTION_MAX_VOLUME`` per 10,000, its validation precision reached the champion's at its
``budget_100`` operating point on all laundering on validation, the least productive alerts the
queue already opens. Test is read once, after that choice, for every detector.
"""

import json
import logging
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from fincrime import metrics
from fincrime.datasets import DatasetPaths
from fincrime.features import read_feature_spec
from fincrime.model import BATCH_ROWS, Labels, load_split, model_spec
from fincrime.splits import TEST, TRAIN, VALIDATION, read_cutoffs

log = logging.getLogger(__name__)

VOLUMES = (1, 2, 5, 10, 20, 50, 100)
ADOPTION_MAX_VOLUME = 10
CORRIDOR_FORMATS = ("Cash", "Cheque", "Credit Card", "Bitcoin")
DETECTORS = ("champion", "dedicated", "hub_corridor", "watch_list")
MAX_ROUNDS = 2000
PATIENCE = 200


class UntypedError(RuntimeError):
    """The untyped detectors cannot be evaluated (no champion, no features)."""


def untyped_dir(paths: DatasetPaths) -> Path:
    return paths.gold_dir / "untyped"


def _champion(paths: DatasetPaths) -> tuple[str, dict[str, Any]]:
    if not paths.latest_model_file.exists():
        raise UntypedError("no champion: run fincrime train first")
    run = json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]
    document = json.loads((paths.model_run_dir(run) / "metrics.json").read_text("utf-8"))
    return run, document


def _batches(
    paths: DatasetPaths, split: str, names: Sequence[str]
) -> Iterator[tuple[pa.Array, np.ndarray]]:
    location = paths.features_table / f"split={split}"
    dataset = pds.dataset(location, format="parquet")
    for batch in dataset.to_batches(columns=["transaction_id", *names], batch_size=BATCH_ROWS):
        if batch.num_rows == 0:
            continue
        X = np.empty((batch.num_rows, len(names)), dtype=np.float32)
        for j in range(len(names)):
            X[:, j] = batch.column(j + 1).to_numpy(zero_copy_only=False)
        yield batch.column(0), X


def _bounds(paths: DatasetPaths, split: str) -> tuple[datetime, datetime]:
    c = read_cutoffs(paths)
    return {
        TRAIN: (c.start, c.validation_start),
        VALIDATION: (c.validation_start, c.test_start),
        TEST: (c.test_start, c.test_end),
    }[split]


def _account_keys(
    paths: DatasetPaths, split: str, split_ids: pa.Array
) -> tuple[pa.Array, pa.Array]:
    """Sender and receiver keys (``bank:account``) of the split's transactions, aligned."""
    start, end = _bounds(paths, split)
    table = pq.read_table(
        paths.silver("transactions"),
        columns=[
            "transaction_id",
            "sender_bank_id",
            "sender_account",
            "receiver_bank_id",
            "receiver_account",
        ],
        filters=[("timestamp", ">=", start), ("timestamp", "<", end)],
    )
    at = pc.index_in(split_ids, value_set=table["transaction_id"])
    if at.null_count:
        raise UntypedError("transactions of the features table missing from silver")

    def key(bank: str, account: str) -> pa.Array:
        joined = pc.binary_join_element_wise(pc.cast(table[bank], pa.string()), table[account], ":")
        return pc.take(joined, at)

    return key("sender_bank_id", "sender_account"), key("receiver_bank_id", "receiver_account")


def _train_launderers(paths: DatasetPaths, labels: Labels) -> pa.Array:
    """Accounts at either end of a laundering transaction of train."""
    _, start = _bounds(paths, TRAIN)
    table = pq.read_table(
        paths.silver("transactions"),
        columns=[
            "transaction_id",
            "timestamp",
            "sender_bank_id",
            "sender_account",
            "receiver_bank_id",
            "receiver_account",
        ],
        filters=[("is_laundering", "==", True)],
    )
    table = table.filter(pc.less(table["timestamp"], pa.scalar(start, table["timestamp"].type)))
    sides = []
    for bank, account in (
        ("sender_bank_id", "sender_account"),
        ("receiver_bank_id", "receiver_account"),
    ):
        sides.append(
            pc.binary_join_element_wise(pc.cast(table[bank], pa.string()), table[account], ":")
        )
    return pc.unique(pa.concat_arrays([s.combine_chunks() for s in sides]))


def volume_points(y: np.ndarray, s: np.ndarray) -> dict[str, dict[str, Any]]:
    """Precision and recall of the top ``v`` per 10,000 of the ranking, for each volume."""
    order = np.argsort(-s, kind="stable")
    positives = max(int(y.sum()), 1)
    out = {}
    for v in VOLUMES:
        k = max(1, round(len(y) * v / 10_000))
        hits = int(y[order[:k]].sum())
        out[str(v)] = {
            "alerts": k,
            "hits": hits,
            "precision": hits / k,
            "recall": hits / positives,
        }
    return out


def rule_point(y: np.ndarray, flagged: np.ndarray) -> dict[str, Any]:
    alerts = int(flagged.sum())
    hits = int(y[flagged].sum())
    return {
        "alerts": alerts,
        "per_10k": alerts / max(len(y), 1) * 10_000,
        "hits": hits,
        "precision": hits / alerts if alerts else None,
        "recall": hits / max(int(y.sum()), 1),
    }


def _rank_summary(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    return {
        "pr_auc": metrics.average_precision(y, s),
        "roc_auc": metrics.roc_auc(y, s),
        "volumes": volume_points(y, s),
    }


def _fit_dedicated(
    paths: DatasetPaths,
    names: Sequence[str],
    categorical: Sequence[str],
    labels: Labels,
    params: dict[str, Any],
    negative_rate: float,
    validation_negative_rate: float,
) -> lgb.Booster:
    """Untyped laundering against licit, typed laundering left out, stopped on validation."""
    data = {}
    for split, rate in ((TRAIN, negative_rate), (VALIDATION, validation_negative_rate)):
        rows = load_split(paths, split, names, labels, rate)
        typed = pc.is_in(pa.array(rows.ids), value_set=labels.typed).to_numpy(zero_copy_only=False)
        keep = ~typed
        data[split] = (rows.X[keep], rows.y[keep])
        del rows
    cats = [c for c in categorical if c in names]
    train = lgb.Dataset(
        data[TRAIN][0],
        label=data[TRAIN][1],
        feature_name=list(names),
        categorical_feature=cats,
        params={"max_bin": params.get("max_bin", 255), "feature_pre_filter": False},
    )
    stop = lgb.Dataset(data[VALIDATION][0], label=data[VALIDATION][1], reference=train)
    return lgb.train(
        params,
        train,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[stop],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )


def evaluate_untyped(paths: DatasetPaths, threads: int = 0) -> dict[str, Any]:
    """Fit the dedicated model, choose on validation, read test once; write the result."""
    started = time.perf_counter()
    run, champion = _champion(paths)
    spec = model_spec(read_feature_spec(paths))
    names = spec["features"]
    codes = read_feature_spec(paths)["codes"]["payment_format"]
    labels = Labels.read(paths)
    config = champion["config"]
    params = {**champion["hyperparameters"], "num_threads": threads}
    booster_champion = lgb.Booster(model_file=str(paths.model_files_dir / run / "model.txt"))
    dedicated = _fit_dedicated(
        paths,
        names,
        spec["categorical"],
        labels,
        params,
        config["negative_rate"],
        config["validation_negative_rate"],
    )
    rounds = int(dedicated.best_iteration or dedicated.current_iteration())
    fitted = time.perf_counter()
    launderers = _train_launderers(paths, labels)
    corridor_codes = [float(codes.index(f)) for f in CORRIDOR_FORMATS if f in codes]
    column = {n: i for i, n in enumerate(names)}

    def scored(split: str) -> dict[str, Any]:
        ids, champ, own, corridor = [], [], [], []
        for batch_ids, X in _batches(paths, split, names):
            ids.append(batch_ids)
            champ.append(booster_champion.predict(X))
            own.append(dedicated.predict(X, num_iteration=rounds))
            hub = X[:, column["s_high_degree"]] == 1 if "s_high_degree" in column else None
            fmt = np.isin(X[:, column["payment_format"]], corridor_codes)
            corridor.append(fmt & hub if hub is not None else np.zeros(len(X), dtype=bool))
        all_ids = pa.concat_arrays(ids)
        laundering = pc.is_in(all_ids, value_set=labels.laundering).to_numpy(zero_copy_only=False)
        typed = pc.is_in(all_ids, value_set=labels.typed).to_numpy(zero_copy_only=False)
        sender, receiver = _account_keys(paths, split, all_ids)
        listed = pc.is_in(sender, value_set=launderers).to_numpy(zero_copy_only=False) | pc.is_in(
            receiver, value_set=launderers
        ).to_numpy(zero_copy_only=False)
        keep = ~typed
        y = (laundering & ~typed)[keep].astype(np.int8)
        champ_s = np.concatenate(champ)
        result = {
            "rows": int(keep.sum()),
            "untyped": int(y.sum()),
            "typed_left_out": int(typed.sum()),
            "prevalence": float(y.mean()) if len(y) else None,
            "detectors": {
                "champion": _rank_summary(y, champ_s[keep]),
                "dedicated": _rank_summary(y, np.concatenate(own)[keep]),
                "hub_corridor": rule_point(y, np.concatenate(corridor)[keep]),
                "watch_list": rule_point(y, listed[keep]),
            },
            "champion_all_laundering": None,
        }
        # The reference: the champion's precision on all laundering at its budget_100 point.
        points = champion["operating_points"]["main"]
        threshold = next(p["threshold"] for p in points if p["name"] == "budget_100")
        flagged = champ_s >= threshold
        result["champion_all_laundering"] = {
            "operating_point": "budget_100",
            "threshold": threshold,
            **rule_point(laundering.astype(np.int8), flagged),
        }
        return result

    validation = scored(VALIDATION)
    reference = validation["champion_all_laundering"]["precision"] or 0.0
    decisions = {}
    for name in DETECTORS[1:]:
        entry = validation["detectors"][name]
        if "volumes" in entry:  # a ranking: its best volume within the limit
            volume, precision = max(
                (
                    (float(v), p["precision"])
                    for v, p in entry["volumes"].items()
                    if int(v) <= ADOPTION_MAX_VOLUME
                ),
                key=lambda item: item[1],
            )
        else:  # a rule: its own volume
            volume, precision = entry["per_10k"], entry["precision"] or 0.0
        adopted = precision >= reference and volume <= ADOPTION_MAX_VOLUME
        decisions[name] = {
            "best_validation_precision": precision,
            "at_volume_per_10k": volume,
            "reference_precision": reference,
            "adopted": bool(adopted),
        }
    chosen = time.perf_counter()
    # Test: read once, after every choice above.
    test = scored(TEST) if (paths.features_table / f"split={TEST}").exists() else None
    gain = dedicated.feature_importance("gain")
    order = np.argsort(-gain)[:10]
    document = {
        "dataset": paths.dataset,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "champion_run": run,
        "dedicated": {
            "hyperparameters_from": "champion",
            "rounds": rounds,
            "top_features": [
                {"feature": names[i], "gain_share": float(gain[i] / (gain.sum() or 1))}
                for i in order
            ],
        },
        "corridor_formats": list(CORRIDOR_FORMATS),
        "train_launderers": len(launderers),
        "volumes_per_10k": list(VOLUMES),
        "adoption_max_volume_per_10k": ADOPTION_MAX_VOLUME,
        "decisions": decisions,
        "adopted": [n for n, d in decisions.items() if d["adopted"]],
        "validation": validation,
        "test": test,
        "timings_s": {
            "fit": round(fitted - started, 1),
            "validation": round(chosen - fitted, 1),
            "test": round(time.perf_counter() - chosen, 1),
        },
    }
    out = untyped_dir(paths) / "untyped.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document
