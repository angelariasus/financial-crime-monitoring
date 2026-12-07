"""Rescore or retrain: the champion before and after a change of its feature table.

When the feature table changes under a fitted champion (the exact dollar sums replaced the
floating-point running sums), the choice between rescoring the fitted models on the new table
(``fincrime train --rescore``) and fitting them again is made **on validation**, by a rule fixed
before either is looked at:

    retrain if the rescored champion's validation PR-AUC moves by more than one standard
    deviation of the champion's seed runs (``validate-runs``), or if more than
    ``MAX_CHANGED_SHARE`` of the validation transactions flagged at any of its operating points
    change side at the original thresholds; otherwise keep the fitted models and rescore.

``rescore_effect`` recomputes that rule from the artefacts of the champion as first run (kept
under ``<data dir>/baseline``, with the same lake layout) and as rescored, and then reports
what the change did on test, read after the choice: PR-AUC and F1 before and after, and how
many test transactions change side at each operating point (each version at its own threshold,
fixed on its own validation scores). The first run stored its scores in single precision
(VAL-20), so scores and thresholds are compared at that precision on both sides: comparing them
with double-precision scores would count as changes the rounding of the stored ones. Only
aggregates leave this module.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from fincrime.datasets import DatasetPaths

MAX_CHANGED_SHARE = 0.01


def _run(paths: DatasetPaths) -> str | None:
    if not paths.latest_model_file.exists():
        return None
    return json.loads(paths.latest_model_file.read_text(encoding="utf-8"))["run"]


def _scores(paths: DatasetPaths, run: str, split: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = paths.model_run_dir(run) / "scores" / f"{split}.parquet"
    if not path.exists():
        return None
    table = pq.read_table(path, columns=["transaction_id", "score_main"])
    return (
        table["transaction_id"].to_numpy(zero_copy_only=False),
        # At the first run's stored precision (single), for both versions.
        table["score_main"].to_numpy().astype(np.float32),
    )


def _aligned(
    before: tuple[np.ndarray, np.ndarray], after: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    order_a, order_b = np.argsort(before[0]), np.argsort(after[0])
    ids_a, ids_b = before[0][order_a], after[0][order_b]
    if len(ids_a) != len(ids_b) or not np.array_equal(ids_a, ids_b):
        raise ValueError("the two runs scored different transactions")
    return before[1][order_a], after[1][order_b]


def _points(document: dict[str, Any]) -> dict[str, np.float32]:
    return {p["name"]: np.float32(p["threshold"]) for p in document["operating_points"]["main"]}


def rescore_effect(first_run: Path, data_dir: Path, dataset: str) -> dict[str, Any] | None:
    """The rule's inputs and verdict on validation, then the effect on test; ``None`` when the
    champion has no first run to compare with."""
    old_paths, new_paths = DatasetPaths(first_run, dataset), DatasetPaths(data_dir, dataset)
    run_old, run_new = _run(old_paths), _run(new_paths)
    if run_old is None or run_new is None:
        return None
    old_doc_path = old_paths.model_run_dir(run_old) / "metrics.json"
    new_doc_path = new_paths.model_run_dir(run_new) / "metrics.json"
    if not old_doc_path.exists() or not new_doc_path.exists():
        return None
    old = json.loads(old_doc_path.read_text(encoding="utf-8"))
    new = json.loads(new_doc_path.read_text(encoding="utf-8"))
    sd = None
    items = old_paths.gold_dir / "validation" / "open_items.json"
    if items.exists():
        spread = json.loads(items.read_text(encoding="utf-8")).get("seeds", {}).get("spread", {})
        sd = (spread.get("validation_pr_auc") or {}).get("sd")
    out: dict[str, Any] = {
        "dataset": dataset,
        "run_before": run_old,
        "run_after": run_new,
        "rescored_from": new.get("config", {}).get("rescore_run"),
        "rule": {"seed_sd": sd, "max_changed_share": MAX_CHANGED_SHARE},
    }
    val_old = _scores(old_paths, run_old, "validation")
    val_new = _scores(new_paths, run_new, "validation")
    if val_old is None or val_new is None:
        return None
    a, b = _aligned(val_old, val_new)
    pr_old = old["results"]["main"]["validation"]["pr_auc"]
    pr_new = new["results"]["main"]["validation"]["pr_auc"]
    points = {}
    retrain = sd is not None and abs(pr_new - pr_old) > sd
    for name, t in _points(old).items():
        flagged = a >= t
        changed = int(np.sum(flagged != (b >= t)))
        share = changed / max(int(flagged.sum()), 1)
        points[name] = {"flagged": int(flagged.sum()), "changed": changed, "share": share}
        retrain |= share > MAX_CHANGED_SHARE
    out["validation"] = {
        "rows": len(a),
        "pr_auc_before": pr_old,
        "pr_auc_after": pr_new,
        "scores_changed": int(np.sum(a != b)),
        "max_abs_score_change": float(np.max(np.abs(a - b))) if len(a) else 0.0,
        "at_original_thresholds": points,
    }
    out["verdict"] = "retrain" if retrain else "rescore"
    test_old = _scores(old_paths, run_old, "test")
    test_new = _scores(new_paths, run_new, "test")
    if test_old is not None and test_new is not None:
        a, b = _aligned(test_old, test_new)
        t_old, t_new = _points(old), _points(new)
        changes = {
            name: {
                "flagged_before": int(np.sum(a >= t_old[name])),
                "flagged_after": int(np.sum(b >= t_new[name])),
                "changed_side": int(np.sum((a >= t_old[name]) != (b >= t_new[name]))),
            }
            for name in t_old
            if name in t_new
        }
        best_old = old["results"]["main"]["test"]["points"].get("best_f1", {})
        best_new = new["results"]["main"]["test"]["points"].get("best_f1", {})
        out["test"] = {
            "rows": len(a),
            "pr_auc_before": old["results"]["main"]["test"]["pr_auc"],
            "pr_auc_after": new["results"]["main"]["test"]["pr_auc"],
            "best_f1_before": best_old.get("f1"),
            "best_f1_after": best_new.get("f1"),
            "scores_changed": int(np.sum(a != b)),
            "max_abs_score_change": float(np.max(np.abs(a - b))) if len(a) else 0.0,
            "decisions": changes,
        }
    return out
