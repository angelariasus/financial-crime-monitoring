"""The validation on a made-up lake: features, labels, a small LightGBM champion with its scores
and ``metrics.json``, written with pyarrow (no Spark). Every value is invented."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from fincrime import metrics
from fincrime.cli import DEFAULT_RULES_FILE, DEFAULT_SETTINGS_FILE
from fincrime.datasets import DatasetPaths
from fincrime.model import BASE_PARAMS, operating_points, transaction_metrics
from fincrime.queue_settings import load_settings
from fincrime.scenarios import load_rules
from fincrime.splits import SplitCutoffs
from fincrime.validation import (
    Frame,
    _align,
    _concentration,
    below_the_line,
    coverage_and_dollars,
    laundering_links,
    model_bands,
    performance,
    rule_levels,
    stability,
    transfer,
    typology_recall,
    validate,
)
from fincrime.validation_runs import fit_early

FEATURES = [
    "amount_usd",
    "log_amount_usd",
    "payment_format",
    "payment_currency",
    "hour",
    "weekday",
    "x1",
    "x2",
]
CODES = {"payment_format": ["ACH", "Cash", "Wire"], "payment_currency": ["Euro", "US Dollar"]}
START = datetime(2030, 1, 1)
CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=START,
    validation_start=START + timedelta(days=6),
    test_start=START + timedelta(days=8),
    test_end=START + timedelta(days=10),
    tail_end=START + timedelta(days=11),
    window_end=START + timedelta(days=10),
)
SPANS = {
    "train": (0, 6 * 1440, 3000),
    "validation": (6 * 1440, 8 * 1440, 1200),
    "test": (8 * 1440, 10 * 1440, 1200),
    "tail": (10 * 1440, 11 * 1440, 60),
}
TYPOLOGIES = ("FAN-OUT", "CYCLE", "STACK")


def _ids(prefix: str, n: int) -> list[str]:
    return [hashlib.sha256(f"{prefix}-{i}".encode()).hexdigest()[:24] for i in range(n)]


def made_up_lake(root: Path, dataset: str = "HI-Small", prevalence: float = 0.05) -> DatasetPaths:
    """Features, labels, attempts, a LightGBM champion and its scores, all invented."""
    paths = DatasetPaths(root, dataset)
    rng = np.random.default_rng(len(dataset))
    tables, all_ids, all_y, minutes = {}, [], [], []
    for split, (lo, hi, n) in SPANS.items():
        ids = _ids(f"{dataset}-{split}", n)
        minute = np.sort(rng.integers(lo, hi, n))
        rate = 0.5 if split == "tail" else prevalence
        y = (rng.random(n) < rate).astype(np.int8)
        amount = np.exp(rng.normal(7, 1.5, n)) * (1 + 2 * y)
        X = {
            "amount_usd": amount.astype(np.float32),
            "log_amount_usd": np.log10(amount).astype(np.float32),
            "payment_format": rng.integers(0, 3, n).astype(np.float32),
            "payment_currency": rng.integers(0, 2, n).astype(np.float32),
            "hour": ((minute % 1440) // 60).astype(np.float32),
            "weekday": ((minute // 1440) % 7 + 1).astype(np.float32),
            "x1": (y * 1.5 + rng.normal(0, 1, n)).astype(np.float32),
            "x2": np.where(rng.random(n) < 0.1, np.nan, rng.normal(0, 1, n)).astype(np.float32),
        }
        stamps = [START + timedelta(minutes=int(m)) for m in minute]
        table = pa.table(
            {"transaction_id": ids, "timestamp": pa.array(stamps, pa.timestamp("ns")), **X}
        )
        location = paths.features_table / f"split={split}"
        location.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, location / "part-0.parquet")
        tables[split] = (ids, np.column_stack([X[f] for f in FEATURES]), y)
        all_ids += ids
        all_y += y.tolist()
        minutes += stamps
    spec = {
        "features": FEATURES,
        "groups": {"own": FEATURES[:6], "history": ["x1", "x2"]},
        "categorical": ["payment_format", "payment_currency"],
        "codes": CODES,
        "rows": {s: v[2].size for s, v in tables.items()},
        "graph": {"lookback_days": 7, "snapshots": []},
        "generated_at": "2030-01-12T00:00:00+00:00",
        "high_degree_accounts": 0,
        "high_degree_min_counterparties": 500,
    }
    paths.features_file.write_text(json.dumps(spec), encoding="utf-8")
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    silver = paths.silver("transactions")
    silver.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "transaction_id": all_ids,
                "timestamp": pa.array(minutes, pa.timestamp("ns")),
                "is_laundering": pa.array(np.array(all_y, dtype=bool)),
            }
        ),
        silver / "part-0.parquet",
    )
    bad = [i for i, y in zip(all_ids, all_y, strict=True) if y]
    typed = bad[: int(len(bad) * 0.6)]
    attempt = np.arange(len(typed)) // 3
    patterns = paths.silver("pattern_transactions")
    patterns.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "transaction_id": typed,
                "attempt_id": attempt.astype(np.int32),
                "typology": [TYPOLOGIES[a % 3] for a in attempt],
            }
        ),
        patterns / "part-0.parquet",
    )
    rates = paths.profile_table("fx_rates")
    rates.mkdir(parents=True, exist_ok=True)
    days = [(START + timedelta(days=d)).date() for d in range(11)]
    pq.write_table(
        pa.table(
            {
                "currency": ["Euro"] * 11 + ["US Dollar"] * 11,
                "transaction_date": days + days,
                "usd_per_unit": [1.1 + 1e-5 * d for d in range(11)] + [1.0] * 11,
                "pairs": [5] * 22,
                "source": ["daily"] * 11 + ["usd"] * 11,
            }
        ),
        rates / "part-0.parquet",
    )
    _champion(paths, tables)
    return paths


def _champion(paths: DatasetPaths, tables: dict) -> None:
    _, X, y = tables["train"]
    params = {
        **BASE_PARAMS,
        "seed": 1,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 20,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "lambda_l2": 1.0,
        "scale_pos_weight": 2.0,
    }
    data = lgb.Dataset(
        X,
        label=y,
        feature_name=FEATURES,
        categorical_feature=["payment_format", "payment_currency"],
    )
    booster = lgb.train(params, data, num_boost_round=30)
    run = "lgbm-test"
    model_dir = paths.model_files_dir / run
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "model.txt"))
    run_dir = paths.model_run_dir(run) / "scores"
    run_dir.mkdir(parents=True, exist_ok=True)
    scored = {}
    for split in ("validation", "test", "tail"):
        sids, SX, sy = tables[split]
        s = booster.predict(SX)
        scored[split] = (sy, s)
        pq.write_table(
            pa.table(
                {
                    "transaction_id": sids,
                    "split": [split] * len(sids),
                    "score_main": s.astype(np.float32),
                }
            ),
            run_dir / f"{split}.parquet",
        )
    points = operating_points(*scored["validation"], None)
    results = {s: transaction_metrics(y_, s_, points, None) for s, (y_, s_) in scored.items()}
    gain = booster.feature_importance("gain")
    document = {
        "dataset": paths.dataset,
        "run": run,
        "config": {
            "trials": 1,
            "negative_rate": 1.0,
            "validation_negative_rate": 1.0,
            "seed": 1,
            "max_rounds": 60,
            "early_stopping_rounds": 10,
            "initial_params_from": None,
        },
        "cutoffs": CUTOFFS.to_dict(),
        "features": {"count": len(FEATURES), "groups": {}, "excluded": []},
        "hyperparameters": params,
        "best_iteration": 30,
        "operating_points": {
            "main": [{"name": p.name, "threshold": p.threshold, "rule": p.rule} for p in points]
        },
        "results": {"main": results},
        "importance": [
            {"feature": f, "group": "own", "gain": float(gv), "gain_share": float(gv / gain.sum())}
            for f, gv in zip(FEATURES, gain, strict=True)
        ],
        "rows": {"train_rows": len(y), "train_laundering": int(y.sum())},
        "search": [],
        "mlflow_run_id": "0" * 32,
    }
    (paths.model_run_dir(run) / "metrics.json").write_text(json.dumps(document), "utf-8")
    paths.latest_model_file.write_text(json.dumps({"run": run}), encoding="utf-8")


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    return made_up_lake(tmp_path_factory.mktemp("validation") / "data")


@pytest.fixture(scope="module")
def rules():
    return load_rules(DEFAULT_RULES_FILE)


def test_performance_reproduces_the_reported_metrics_with_intervals(lake):
    document = performance(lake, reps=30)
    champion = document["detectors"]["champion"]
    for split in ("validation", "test"):
        reproduced = document["reproduced"][split]
        assert reproduced["recomputed_pr_auc"] == pytest.approx(
            reproduced["reported_pr_auc"], abs=1e-6
        )
        s = champion["splits"][split]
        low, high = s["intervals"]["pr_auc"]
        assert low <= s["pr_auc"] <= high
        assert {"best_f1", "budget_10", "budget_100"} <= set(s["points"])
        assert s["days"] and all(d["rows"] > 0 for d in s["days"])
        assert "replicates" not in s
    deg = champion["degradation"]["test"]["pr_auc"]
    assert deg["difference"] == pytest.approx(deg["other"] - deg["base"])


def test_stability_bins_against_train_and_rescoring_matches_the_stored_scores(lake):
    document = stability(lake)
    assert set(document["rows"]) == {"train", "validation", "test", "tail"}
    assert max(document["rescored_max_abs_difference"].values()) < 1e-6
    assert document["score"]["psi"]["validation->test"]["band"] == "stable"
    # The weekday of each split is different: a clock-like feature shifts.
    assert document["features"]["weekday"]["train->test"]["band"] == "major"
    assert document["features"]["x2"]["train->test"]["psi"] < 0.1


def made_up_frame(seed=0, n=4_000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(np.int8)
    attempt = np.where(y == 1, rng.integers(-1, 30, n), -1)
    s = rng.random(n) * 0.5 + y * rng.random(n)
    ids = pa.array(_ids("frame", n))
    frame = Frame("validation", ids, y, np.arange(n) * 3, rng.random(n) * 1e4, attempt)
    frame.scores["champion"] = s
    return frame


def test_model_bands_hold_the_alert_volume_and_count_new_attempts():
    from fincrime.model import OperatingPoint
    from fincrime.validation import Detector

    validation = made_up_frame(0)
    test = made_up_frame(1)
    test.split = "test"
    s = validation.scores["champion"]
    points = [
        OperatingPoint(p, metrics.threshold_for_budget(s, k), "")
        for p, k in (("best_f1", 50), ("budget_10", 80), ("budget_100", 200))
    ]
    detector = Detector("champion", "run", points, {}, "score_main")
    bands = model_bands({"validation": validation, "test": test}, detector)
    entry = bands["best_f1"]
    assert entry["validation_alerts"] == 50
    for band in entry["validation"]["bands"]:
        assert band["rows"] == 50  # each band as wide as the alert volume, on validation
        assert band["review_sample"]["n"] == 50
    last = entry["test"]["bands"][-1]
    flagged = test.scores["champion"] >= entry["edges"][-1]
    assert last["cumulative_alerts"] == int(flagged.sum())
    assert last["cumulative_recall"] == pytest.approx(test.y[flagged].sum() / test.y.sum())


def test_typology_recall_counts_attempts_and_untyped_transactions():
    frame = made_up_frame(2)
    flagged = frame.scores["champion"] > 0.8
    typology = [TYPOLOGIES[i % 3] for i in range(40)]
    out = typology_recall(frame, flagged, typology)
    present = np.unique(frame.attempt[frame.attempt >= 0])
    assert out["attempts"]["n"] == len(present)
    assert sum(out[t]["n"] for t in TYPOLOGIES) == len(present)
    untyped = (frame.y == 1) & (frame.attempt < 0)
    assert out["untyped"]["n"] == int(untyped.sum())
    assert out["untyped"]["k"] == int((flagged & untyped).sum())


def test_rule_levels_follow_the_grid_and_links_find_laundering(rules):
    scenario = next(s for s in rules.enabled if s.id == "fan_out")
    grid = list(scenario.strictness_order)
    levels = rule_levels(rules, "fan_out", np.array([grid[0], grid[2], grid[-1] + 1.0]))
    assert levels.tolist() == [1, 3, len(grid)]
    rpt = next(s for s in rules.enabled if s.direction == "max")
    levels = rule_levels(rules, rpt.id, np.array([max(rpt.strictness_order) + 1]))
    assert levels.tolist() == [0]
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    frame = Frame(
        "test", pa.array(["a", "b", "c", "d"]), y, np.arange(4), np.ones(4), np.full(4, -1)
    )
    table = pa.table(
        {"transaction_ids": pa.array([["a", "b"], ["b", "d"], ["c"]], pa.list_(pa.string()))}
    )
    links = laundering_links(table, frame)
    assert links.hit.tolist() == [True, False, True]
    assert sorted(links.ids) == ["a", "c"]
    assert links.parent.tolist() == [0, 2]


def test_align_reorders_scores_by_id():
    ids = pa.array(["a", "b", "c"])
    assert _align(ids, ids, np.array([1.0, 2.0, 3.0])).tolist() == [1.0, 2.0, 3.0]
    out = _align(ids, pa.array(["c", "a"]), np.array([3.0, 1.0]))
    assert out[0] == 1.0 and np.isnan(out[1]) and out[2] == 3.0


def test_dollar_concentration():
    c = _concentration(np.array([50.0, 30.0, 20.0]))
    assert c["top1"] == pytest.approx(0.5) and c["top10"] == pytest.approx(1.0)


def test_below_the_line_and_coverage_without_rule_candidates(lake, rules):
    btl = below_the_line(lake, rules)
    assert set(btl["model"]) == {"best_f1", "budget_10", "budget_100"}
    assert btl["rules"] == {}
    coverage, dollars = coverage_and_dollars(lake, rules)
    assert {"rules_configured", "champion_best_f1", "champion_budget_100"} <= set(
        coverage["detectors"]
    )
    assert coverage["detectors"]["rules_configured"]["flagged"] == 0
    shares = dollars["detectors"]["champion_budget_100"]
    assert 0 <= shares["share"] <= 1
    assert [r["budget"] for r in dollars["ranking"]["score"]][:2] == [1.0, 2.0]


def test_transfer_scores_another_dataset_with_the_model_unchanged(tmp_path, lake):
    target = made_up_lake(tmp_path / "other", dataset="LI-Small", prevalence=0.025)
    document = transfer(target, lake)
    assert document["remapped_codes"] == []
    assert document["prevalence"]["test"] < 0.05
    assert set(document["splits"]) == {"train", "validation", "test", "tail"}
    assert "budget_10" in document["splits"]["test"]["source"]
    assert (target.gold_dir / "validation" / "transfer-HI-Small.json").exists()
    # A different code order is remapped to the model's.
    spec = json.loads(target.features_file.read_text(encoding="utf-8"))
    spec["codes"]["payment_format"] = ["Wire", "ACH", "Cash"]
    target.features_file.write_text(json.dumps(spec), encoding="utf-8")
    assert transfer(target, lake)["remapped_codes"] == ["payment_format"]


def test_validation_runs_resume_and_leave_the_champion_alone(lake):
    from fincrime.validation_runs import read_runs, validate_runs

    champion_file = lake.model_files_dir / "lgbm-test" / "model.txt"
    before = champion_file.read_bytes()
    validate_runs(
        lake,
        ["seeds", "controls", "hyperparameters", "random_split", "adversarial"],
        seeds=[1],
        control_seeds=[1],
        hp_draws=1,
    )
    runs = read_runs(lake)
    assert {"seed-1", "control-1", "hp-0", "random-split", "adversarial"} <= set(runs)
    assert runs["seed-1"]["results"]["test"]["pr_auc"] > 0.2
    assert set(runs["seed-1"]["thresholds"]) == {"best_f1", "budget_10", "budget_100"}
    assert "test" not in runs["hp-0"]["results"]  # hyperparameter draws never read test
    assert runs["control-1"]["results"]["validation"]["pr_auc"] < 0.2
    pairs = runs["adversarial"]["pairs"]
    assert pairs[1]["first"] == "train" and pairs[1]["second"] == "test"
    assert {"hour", "weekday"} <= set(runs["adversarial"]["permutation"]["permuted_pr_auc"])
    stamp = (lake.gold_dir / "validation" / "runs" / "seed-1.json").stat().st_mtime_ns
    validate_runs(lake, ["seeds"], seeds=[1])
    assert (lake.gold_dir / "validation" / "runs" / "seed-1.json").stat().st_mtime_ns == stamp
    assert champion_file.read_bytes() == before
    assert json.loads(lake.latest_model_file.read_text())["run"] == "lgbm-test"


def test_validate_writes_every_part_and_the_report_renders(lake, rules, tmp_path):
    from fincrime.validation_report import load_validation, render_validation_report

    settings = load_settings(DEFAULT_SETTINGS_FILE)
    written = validate(
        lake,
        ["performance", "stability", "below_the_line", "coverage", "leakage", "open_items"],
        rules,
        settings,
        reps=20,
    )
    assert {
        "performance",
        "stability",
        "below_the_line",
        "coverage",
        "dollars",
        "leakage",
        "open_items",
    } <= set(written)
    leakage = json.loads(written["leakage"].read_text(encoding="utf-8"))
    assert leakage["fx"]["rates"]["max_relative_day_to_day_change"] < 1e-4
    assert leakage["identity"] is None  # validate-spark not run
    open_items = json.loads(written["open_items"].read_text(encoding="utf-8"))
    assert open_items["stacking"] is None and open_items["grids"] is None

    docs = tmp_path / "docs"
    files = render_validation_report(lake.data_dir, ["HI-Small"], docs)
    names = {p.name for p in files}
    assert {
        "validation.md",
        "validation_findings.yaml",
        "lightgbm_champion.md",
        "gnn_challenger.md",
        "rules_engine.md",
        "validation_coverage.png",
    } <= names
    text = (docs / "validation.md").read_text(encoding="utf-8")
    assert "CDLA-Sharing-1.0" in text and "## Findings register" in text
    register = yaml.safe_load((docs / "validation_findings.yaml").read_text(encoding="utf-8"))
    ids = [f["id"] for f in register["findings"]]
    assert len(ids) == len(set(ids))
    assert all(f["severity"] in ("high", "medium", "low") for f in register["findings"])
    # Aggregates only: no made-up transaction id reaches the docs.
    every = "".join(p.read_text(encoding="utf-8") for p in docs.rglob("*.md"))
    every += (docs / "validation_findings.yaml").read_text(encoding="utf-8")
    sample = pq.read_table(lake.features_table / "split=test" / "part-0.parquet")
    assert not any(i in every for i in sample["transaction_id"].to_pylist()[:200])
    assert load_validation(lake.data_dir, "HI-Small").full


def test_early_stopping_keeps_at_least_the_minimum_rounds():
    """With ``min_rounds`` 1 the rule is LightGBM's own; with more, the best round is chosen
    from there on, so a draw whose first tree scores best still keeps a forest."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5))
    y = (X[:, 0] + rng.normal(size=3000) > 1.5).astype(int)
    params = {**BASE_PARAMS, "learning_rate": 0.3, "num_leaves": 63, "seed": 1}

    def data() -> tuple[lgb.Dataset, lgb.Dataset]:
        train = lgb.Dataset(X[:2000], y[:2000])
        return train, lgb.Dataset(X[2000:], y[2000:], reference=train)

    train, stop = data()
    own = lgb.train(params, train, 300, valid_sets=[stop], callbacks=[lgb.early_stopping(20)])
    assert fit_early(params, *data(), 300, 20).best_iteration == own.best_iteration
    assert fit_early(params, *data(), 300, 20, min_rounds=50).best_iteration >= 50
    assert fit_early(params, *data(), 60, 200, min_rounds=50).best_iteration <= 60
