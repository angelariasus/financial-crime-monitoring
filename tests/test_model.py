"""The training job on a tiny made-up feature table: which splits it reads and in what order,
what it samples, what it writes, and the units it scores."""

import json
from dataclasses import replace
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime import model
from fincrime.datasets import DatasetPaths
from fincrime.splits import SplitCutoffs, account_labels, attempt_labels

CUTOFFS = SplitCutoffs(
    dataset="HI-Small",
    tail_policy="separate",
    boundary="timestamp",
    fractions=(0.6, 0.2, 0.2),
    start=datetime(2030, 1, 1),
    validation_start=datetime(2030, 1, 6),
    test_start=datetime(2030, 1, 8),
    test_end=datetime(2030, 1, 10),
    tail_end=datetime(2030, 1, 11),
    window_end=datetime(2030, 1, 10),
)
SIZES = {"train": 3000, "validation": 1500, "test": 1500, "tail": 60}
GROUPS = {
    "own": ["f_signal", "payment_format"],
    "history": ["h_noise"],
    "pair": [],
    "pattern": ["p_noise"],
    "graph": ["g_noise"],
    "rules": ["r_signal"],
    "segment": [],
}


def made_up_features(root, seed: int = 0) -> tuple[DatasetPaths, dict[str, int]]:
    """Returns the paths and the laundering rows of each split."""
    # A feature table of invented rows: two informative columns and three of noise.
    rng = np.random.default_rng(seed)
    paths = DatasetPaths(root, "HI-Small")
    names = [f for g in GROUPS.values() for f in g]
    laundering, typed, per_split = [], [], {}
    for split, n in SIZES.items():
        ids = [rng.bytes(12).hex() for _ in range(n)]
        y = rng.random(n) < (0.5 if split == "tail" else 0.04)
        columns = {
            "transaction_id": ids,
            "timestamp": pa.array([CUTOFFS.bounds()[split][0]] * n, pa.timestamp("us")),
            "f_signal": (y * 1.5 + rng.normal(size=n)).astype(np.float32),
            "payment_format": rng.integers(0, 4, n).astype(np.float32),
            "h_noise": rng.normal(size=n).astype(np.float32),
            "p_noise": rng.normal(size=n).astype(np.float32),
            "g_noise": rng.normal(size=n).astype(np.float32),
            "r_signal": (y * 0.8 + rng.normal(size=n)).astype(np.float32),
        }
        directory = paths.features_table / f"split={split}"
        directory.mkdir(parents=True)
        pq.write_table(pa.table(columns), directory / "part-0.parquet")
        laundering += [i for i, flag in zip(ids, y, strict=True) if flag]
        typed += [i for i, flag in zip(ids, y, strict=True) if flag][::2]
        per_split[split] = int(y.sum())
    silver = paths.silver("transactions")
    silver.mkdir(parents=True)
    pq.write_table(
        pa.table({"transaction_id": laundering, "is_laundering": [True] * len(laundering)}),
        silver / "part-0.parquet",
    )
    patterns = paths.silver("pattern_transactions")
    patterns.mkdir(parents=True)
    pq.write_table(pa.table({"transaction_id": typed}), patterns / "part-0.parquet")
    paths.features_file.write_text(
        json.dumps({"features": names, "groups": GROUPS, "categorical": ["payment_format"]}),
        encoding="utf-8",
    )
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    return paths, per_split


def test_ids_give_a_label_free_uniform_draw():
    ids = pa.array(["00000000" + "0" * 16, "80000000" + "f" * 16, "ffffffff" + "0" * 16])
    assert list(model.uniform_from_ids(ids)) == pytest.approx([0.0, 0.5, 1 - 2**-32])
    with pytest.raises(model.ModelError):
        model.uniform_from_ids(pa.array(["not-hex!" + "0" * 16]))


def test_training_reads_test_once_after_every_choice(tmp_path, monkeypatch):
    paths, laundering = made_up_features(tmp_path / "data")
    reads: list[str] = []
    original_batches = model.batches
    original_points = model.operating_points

    def recording_batches(paths, split, names, labels):
        reads.append(split)
        yield from original_batches(paths, split, names, labels)

    def recording_points(*args, **kwargs):
        reads.append("choose")
        return original_points(*args, **kwargs)

    monkeypatch.setattr(model, "batches", recording_batches)
    monkeypatch.setattr(model, "operating_points", recording_points)
    config = model.TrainConfig(
        trials=2, max_rounds=40, early_stopping_rounds=5, negative_rate=0.5, threads=2
    )
    document = model.train_model(paths, config, run_name="tiny", log_mlflow=True)

    # Train and validation are loaded, train again for the shuffled-label control, then
    # validation is scored and every threshold chosen (once per model: main, two ablations, the
    # control) before test is read.
    first_test = reads.index("test")
    assert reads[:4] == ["train", "validation", "train", "validation"]
    assert reads[first_test - 4 : first_test] == ["choose"] * 4
    assert reads[first_test:] == ["test", "tail", "test"]  # scoring, then SHAP of test
    results = document["results"]
    assert set(results) == {"main", "no_graph", "no_rules", "shuffled_labels"}
    assert set(results["shuffled_labels"]) == {"validation"}
    assert set(results["main"]) == {"validation", "test", "tail", "test_with_tail"}
    # Validation, test and the tail are scored whole; train keeps every laundering row.
    assert document["rows"]["scored"] == {s: n for s, n in SIZES.items() if s != "train"}
    assert document["rows"]["train_laundering"] == laundering["train"]
    assert results["main"]["test"]["laundering"] == laundering["test"]
    assert document["rows"]["train_rows"] < SIZES["train"]
    best = next(p for p in document["operating_points"]["main"] if p["name"] == "best_f1")
    assert best["threshold"] == document["threshold"]["value"]
    assert {f["feature"] for f in document["importance"]} == {f for g in GROUPS.values() for f in g}

    run_dir = paths.model_run_dir("tiny")
    assert json.loads((run_dir / "metrics.json").read_text())["run"] == "tiny"
    assert json.loads(paths.latest_model_file.read_text()) == {"run": "tiny"}
    assert (paths.model_files_dir / "tiny" / "model.txt").exists()
    scores = pq.read_table(run_dir / "scores").to_pandas()
    assert scores["split"].value_counts().to_dict() == {
        s: n for s, n in SIZES.items() if s != "train"
    }
    shap = pq.read_table(run_dir / "shap_test")
    assert shap.num_rows == document["shap_test_rows"] > 0
    assert "shap_bias" in shap.column_names
    assert document["mlflow_run_id"]
    assert (paths.mlflow_dir / "mlflow.db").exists()
    # Another dataset's search can start from this run's hyperparameters.
    assert set(model.best_params_of(paths)) == set(model.SEARCHED)


def test_a_rerun_resumes_the_search_and_reuses_the_fitted_models(tmp_path, monkeypatch):
    paths, _ = made_up_features(tmp_path / "data")
    config = model.TrainConfig(
        trials=2, max_rounds=40, early_stopping_rounds=5, negative_rate=0.5, threads=2
    )
    first = model.train_model(paths, config, run_name="first", log_mlflow=False)

    fits: list[str] = []
    original_fit, original_shuffled = model.fit, model.fit_shuffled

    def counting_fit(*args, **kwargs):
        fits.append("fit")
        return original_fit(*args, **kwargs)

    def counting_shuffled(*args, **kwargs):
        fits.append("shuffled")
        return original_shuffled(*args, **kwargs)

    monkeypatch.setattr(model, "fit", counting_fit)
    monkeypatch.setattr(model, "fit_shuffled", counting_shuffled)
    # The same inputs: every trial and model is read back, and the results are the same.
    again = model.train_model(paths, config, run_name="again", log_mlflow=False)
    assert fits == []
    assert again["search"] == first["search"]
    assert again["results"]["main"]["test"] == first["results"]["main"]["test"]
    assert again["results"]["shuffled_labels"] == first["results"]["shuffled_labels"]
    # One more trial: only that one is run (and the other models again if it wins).
    more = model.train_model(paths, replace(config, trials=3), run_name="more", log_mlflow=False)
    assert [t["number"] for t in more["search"]] == [0, 1, 2]
    winner = max(more["search"], key=lambda t: t["value"])["number"]
    assert fits == (["fit"] if winner != 2 else ["fit", "fit", "fit", "shuffled"])
    # Other sampling is another search.
    other = model.search_key(paths, model.read_feature_spec(paths), replace(config, seed=7))
    assert other != model.search_key(paths, model.read_feature_spec(paths), config)


def test_the_shuffled_label_control_never_sees_validation_labels(tmp_path, monkeypatch):
    paths, _ = made_up_features(tmp_path / "data")
    calls = []
    original = model.lgb.train

    def recording_train(params, train_set, num_boost_round=100, **kwargs):
        calls.append((num_boost_round, kwargs.get("valid_sets")))
        return original(params, train_set, num_boost_round=num_boost_round, **kwargs)

    monkeypatch.setattr(model.lgb, "train", recording_train)
    config = model.TrainConfig(
        trials=1, max_rounds=40, early_stopping_rounds=5, threads=2, ablations=False
    )
    document = model.train_model(paths, config, run_name="control", log_mlflow=False)
    assert calls[-1] == (document["best_iteration"], None)


def test_the_control_permutes_train_labels_before_sampling(tmp_path):
    paths, laundering = made_up_features(tmp_path / "data")
    labels = model.Labels.read(paths)
    names = ["f_signal", "r_signal"]
    control = model.load_shuffled(paths, names, labels, negative_rate=0.5, seed=1)
    real = model.load_split(paths, "train", names, labels)
    truth = dict(zip(real.ids, real.y, strict=True))
    # As many positives as train has, kept whole, but on other rows than the laundering ones.
    assert control.y.sum() == laundering["train"]
    kept_laundering = sum(truth[i] for i in control.ids)
    assert kept_laundering < laundering["train"]
    assert sum(truth[i] for i, y in zip(control.ids, control.y, strict=True) if y) < 0.2 * (
        control.y.sum()
    )


def test_train_keeps_every_laundering_row_and_a_share_of_the_rest(tmp_path):
    paths, _ = made_up_features(tmp_path / "data")
    labels = model.Labels.read(paths)
    names = ["f_signal", "r_signal"]
    full = model.load_split(paths, "train", names, labels)
    half = model.load_split(paths, "train", names, labels, negative_rate=0.5)
    assert half.y.sum() == full.y.sum()
    licit_share = (half.y == 0).sum() / (full.y == 0).sum()
    assert 0.4 < licit_share < 0.6
    again = model.load_split(paths, "train", names, labels, negative_rate=0.5)
    assert list(again.ids) == list(half.ids)  # the draw is a function of the id


def test_operating_points_come_from_validation_budgets():
    y = np.r_[np.ones(10), np.zeros(9990)].astype(int)
    s = np.linspace(1, 0, 10_000)
    points = {p.name: p for p in model.operating_points(y, s, rules_flagged=50)}
    assert points["best_f1"].threshold == pytest.approx(s[9])
    assert points["budget_10"].threshold == pytest.approx(s[9])  # 10 per 10,000 of 10,000
    assert points["budget_100"].threshold == pytest.approx(s[99])
    assert points["rules_volume"].threshold == pytest.approx(s[49])


def test_unit_scores_match_the_units_of_splits(
    spark, tmp_path, silver_transactions, pattern_transactions
):
    rows = [
        dict(
            transaction_id="a",
            when="2030-01-06 10:00",
            sender=(1, "X"),
            receiver=(2, "Y"),
            laundering=True,
        ),
        dict(transaction_id="b", when="2030-01-06 11:00", sender=(2, "Y"), receiver=(3, "Z")),
        dict(transaction_id="c", when="2030-01-08 09:00", sender=(3, "Z"), receiver=(3, "Z")),
        dict(
            transaction_id="d",
            when="2030-01-08 10:00",
            sender=(1, "X"),
            receiver=(3, "Z"),
            laundering=True,
        ),
        dict(transaction_id="e", when="2030-01-03 10:00", sender=(1, "X"), receiver=(2, "Y")),
    ]
    paths = DatasetPaths(tmp_path / "data", "HI-Small")
    transactions = silver_transactions(*rows)
    transactions.write.parquet(str(paths.silver("transactions")))
    patterns = pattern_transactions(("a", 1, "STACK"), ("d", 1, "STACK"), ("d", 2, "CYCLE"))
    patterns.write.parquet(str(paths.silver("pattern_transactions")))
    paths.splits_file.parent.mkdir(parents=True, exist_ok=True)
    paths.splits_file.write_text(json.dumps({"cutoffs": CUTOFFS.to_dict()}), encoding="utf-8")
    scores = {"a": 0.9, "b": 0.2, "c": 0.6, "d": 0.1}
    scores_path = tmp_path / "scores"
    scores_path.mkdir()
    pq.write_table(
        pa.table({"transaction_id": list(scores), "score_main": list(scores.values())}),
        scores_path / "s.parquet",
    )
    accounts, attempts = model.unit_scores(spark, paths, scores_path, ["score_main"])
    for threshold in (0.05, 0.5, 0.95):
        flagged = transactions.withColumn(
            "flag",
            transactions["transaction_id"].isin([k for k, v in scores.items() if v >= threshold]),
        ).where(transactions["transaction_id"] != "e")
        expected = account_labels(flagged, CUTOFFS, "flag").toPandas()
        got = accounts.assign(flag=accounts["score_main"] >= threshold)
        for split in ("validation", "test"):
            e = expected[expected["split"] == split]
            g = got[got["split"] == split]
            assert sorted(zip(e["is_laundering"], e["flag"], strict=True)) == sorted(
                zip(g["is_laundering"], g["flag"], strict=True)
            )
        expected_attempts = attempt_labels(flagged, patterns, CUTOFFS, "flag").toPandas()
        got_attempts = attempts.assign(detected=attempts["score_main"] >= threshold)
        assert sorted(
            zip(
                expected_attempts["split"],
                expected_attempts["typology"],
                expected_attempts["detected"],
                strict=True,
            )
        ) == sorted(
            zip(
                got_attempts["split"],
                got_attempts["typology"],
                got_attempts["detected"],
                strict=True,
            )
        )


def test_features_that_grow_with_time_are_left_out_of_the_model():
    spec = {
        "features": ["amount_usd", "s_age_min", "s_out_n_7d", "pair_prior_n", "pair_gap_min"],
        "groups": {
            "own": ["amount_usd"],
            "history": ["s_age_min", "s_out_n_7d"],
            "pair": ["pair_prior_n", "pair_gap_min"],
        },
    }
    kept = model.model_spec(spec)
    assert kept["features"] == ["amount_usd", "s_out_n_7d", "pair_gap_min"]
    assert kept["groups"]["pair"] == ["pair_gap_min"]
    assert kept["excluded"] == ["s_age_min", "pair_prior_n"]


def test_rescoring_reads_the_models_of_a_run_and_fits_nothing(tmp_path, monkeypatch):
    paths, _ = made_up_features(tmp_path / "data")
    config = model.TrainConfig(
        trials=2, max_rounds=40, early_stopping_rounds=5, negative_rate=0.5, threads=2
    )
    first = model.train_model(paths, config, run_name="first", log_mlflow=False)

    def no_fit(*args, **kwargs):
        raise AssertionError("a rescore fits nothing")

    monkeypatch.setattr(model, "fit", no_fit)
    monkeypatch.setattr(model, "fit_shuffled", no_fit)
    monkeypatch.setattr(model.lgb, "train", no_fit)
    rescore = model.TrainConfig(**{**config.__dict__, "rescore_run": "first"})
    again = model.train_model(paths, rescore, run_name="first", log_mlflow=False)
    assert again["config"]["rescore_run"] == "first"
    assert again["hyperparameters"] == first["hyperparameters"]
    assert again["search"] == first["search"]
    for name in ("main", "no_graph", "no_rules", "shuffled_labels"):
        assert again["results"][name] == first["results"][name], name
    scores = pq.read_table(paths.model_run_dir("first") / "scores")
    assert scores.schema.field("score_main").type == "double"
