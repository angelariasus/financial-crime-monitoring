"""The GNN on made-up rows (CPU): scores up to a cut-off ignore later rows, no label is an
input, test labels never reach the model, and the training and stacking jobs run, resume and
read test once. Skipped where PyTorch is not installed (``uv sync --group gnn`` adds it)."""

import ast
import inspect
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from fincrime import gnn_data, gnn_model  # noqa: E402
from fincrime import model as lgbm  # noqa: E402
from fincrime.gnn_data import TemporalSampler  # noqa: E402

from .test_features import CUT, altered, made_up_rows  # noqa: E402
from .test_gnn_data import write_lake  # noqa: E402

SMALL = gnn_model.GNNConfig(
    hidden=16,
    fanout=((4, 4), (2, 2)),
    batch_size=64,
    max_epochs=2,
    patience=1,
    negative_rate=0.5,
    validation_negative_rate=1.0,
    workers=0,
)
CPU = torch.device("cpu")


@pytest.mark.parametrize("arch", ["pna", "gin"])
def test_scores_up_to_a_cut_ignore_every_later_row(tmp_path, arch):
    rows = made_up_rows()
    original = gnn_data.load_graph(write_lake(tmp_path / "a", rows))
    changed = gnn_data.load_graph(write_lake(tmp_path / "b", altered(rows), labelled=False))
    config = gnn_model.GNNConfig(**{**SMALL.__dict__, "arch": arch})
    sampler = TemporalSampler(original, config.fanout, config.window_min)
    torch.manual_seed(0)
    net = gnn_model.EdgeClassifier(config, *gnn_model.degree_histograms(sampler, np.arange(64), 64))
    before = np.flatnonzero(original.minute <= gnn_data._minute_of(CUT))
    a = gnn_model.predict(net, sampler, before, config, CPU)
    other = TemporalSampler(changed, config.fanout, config.window_min)
    b = gnn_model.predict(net, other, before, config, CPU)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
    # Rows after the cut do score differently: the comparison is not vacuous.
    n = len(before)
    later = gnn_model.predict(net, sampler, np.arange(n, n + 40), config, CPU)
    moved = gnn_model.predict(net, other, np.arange(n, n + 40), config, CPU)
    assert not np.allclose(later, moved)


def test_edge_inputs_name_no_label():
    tree = ast.parse(inspect.getsource(gnn_model.edge_inputs))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"is_laundering", "y", "labels", "typed", "typology"}
    assert len(gnn_model.EDGE_FEATURES) == 10


def made_up_lake(root):
    rows = made_up_rows()
    ids = [r[0] for r in rows if r[11]]
    patterns = pa.table(
        {
            "transaction_id": ids[::2],
            "attempt_id": [i // 2 for i in range(len(ids[::2]))],
            "typology": ["FAN-OUT", "CYCLE"] * (len(ids[::2]) // 2)
            + ["CYCLE"] * (len(ids[::2]) % 2),
        }
    )
    return write_lake(root, rows, patterns=patterns), rows


@pytest.fixture
def one_thread():
    """Sums over edges in one thread, so that two identical fits give identical weights."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_test_labels_never_reach_the_model(tmp_path, one_thread):
    paths, _ = made_up_lake(tmp_path / "data")
    prepared = gnn_model.prepare(paths)
    train, validation = prepared.split("train"), prepared.split("validation")
    stop = gnn_model.stop_set(validation, prepared.y, 1.0, 0)
    weights = []
    for i, y in enumerate((prepared.y, _flip(prepared.y, prepared.codes >= 2))):
        net, _ = gnn_model.fit(prepared.graph, y, train, stop, SMALL, tmp_path / f"run-{i}", CPU)
        weights.append(torch.cat([p.detach().flatten() for p in net.state_dict().values()]))
    assert torch.equal(weights[0], weights[1])


def _flip(y: np.ndarray, where: np.ndarray) -> np.ndarray:
    out = y.copy()
    out[where] = 1 - out[where]
    return out


def test_training_runs_resumes_and_reads_test_once(tmp_path, monkeypatch):
    paths, _ = made_up_lake(tmp_path / "data")
    seen: list[str] = []
    real_predict = gnn_model.predict
    prepared = gnn_model.prepare(paths)
    split_of = {int(code): name for name, code in gnn_data.SPLIT_CODES.items()}

    def recording(net, sampler, seeds, config, device, workers=None):
        seen.append("+".join(sorted({split_of[int(c)] for c in prepared.codes[seeds]})))
        return real_predict(net, sampler, seeds, config, device, workers)

    monkeypatch.setattr(gnn_model, "predict", recording)
    document = gnn_model.train_gnn(paths, SMALL, run_name="t", log_mlflow=False)
    assert seen[: document["epochs_run"]] == ["validation"] * document["epochs_run"]
    assert seen[document["epochs_run"] :] == ["validation", "test", "tail"]
    assert "train" not in "".join(seen)
    result = document["results"]["gnn"]
    assert set(result) == {"validation", "test", "tail", "test_with_tail"}
    best = result["test"]["points"]["best_f1"]
    assert {"attempt_recall", "account_recall", "untyped_recall", "typology_recall"} <= set(best)
    names = [p["name"] for p in document["operating_points"]["gnn"]]
    assert names[0] == "best_f1" and "budget_10" in names
    out_dir, model_dir = gnn_model.gnn_dirs(paths, "t")
    assert (out_dir / "metrics.json").exists() and (model_dir / "best.pt").exists()
    scores = pq.read_table(out_dir / "scores" / "test.parquet")
    assert scores.num_rows == int((prepared.codes == 2).sum())

    # A second run reads the checkpoint and the saved scores: nothing is fitted or scored again.
    seen.clear()
    again = gnn_model.train_gnn(paths, SMALL, run_name="t", log_mlflow=False)
    assert seen == []
    assert again["history"] == document["history"]
    assert again["results"]["gnn"]["test"]["pr_auc"] == result["test"]["pr_auc"]

    with pytest.raises(gnn_model.GNNError, match="other settings"):
        gnn_model.train_gnn(
            paths,
            gnn_model.GNNConfig(**{**SMALL.__dict__, "lr": 0.1}),
            run_name="t",
            log_mlflow=False,
        )


def made_up_champion(paths, rows) -> None:
    """A feature table of two columns for the made-up rows, and a LightGBM run to stack on."""
    import datetime as dt

    cutoffs = json.loads(paths.splits_file.read_text("utf-8"))["cutoffs"]
    from fincrime.splits import SplitCutoffs

    bounds = SplitCutoffs.from_dict(cutoffs)
    rng = np.random.default_rng(0)
    by_split: dict[str, list] = {}
    for r in rows:
        by_split.setdefault(bounds.split_of(r[1]), []).append(r)
    for split, members in by_split.items():
        directory = paths.features_table / f"split={split}"
        directory.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "transaction_id": [r[0] for r in members],
                    "timestamp": pa.array([r[1] for r in members], pa.timestamp("us")),
                    "amount": np.array([float(r[6]) for r in members], np.float32),
                    "noise": rng.normal(size=len(members)).astype(np.float32),
                }
            ),
            directory / "part-0.parquet",
        )
    paths.features_file.write_text(
        json.dumps(
            {
                "features": ["amount", "noise"],
                "groups": {"own": ["amount"], "history": ["noise"]},
                "categorical": [],
                "generated_at": dt.datetime(2030, 1, 1).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    run = paths.model_run_dir("lgbm-x")
    run.mkdir(parents=True)
    hyper = {**lgbm.BASE_PARAMS, "seed": 1, "learning_rate": 0.1, "num_leaves": 7}
    hyper |= {"min_child_samples": 5, "feature_fraction": 1.0, "bagging_fraction": 1.0}
    hyper |= {"lambda_l2": 1.0, "scale_pos_weight": 5.0}
    config = {
        "negative_rate": 1.0,
        "validation_negative_rate": 1.0,
        "max_rounds": 30,
        "early_stopping_rounds": 10,
    }
    (run / "metrics.json").write_text(
        json.dumps({"hyperparameters": hyper, "config": config}), encoding="utf-8"
    )
    paths.latest_model_file.write_text(json.dumps({"run": "lgbm-x"}), encoding="utf-8")


def test_stacking_uses_out_of_fold_scores_and_reads_test_last(tmp_path):
    paths, rows = made_up_lake(tmp_path / "data")
    made_up_champion(paths, rows)
    gnn_model.train_gnn(paths, SMALL, run_name="s", log_mlflow=False)
    document = gnn_model.stack_gnn(paths, "s", log_mlflow=False)
    assert [f["fold"] for f in document["folds"]] == [0, 1]
    assert document["features"] == 3
    stacked = document["results"]["stack"]
    assert set(stacked) == {"validation", "test", "tail", "test_with_tail"}
    assert "train" in document["results"]["fold_gnn"]
    _, model_dir = gnn_model.gnn_dirs(paths, "s")
    saved = sorted(p.stem for p in (model_dir / "stack" / "scores").glob("*.npy"))
    # Each fold model scored the other fold of train, never its own.
    assert "fold-0-on-1" in saved and "fold-1-on-0" in saved
    assert "fold-0-on-0" not in saved and "fold-1-on-1" not in saved
    # Rerunning reads every saved model and score.
    again = gnn_model.stack_gnn(paths, "s", log_mlflow=False)
    assert again["results"]["stack"]["test"]["pr_auc"] == stacked["test"]["pr_auc"]

    # The report renders from these aggregates, with a champion shaped like a LightGBM run.
    from fincrime.gnn_report import GNN_FIGURES, render_gnn_report

    out_dir, _ = gnn_model.gnn_dirs(paths, "s")
    gnn = json.loads((out_dir / "metrics.json").read_text("utf-8"))
    champion_file = paths.model_run_dir("lgbm-x") / "metrics.json"
    champion = json.loads(champion_file.read_text("utf-8"))
    champion |= {
        "run": "lgbm-x",
        "results": {"main": gnn["results"]["gnn"]},
        "curves": gnn["curves"],
        "search": [{"seconds": 2.0}],
        "timings_s": {"test": 1.0},
        "rows": {"scored": {"test": 10, "tail": 2}},
        "peak_python_rss_gib": 1.0,
    }
    champion_file.write_text(json.dumps(champion), encoding="utf-8")
    written = render_gnn_report(paths.data_dir, ["HI-Small"], tmp_path / "docs")
    assert {p.stem for p in written} == {*GNN_FIGURES, "gnn"}
    text = (tmp_path / "docs" / "gnn.md").read_text("utf-8")
    assert "## Champion and challenger" in text and "## Stacking" in text
    assert "CDLA-Sharing-1.0" in text


@pytest.mark.parametrize("hexadecimal", [True, False])
def test_id_index_finds_every_id_once(hexadecimal):
    rng = np.random.default_rng(0)
    ids = [rng.bytes(12).hex() if hexadecimal else f"t{i:05d}" for i in range(500)]
    index = gnn_model.IdIndex(pa.array(ids))
    assert (index._keys is not None) == hexadecimal
    query = [ids[i] for i in (7, 499, 0, 7)] + ["0" * 24, "absent"]
    assert list(index.positions(np.array(query, dtype=object))) == [7, 499, 0, 7, -1, -1]
    # A key shared by two ids (the same first 16 digits) falls back on the set lookup.
    twins = pa.array(["a" * 16 + "00000001", "a" * 16 + "00000002"])
    assert gnn_model.IdIndex(twins)._keys is None
    assert list(gnn_model.IdIndex(twins).positions(twins)) == [0, 1]


def test_fold_seeds_are_consecutive_blocks():
    blocks = gnn_model.fold_seeds(np.arange(10)[::-1], 2)
    assert [list(b) for b in blocks] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_gpu_check_runs_a_cuda_operation():
    info = gnn_model.gnn_check()
    assert info["matmul_ok"] and info["capability"].startswith("sm_")
