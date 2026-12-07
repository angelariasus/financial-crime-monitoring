from pathlib import Path

import pytest

from fincrime import cli


def test_without_a_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "download" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "download",
        "ingest",
        "check",
        "profile",
        "splits",
        "pipeline",
        "report",
        "rules",
        "rules-eval",
        "rules-report",
        "features",
        "train",
        "model-report",
        "gnn-train",
        "gnn-stack",
        "gnn-pipeline",
        "gnn-report",
        "cases",
        "prioritise",
        "prioritisation-report",
        "stream-prepare",
        "stream-produce",
        "stream-score",
        "stream-parity",
        "stream-report",
        "stream-topics",
        "graph-export",
        "graph-index",
        "graph-sync",
        "serve",
        "api-parity",
        "api-bench",
        "desk-bundle",
        "investigation-report",
        "investigation-pipeline",
        "untyped",
    ],
)
def test_every_command_requires_a_known_dataset(command, capsys):
    with pytest.raises(SystemExit):
        cli.main([command, "--dataset", "XX-Tiny"])
    assert "invalid choice" in capsys.readouterr().err


def test_split_options_default_to_a_separate_tail_and_exact_timestamps():
    args = cli.build_parser().parse_args(["splits", "--dataset", "HI-Small"])
    assert (args.tail, args.boundary) == ("separate", "timestamp")
    args = cli.build_parser().parse_args(
        ["pipeline", "--dataset", "HI-Small", "--profile", "--tail", "test"]
    )
    assert (args.profile, args.tail) == (True, "test")
    args = cli.build_parser().parse_args(["pipeline", "--dataset", "HI-Small", "--rules"])
    assert (args.rules, str(args.rules_config)) == (True, "config/scenarios.yaml")


def test_profile_and_splits_commands_write_gold(spark, make_dataset):
    from fincrime import ingest

    paths = make_dataset()
    ingest.ingest(spark, paths)
    base = ["--data-dir", str(paths.data_dir)]
    assert cli.main([*base, "profile", "--dataset", "HI-Small"]) == 0
    assert cli.main([*base, "splits", "--dataset", "HI-Small", "--tail", "drop"]) == 0
    assert paths.profile_summary.exists()
    assert '"tail_policy": "drop"' in paths.splits_file.read_text(encoding="utf-8")


def test_check_exits_non_zero_when_a_hard_check_fails(spark, make_dataset):
    from fincrime import ingest

    paths = make_dataset()
    ingest.ingest(spark, paths)
    # Drop an account so that transactions reference one that does not exist.
    accounts = spark.read.parquet(str(paths.silver("accounts"))).where("account != '10000A040'")
    accounts.localCheckpoint().write.mode("overwrite").parquet(str(paths.silver("accounts")))

    assert cli.main(["--data-dir", str(paths.data_dir), "check", "--dataset", "HI-Small"]) == 1
    assert '"passed": false' in paths.quality_report.read_text(encoding="utf-8")


def test_an_invalid_scenarios_file_is_reported_without_a_traceback(tmp_path, caplog):
    broken = tmp_path / "scenarios.yaml"
    broken.write_text("version: 2\n", encoding="utf-8")
    args = ["--data-dir", str(tmp_path), "rules", "--dataset", "HI-Small", "--config", str(broken)]
    assert cli.main(args) == 2
    assert "not a valid rule set" in caplog.text


def test_model_options_default_to_a_bounded_search_and_explained_alerts():
    args = cli.build_parser().parse_args(["train", "--dataset", "HI-Small"])
    assert (args.trials, args.negative_rate, args.validation_negative_rate) == (20, 0.25, 1.0)
    assert args.shap == "top:100"
    args = cli.build_parser().parse_args(["pipeline", "--dataset", "HI-Small", "--train"])
    assert (args.train, args.trials) == (True, 20)
    args = cli.build_parser().parse_args(["features", "--dataset", "HI-Medium"])
    assert args.config.as_posix() == "config/scenarios.yaml"


def test_gnn_fanout_is_parsed_per_hop(capsys):
    args = cli.build_parser().parse_args(["gnn-train", "--dataset", "HI-Small"])
    assert args.fanout == ((20, 20), (10, 10)) and args.arch == "pna"
    args = cli.build_parser().parse_args(
        ["gnn-train", "--dataset", "HI-Small", "--fanout", "5,3:2,1:1,1"]
    )
    assert args.fanout == ((5, 3), (2, 1), (1, 1))
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["gnn-train", "--dataset", "HI-Small", "--fanout", "5"])
    assert "not like" in capsys.readouterr().err


def test_gnn_defaults_match_the_training_config():
    """The command's defaults are those of the flow's GNNConfig() (kept in step by hand, so
    that building the parser imports no PyTorch)."""
    pytest.importorskip("torch")
    from fincrime.gnn_model import GNNConfig

    args = cli.build_parser().parse_args(["gnn-train", "--dataset", "HI-Small"])
    config = GNNConfig()
    for name in ("arch", "hidden", "fanout", "batch_size", "lr", "pos_weight", "negative_rate"):
        assert getattr(args, name) == getattr(config, name), name
    assert round(args.window_days * 1440) == config.window_min
    assert (args.max_epochs, args.patience, args.seed) == (
        config.max_epochs,
        config.patience,
        config.seed,
    )


def test_screening_commands_parse_without_spark():
    parser = cli.build_parser()
    args = parser.parse_args(["screening-bench", "--workers", "2"])
    assert (args.seed, args.target_recall, args.workers, args.rescreen) == (42, 0.95, 2, False)
    args = parser.parse_args(["screen", "--dataset", "HI-Small"])
    assert (args.fraction, args.listed_rate, args.hard_rate) == (0.2, 0.002, 0.02)
    args = parser.parse_args(["screen", "--names", "in.csv", "--output", "out.csv"])
    assert args.dataset is None and args.names.name == "in.csv"
    with pytest.raises(SystemExit):
        parser.parse_args(["screen"])  # needs --dataset or --names
    args = parser.parse_args(["screening-report", "--dataset", "HI-Small"])
    assert args.dataset == ["HI-Small"]
    assert parser.parse_args(["names-download"]).gleif_pages == 3


def test_screening_without_a_bench_is_reported_without_a_traceback(tmp_path, caplog):
    assert cli.main(["--data-dir", str(tmp_path), "screen", "--dataset", "HI-Small"]) == 1
    assert "screening-bench" in caplog.text


def test_prioritisation_commands_parse_with_the_settings_file():
    from fincrime.queue_settings import DEFAULT_SETTINGS_FILE

    assert cli.DEFAULT_SETTINGS_FILE == DEFAULT_SETTINGS_FILE
    parser = cli.build_parser()
    args = parser.parse_args(["cases", "--dataset", "HI-Small"])
    assert args.settings == Path("config/prioritisation.yaml")
    assert args.config == Path("config/scenarios.yaml")
    args = parser.parse_args(["prioritise", "--dataset", "HI-Small", "--run-name", "q1"])
    assert args.run_name == "q1"
    args = parser.parse_args(["prioritisation-report", "--dataset", "HI-Small", "HI-Medium"])
    assert args.dataset == ["HI-Small", "HI-Medium"]
    args = parser.parse_args(["pipeline", "--dataset", "HI-Small", "--prioritise"])
    assert args.prioritise and args.settings == Path("config/prioritisation.yaml")


def test_prioritise_without_cases_is_reported_without_a_traceback(tmp_path, caplog):
    assert cli.main(["--data-dir", str(tmp_path), "prioritise", "--dataset", "HI-Small"]) == 1
    assert "fincrime cases" in caplog.text


def test_an_invalid_settings_file_is_reported_without_a_traceback(tmp_path, caplog):
    broken = tmp_path / "settings.yaml"
    broken.write_text("version: 1\nstrategies: []\nqueue_strategy: x\n", encoding="utf-8")
    argv = ["--data-dir", str(tmp_path), "prioritise", "--dataset", "HI-Small"]
    assert cli.main([*argv, "--settings", str(broken)]) == 2
    assert "strategies" in caplog.text


def test_stream_commands_default_to_the_test_split_and_the_case_trigger():
    args = cli.build_parser().parse_args(["stream-score", "--dataset", "HI-Small", "--run", "r"])
    assert (args.split, args.operating_point, args.tag, args.start) == (
        "test",
        "budget_100",
        None,
        None,
    )
    args = cli.build_parser().parse_args(
        ["stream-produce", "--dataset", "HI-Small", "--speedup", "60", "--from", "2030-01-02T10:00"]
    )
    assert args.speedup == 60.0 and args.start.hour == 10 and args.end is None


def test_building_the_parser_imports_no_kafka_client():
    import subprocess
    import sys

    code = (
        "import sys; from fincrime import cli; cli.build_parser();"
        " assert 'confluent_kafka' not in sys.modules and 'pyspark' not in sys.modules;"
        " assert not {'neo4j', 'fastapi', 'streamlit', 'uvicorn'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_investigation_commands_parse_with_their_defaults():
    parser = cli.build_parser()
    args = parser.parse_args(["serve", "--dataset", "HI-Small"])
    assert (args.host, args.port, args.score_from, args.bundle) == ("127.0.0.1", 8000, "test", None)
    args = parser.parse_args(["desk-bundle", "--dataset", "HI-Small", "HI-Medium"])
    assert args.dataset == ["HI-Small", "HI-Medium"] and args.bundle_dir == Path("app/bundle")
    args = parser.parse_args(["api-parity", "--dataset", "HI-Small"])
    assert (args.url, args.single, args.batch) == ("http://localhost:8000", 2000, 1000)
    args = parser.parse_args(["graph-sync", "--dataset", "HI-Small", "--tag", "demo", "--reset"])
    assert (args.run, args.reset, args.idle_timeout) == ("sync", True, None)
    args = parser.parse_args(["stream-score", "--dataset", "HI-Small", "--run", "d", "--reset"])
    assert args.reset and args.first_message_timeout == 900.0


def test_graph_export_and_the_bundle_run_on_a_made_up_lake(tmp_path, caplog):
    from .investigation_lake import made_up_lake
    from .test_bundle import made_up_docs

    paths = made_up_lake(tmp_path / "data")
    base = ["--data-dir", str(paths.data_dir)]
    assert cli.main([*base, "graph-export", "--dataset", "HI-Small"]) == 0
    assert (paths.graph_import_dir / "import.args").exists()
    docs = made_up_docs(tmp_path)
    out = tmp_path / "bundle"
    command = ["desk-bundle", "--dataset", "HI-Small", "--bundle-dir", str(out)]
    assert cli.main([*base, *command, "--docs-dir", str(docs)]) == 0
    assert (out / "NOTICE").exists() and (out / "hi-small.json").exists()
    report = ["investigation-report", "--dataset", "HI-Small", "--bundle-dir", str(out)]
    assert cli.main([*base, *report, "--docs-dir", str(docs)]) == 0
    text = (docs / "investigation.md").read_text(encoding="utf-8")
    assert "neighbourhood_hop.cypher" in text and "/score/batch" in text
    assert "10:0000A0001" not in text  # no account of the lake in the write-up


def test_a_missing_lake_is_reported_without_a_traceback(tmp_path, caplog):
    assert cli.main(["--data-dir", str(tmp_path), "graph-export", "--dataset", "HI-Small"]) == 1
    assert "not found" in caplog.text
