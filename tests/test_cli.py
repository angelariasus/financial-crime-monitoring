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
