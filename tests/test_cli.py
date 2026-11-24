import pytest

from fincrime import cli


def test_without_a_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "download" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["download", "ingest", "check", "pipeline"])
def test_every_command_requires_a_known_dataset(command, capsys):
    with pytest.raises(SystemExit):
        cli.main([command, "--dataset", "XX-Tiny"])
    assert "invalid choice" in capsys.readouterr().err


def test_check_exits_non_zero_when_a_hard_check_fails(spark, make_dataset):
    from fincrime import ingest

    paths = make_dataset()
    ingest.ingest(spark, paths)
    # Drop an account so that transactions reference one that does not exist.
    accounts = spark.read.parquet(str(paths.silver("accounts"))).where("account != '10000A040'")
    accounts.localCheckpoint().write.mode("overwrite").parquet(str(paths.silver("accounts")))

    assert cli.main(["--data-dir", str(paths.data_dir), "check", "--dataset", "HI-Small"]) == 1
    assert '"passed": false' in paths.quality_report.read_text(encoding="utf-8")
