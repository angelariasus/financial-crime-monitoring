import pytest

from fincrime import cli, report


def test_report_renders_every_figure_and_the_write_up(profiled_dataset, tmp_path):
    docs = tmp_path / "docs"
    written = report.render_report(profiled_dataset.data_dir, ["HI-Small"], docs)

    assert len(written) == len(report.FIGURES) + 1
    for name in report.FIGURES:
        png = docs / "figures" / f"{name}.png"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
    text = (docs / "eda.md").read_text(encoding="utf-8")
    assert text.startswith("# Exploratory analysis: AMLworld HI-Small")
    assert "CDLA-Sharing-1.0" in text
    for name in report.FIGURES:
        assert f"figures/{name}.png" in text
    # Numbers come from the made-up profile: 7 transactions, 4 laundering.
    assert "| transactions | 7 |" in text
    assert "| laundering transactions | 4 (1 in 2) |" in text


def test_report_names_the_command_that_is_missing(tmp_path):
    with pytest.raises(report.MissingProfileError, match="fincrime profile --dataset HI-Small"):
        report.render_report(tmp_path / "data", ["HI-Small"], tmp_path / "docs")


def test_report_command_takes_several_datasets(profiled_dataset, tmp_path):
    docs = tmp_path / "docs"
    args = ["--data-dir", str(profiled_dataset.data_dir), "report", "--dataset", "HI-Small"]
    assert cli.main([*args, "--docs-dir", str(docs)]) == 0
    assert (docs / "eda.md").exists()
    parsed = cli.build_parser().parse_args(["report", "--dataset", "HI-Small", "HI-Medium"])
    assert parsed.dataset == ["HI-Small", "HI-Medium"]
