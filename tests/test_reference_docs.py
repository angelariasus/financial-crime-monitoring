"""The reference documents and the rescoring rule, on the made-up lake of the validation tests."""

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime import cli, reference_docs, rescoring
from fincrime.datasets import DatasetPaths

from .test_validation import made_up_lake

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    return made_up_lake(tmp_path_factory.mktemp("reference") / "data")


def test_reference_docs_follow_the_code_and_read_no_rows(lake, tmp_path):
    docs = tmp_path / "docs"
    written = reference_docs.write_reference_docs(
        lake.data_dir, ["HI-Small"], docs, ROOT / "docker-compose.yml"
    )
    assert [p.name for p in written] == ["architecture.md", "methodology.md", "data_dictionary.md"]
    architecture = (docs / "architecture.md").read_text(encoding="utf-8")
    assert "```mermaid" in architecture
    for service in ("spark", "gnn", "kafka", "neo4j", "api", "desk-bundle"):
        assert f"| `{service}` |" in architecture
    for command in ("ingest", "features", "untyped", "reference-docs"):
        assert f"| `{command}` |" in architecture
    assert "localhost:9094" in architecture and "localhost:4040" in architecture
    dictionary = (docs / "data_dictionary.md").read_text(encoding="utf-8")
    assert "`gold/features/transactions`" in dictionary
    assert "`silver/transactions`" in dictionary
    # Schemas only: no transaction id of the lake appears.
    ids = pq.read_table(lake.silver("transactions"), columns=["transaction_id"])
    text = architecture + dictionary + (docs / "methodology.md").read_text(encoding="utf-8")
    assert not any(i in text for i in ids["transaction_id"].to_pylist()[:200])
    assert "CDLA-Sharing-1.0" in dictionary


def test_features_are_described_from_their_names():
    describe = reference_docs.describe_feature
    assert describe("s_out_usd_7d") == "sender's dollars sent in the previous 7 days"
    assert describe("r_in_cp_1h") == "receiver's distinct senders paid by in the previous hour"
    assert describe("r_gap_min") == "receiver's minutes since the previous transfer"
    assert "fan_out" in describe("s_rule_fan_out_score")
    assert describe("rule_ach_new_payee") == "the transfer is a `ach_new_payee` candidate"
    assert describe("pair_prior_usd").startswith("their dollars")


def _copy_run(lake: DatasetPaths, root: Path) -> DatasetPaths:
    """The lake's champion as a first run under ``root``, with the same lake layout."""
    first = DatasetPaths(root, lake.dataset)
    run = json.loads(lake.latest_model_file.read_text(encoding="utf-8"))["run"]
    shutil.copytree(lake.model_run_dir(run), first.model_run_dir(run))
    first.latest_model_file.write_text(lake.latest_model_file.read_text("utf-8"), "utf-8")
    return first


def test_the_rescoring_rule_reads_validation_and_reports_test(lake, tmp_path):
    first = _copy_run(lake, tmp_path / "baseline")
    effect = rescoring.rescore_effect(first.data_dir, lake.data_dir, lake.dataset)
    assert effect["verdict"] == "rescore"
    assert effect["validation"]["scores_changed"] == 0
    assert all(c["changed_side"] == 0 for c in effect["test"]["decisions"].values())
    # Move the first run's validation scores: the rule now asks for a refit.
    run = effect["run_before"]
    path = first.model_run_dir(run) / "scores" / "validation.parquet"
    table = pq.read_table(path)
    moved = table.set_column(
        table.schema.get_field_index("score_main"),
        "score_main",
        pa.array(np.zeros(table.num_rows, dtype=np.float32)),
    )
    pq.write_table(moved, path)
    assert rescoring.rescore_effect(first.data_dir, lake.data_dir, lake.dataset)["verdict"] == (
        "retrain"
    )
    assert rescoring.rescore_effect(tmp_path / "none", lake.data_dir, lake.dataset) is None


def test_reference_docs_command_requires_a_known_dataset(capsys):
    with pytest.raises(SystemExit):
        cli.main(["reference-docs", "--dataset", "XX-Tiny"])
    assert "invalid choice" in capsys.readouterr().err
