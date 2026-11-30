"""The investigation graph's bulk files, on the made-up lake of ``investigation_lake``."""

import csv
import json

import pytest

from fincrime import cypher
from fincrime.graph_export import TRANSFER_COLUMNS, export_graph, import_arguments
from fincrime.graph_store import read_csv

from .investigation_lake import HUB, key, made_up_lake


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    paths = made_up_lake(tmp_path_factory.mktemp("graph") / "data")
    return paths, export_graph(paths)


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_node_and_relationship_file_is_written_with_counts(exported):
    paths, document = exported
    out = paths.graph_import_dir
    assert document["counts"]["Account"] == 11
    assert document["counts"]["TRANSFER"] == document["transfers"]["scored"] + 40
    assert document["transfers"]["laundering"] == 6
    assert json.loads((paths.graph_dir / "export.json").read_text())["counts"] == document["counts"]
    for name in ("accounts", "entities", "banks", "attempts", "cases", "alerts", "raised_on"):
        assert (out / f"{name}.csv").exists()
    header = next(csv.reader((out / "transfers-header.csv").open(encoding="utf-8")))
    assert tuple(header) == TRANSFER_COLUMNS
    # Day files have no header: the header file comes first in the import's file group.
    first = (out / "transfers" / "2030-01-01.csv").read_text(encoding="utf-8").splitlines()[0]
    assert not first.startswith('":START_ID')


def test_transfers_carry_split_score_rules_and_labels(exported):
    paths, _ = exported
    rows = read_csv(
        paths.graph_import_dir / "transfers" / "2030-01-04.csv",
        header=paths.graph_import_dir / "transfers-header.csv",
    )
    cycle = [r for r in rows if r.get("typology") == "CYCLE"]
    assert len(cycle) == 3 and all(r["laundering"] and r["attempt_id"] == 1 for r in cycle)
    assert all(r["split"] == "test" and r["score"] == pytest.approx(0.97) for r in cycle)
    # The decimal is written as published and read back as a double.
    assert {r["amount_paid"] for r in cycle} == {9000.0, 8900.0, 8800.0}
    fan = [r for r in rows if r.get("typology") == "FAN-OUT"]
    assert all(r["amount_usd"] == pytest.approx(3300.0) for r in fan)  # euros at 1.1
    alerted = [r for r in rows if r.get("rule_alerts")]
    assert [r["rule_alerts"] for r in alerted] == [["ach_cross_bank_large"]]
    train = read_csv(
        paths.graph_import_dir / "transfers" / "2030-01-01.csv",
        header=paths.graph_import_dir / "transfers-header.csv",
    )
    assert all(r["split"] == "train" and "score" not in r for r in train)  # no score: no field


def test_alerts_are_raised_on_accounts_and_cases_include_known_alerts_only(exported):
    paths, _ = exported
    raised = {
        (r[":START_ID(Alert)"], r[":END_ID(Account)"])
        for r in _rows(paths.graph_import_dir / "raised_on.csv")
    }
    # A transaction alert on both ends of its transfer, an account alert on its account.
    assert ("al-tx", key(10, 1)) in raised and ("al-tx", key(10, 2)) in raised
    assert ("al-fan", key(10, 4)) in raised
    includes = {
        (r[":START_ID(Case)"], r[":END_ID(Alert)"])
        for r in _rows(paths.graph_import_dir / "includes.csv")
    }
    # Below-the-line hits and alert ids absent from gold/alerts are left out.
    assert includes == {("case-a1", "al-tx"), ("case-a4", "al-fan")}


def test_cases_hold_windows_reasons_and_typology_labels(exported):
    paths, _ = exported
    cases = {r["case_id"]: r for r in read_csv(paths.graph_import_dir / "cases.csv")}
    a1 = cases["case-a1"]
    assert a1["window_end"] - a1["window_start"] == 1440
    assert a1["label_typologies"] == ["CYCLE"] and a1["label_laundering"] is True
    assert json.loads(a1["reasons"])[0]["code"] == "model_max"
    # A validation case starts at the later of its day and the split's start.
    assert cases["case-val"]["window_end"] - cases["case-val"]["window_start"] == 720
    accounts = {r["key"]: r for r in read_csv(paths.graph_import_dir / "accounts.csv")}
    assert accounts[HUB]["high_degree"] is True and accounts[key(10, 1)]["high_degree"] is False


def test_the_argument_file_lists_files_before_flags():
    text = import_arguments("HI-Small", {"transfer_parts": ["2030-01-01.csv", "2030-01-02.csv"]})
    lines = text.splitlines()
    files = [i for i, line in enumerate(lines) if line.startswith(("--nodes", "--relationships"))]
    flags = [
        i for i, line in enumerate(lines) if not line.startswith(("--nodes", "--relationships"))
    ]
    # --nodes and --relationships take any number of values: the database name that follows
    # the argument file must not come right after one of them.
    assert max(files) < min(flags)
    assert lines[-1] == "--overwrite-destination=true"
    transfer = next(line for line in lines if line.startswith("--relationships=TRANSFER="))
    assert transfer.endswith(
        "/import/HI-Small/transfers-header.csv,/import/HI-Small/transfers/2030-01-01.csv,"
        "/import/HI-Small/transfers/2030-01-02.csv"
    )


def test_queries_load_and_take_hops_only_as_a_bounded_whole_number():
    for name in cypher.NAMES:
        assert cypher.source(name).startswith("//")
    assert "{{hops}}" not in cypher.query("cycles", hops=3)
    for bad in (0, 7, "2", 2.0, True):
        with pytest.raises(ValueError):
            cypher.query("money_paths", hops=bad)
    assert len(cypher.statements("schema")) == 10
