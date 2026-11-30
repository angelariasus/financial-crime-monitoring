"""The desk's bundle: built from the made-up lake, pseudonymised, capped and read back."""

import json

import pytest

from fincrime.bundle_build import (
    BundleBuildError,
    BundleSettings,
    Pseudonyms,
    build_bundle,
    check_pseudonymised,
    pseudonym,
)
from fincrime.desk.bundle import BundleBackend, BundleError, datasets

from .investigation_lake import key, made_up_lake

FINDINGS = """\
findings:
- id: VAL-01
  severity: high
  component: made-up component
  title: A made-up finding
  datasets: [HI-Small]
  recommendation: Look again.
  status: open
"""


def made_up_docs(root):
    docs = root / "docs"
    (docs / "model_cards").mkdir(parents=True)
    (docs / "validation_findings.yaml").write_text(FINDINGS, encoding="utf-8")
    (docs / "model_cards" / "made_up.md").write_text("# A made-up card\n", encoding="utf-8")
    return docs


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("bundle")
    paths = made_up_lake(root / "data")
    docs = made_up_docs(root)
    out = root / "bundle"
    manifest = build_bundle(paths.data_dir, ["HI-Small"], out, docs)
    return paths, docs, out, manifest


def test_the_bundle_holds_the_chosen_cases_and_their_transfers(built):
    _, _, out, manifest = built
    assert manifest["totals"]["cases"] == 3
    document = json.loads((out / "hi-small.json").read_text(encoding="utf-8"))
    typologies = [c["label_typologies"] for c in document["cases"]]
    # Two laundering cases within capacity of distinct typologies, then one without laundering.
    assert typologies == [["CYCLE"], ["FAN-OUT"], []]
    assert document["cases"][2]["label_laundering"] is False
    # Each case's window, the transfers among its counterparties and its attempts' transfers.
    assert manifest["totals"]["transfers"] == len(document["transfers"]) < 40
    assert document["summary"]["findings"][0]["id"] == "VAL-01"
    assert document["queue_days"]["test"][0]["cases"] == 3


def test_every_identifier_is_a_pseudonym(built):
    _paths, _, out, _ = built
    text = (out / "hi-small.json").read_text(encoding="utf-8")
    for original in (key(10, 1), "case-a1", f"{1:024x}", "E001", "Made-up Bank #1"):
        assert original not in text
    assert pseudonym("account", key(10, 1)) in text
    assert pseudonym("case", "case-a1") in text
    # The reason texts are rewritten too: the account key and the transaction id prefix.
    document = json.loads(text)
    model = next(r for r in document["cases"][0]["reasons"] if r["code"] == "score")
    assert pseudonym("account", key(10, 2)) in model["text"]
    assert "TX-" in model["text"]
    assert check_pseudonymised(text, [key(10, 1)]) == []


def test_the_build_is_reproducible_and_carries_the_notice(built, tmp_path):
    paths, docs, out, _ = built
    again = tmp_path / "again"
    build_bundle(paths.data_dir, ["HI-Small"], again, docs)
    for name in ("hi-small.json", "manifest.json", "NOTICE"):
        assert (again / name).read_bytes() == (out / name).read_bytes()
    notice = (out / "NOTICE").read_text(encoding="utf-8")
    assert "CDLA-Sharing-1.0" in notice and "IBM" in notice and "pseudonym" in notice


def test_the_cap_on_transfers_fails_the_build(built, tmp_path):
    paths, docs, _, _ = built
    with pytest.raises(BundleBuildError, match="more than 5"):
        build_bundle(
            paths.data_dir, ["HI-Small"], tmp_path / "b", docs, BundleSettings(max_transfers=5)
        )


def test_a_leaked_identifier_is_found():
    names = Pseudonyms()
    names.of("account", "10:0000A0001")
    assert check_pseudonymised("paid 10:0000A0001", names.originals)
    assert check_pseudonymised("id 0123456789abcdef01234567", []) == ["0123456789abcdef01234567"]
    assert names.text("sent to 10:0000A0001") == f"sent to {pseudonym('account', '10:0000A0001')}"


def test_the_backend_answers_from_the_bundle(built):
    _, _, out, _ = built
    assert datasets(out) == ["HI-Small"]
    backend = BundleBackend(out, "HI-Small")
    queue = backend.queue("test", capacity_only=False)
    assert [c["rank"] for c in queue] == [1, 2, 3]
    assert [c["rank"] for c in backend.queue("test")] == [1, 2]
    assert backend.queue("test", typology="FAN-OUT")[0]["typologies"] == ["FAN-OUT"]
    case = backend.case(queue[0]["case_id"])
    subject = case["case"]["account_key"]
    assert subject.startswith("ACC-") and case["transfers"] and case["alerts"]
    assert case["case"]["reasons"][0]["code"] == "model_max"
    window = (case["case"]["window_start"], case["case"]["window_end"])
    cycles = backend.cycles(subject, *window, hops=3)
    assert any(len(p) == 3 for p in cycles["paths"])
    assert backend.fan(queue[1]["case_id"])["fan_out"] == 3
    assert backend.account(subject)["activity"]["sent"] > 0
    assert backend.search_accounts(subject[:6])
    with pytest.raises(BundleError):
        BundleBackend(out, "HI-Medium")
