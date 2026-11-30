"""The investigator desk in bundle mode, page by page, with Streamlit's AppTest on a bundle
built from the made-up lake."""

from pathlib import Path

import pytest

from .test_bundle import built  # noqa: F401  (the module's bundle fixture)

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def desk(built, monkeypatch):  # noqa: F811
    from streamlit.testing.v1 import AppTest

    _, _, out, _ = built
    monkeypatch.setenv("FINCRIME_DESK_MODE", "bundle")
    monkeypatch.setenv("FINCRIME_DESK_BUNDLE", str(out))

    def run(page: str, **params: str) -> AppTest:
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.query_params["page"] = page
        for key, value in params.items():
            at.query_params[key] = value
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return at

    return run


def test_the_queue_lists_the_cases_and_opens_one(desk):
    at = desk("Queue")
    assert at.header[0].value == "Case queue"
    frame = at.dataframe[0].value
    assert list(frame["rank"]) == [1, 2, 3]
    assert "laundering (label)" in frame.columns
    at.checkbox(key="queue_capacity").check().run()
    assert list(at.dataframe[0].value["rank"]) == [1, 2]
    at.button(key="queue_open").click().run()
    assert at.query_params["page"] == "Case"
    assert at.header[0].value == "Case"


def test_the_case_shows_reasons_timeline_and_graph(desk, built):  # noqa: F811
    import json

    _, _, out, _ = built
    case_id = json.loads((out / "hi-small.json").read_text(encoding="utf-8"))["cases"][0]["case_id"]
    at = desk("Case", case=case_id)
    texts = " ".join(m.value for m in at.markdown)
    assert "Rules that fired" in texts and "SHAP" in texts
    assert any("Label: laundering" in w.value for w in at.warning)
    assert at.dataframe  # the transfers
    # Hiding the labels removes them from the page.
    at.toggle(key="labels").set_value(False).run()
    assert not any("Label" in w.value for w in at.warning)
    assert "laundering (label)" not in at.dataframe[-1].value.columns if at.dataframe else True


def test_account_search_and_neighbourhood(desk):
    at = desk("Account", account="ACC-")
    assert at.selectbox(key="account_choice").options
    assert any(m.label == "Sent" for m in at.metric)


@pytest.mark.parametrize(
    "query",
    ["Neighbourhood", "Cycles", "Fan-in / fan-out", "Shared counterparties", "Case subgraph"],
)
def test_every_investigation_query_runs(desk, query):
    at = desk("Investigate")
    at.selectbox(key="query_kind").select(query).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error


def test_monitoring_shows_results_findings_and_cards(desk):
    at = desk("Monitoring")
    labels = [m.label for m in at.metric]
    assert "Attempts reached (test)" in labels
    assert any("VAL-01" in str(d.value["id"].tolist()) for d in at.dataframe if "id" in d.value)
    assert at.selectbox(key="model_card").options == ["made_up"]
