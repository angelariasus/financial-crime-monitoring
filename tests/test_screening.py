"""Blocking and scoring of the screener against a made-up list."""

import pandas as pd
import pytest

from fincrime.names import ORGANIZATION, PERSON
from fincrime.screening import (
    FEATURES,
    Query,
    Screener,
    ScreeningConfig,
    ScreeningIndex,
    agreement,
    queries_from_frame,
    score_pairs,
    token_keys,
)

# (list, uid, type, primary name, aliases as (name, quality), birth years, countries)
LIST = [
    (
        "SDN",
        1,
        "individual",
        "Odalys Quenbury",
        [("Odalis Quenburi", "strong")],
        [1961],
        ["Lemuria"],
    ),
    (
        "SDN",
        2,
        "individual",
        "Mohammed Zarif Abdulqandil",
        [("Abu Zarif", "weak")],
        [1970],
        ["Atlantis"],
    ),
    (
        "SDN",
        3,
        "entity",
        "Fabrikam Northwind Trading LLC",
        [("Fabnorth", "strong")],
        [],
        ["Atlantis"],
    ),
    ("SDN", 4, "entity", "Contoso Bank of Lemuria", [], [], ["Lemuria"]),
    ("SDN", 5, "vessel", "Sea Wanderer", [], [], []),
    ("CONS", 6, "individual", "Petr Ivanovek", [], [], []),
]


def make_list() -> tuple[pd.DataFrame, pd.DataFrame]:
    entries, names = [], []
    for lst, uid, kind, primary, aliases, years, countries in LIST:
        entries.append(
            {
                "list": lst,
                "uid": uid,
                "entity_type": kind,
                "name": primary,
                "birth_years": years,
                "countries": countries,
            }
        )
        names.append(
            {
                "name_id": f"{lst}:{uid}:0",
                "list": lst,
                "uid": uid,
                "entity_type": kind,
                "name_type": "primary",
                "quality": "strong",
                "name": primary,
            }
        )
        for i, (alias, quality) in enumerate(aliases, start=1):
            names.append(
                {
                    "name_id": f"{lst}:{uid}:{i}",
                    "list": lst,
                    "uid": uid,
                    "entity_type": kind,
                    "name_type": "aka",
                    "quality": quality,
                    "name": alias,
                }
            )
    return pd.DataFrame(names), pd.DataFrame(entries)


@pytest.fixture(scope="module")
def screener() -> Screener:
    names, entries = make_list()
    return Screener(ScreeningIndex(names, entries), ScreeningConfig(threshold=0.8))


def entry_uids(screener: Screener, query: Query) -> set[int]:
    pairs = screener.pairs(query)
    return {int(screener.index.entries["uid"].iat[p["entry_index"]]) for p in pairs}


@pytest.mark.parametrize(
    ("variant", "uid"),
    [
        ("Odalys Quenbury", 1),
        ("QUENBURY, Odalys", 1),  # reordered
        ("O. Quenbury", 1),  # initial
        ("Odalys Quennbury", 1),  # insertion
        ("Odalys Quenbry", 1),  # deletion
        ("Odalys Quenbary", 1),  # substitution
        ("Odalys Qeunbury", 1),  # transposition
        ("Muhammad Zarif Abdul Qandil", 2),  # transliteration, split token
        ("Mohamad Zarif", 2),  # missing token, variant spelling
        ("Fabrikam Northwind Trdg Ltd", 3),  # abbreviation, other legal form
        ("FABNORTH", 3),  # alias
        ("Contoso Bank Lemuria S.A.", 4),
        ("Petr Ivanoveck", 6),
        ("Пётр Ивановек", 6),  # Cyrillic
    ],
)
def test_blocking_finds_known_variants(screener, variant, uid):
    assert uid in entry_uids(screener, Query(variant))


def test_weak_aliases_are_not_screened_unless_asked():
    names, entries = make_list()
    default = Screener(ScreeningIndex(names, entries))
    with_weak = Screener(ScreeningIndex(names, entries, include_weak_aliases=True))
    query = [Query("Abu Zarif", PERSON)]
    # Without the weak alias, the query only meets the primary name, partly.
    assert default.screen(query).iloc[0]["matched_name_type"] == "primary"
    assert default.screen(query).iloc[0]["score"] < 1.0
    top = with_weak.screen(query).iloc[0]
    assert (top["uid"], top["matched_name"], top["score"]) == (2, "Abu Zarif", 1.0)


def test_an_unrelated_name_has_no_strong_hit(screener):
    result = screener.screen([Query("Wilhelmina Xystarch", PERSON)])
    assert result.empty or not result["alert"].any()


def test_exact_name_scores_one_and_alerts(screener):
    result = screener.screen([Query("Contoso Bank of Lemuria", ORGANIZATION)])
    top = result.iloc[0]
    assert (top["uid"], top["rank"], top["score"], top["alert"]) == (4, 1, 1.0, True)


def test_scores_fall_as_the_name_moves_away(screener):
    """More edits never score higher: exact >= one typo >= two typos >= unrelated."""
    names = ["Odalys Quenbury", "Odalys Quenbiry", "Odalis Kuenbiry", "Odalys Brandtmeier"]
    result = screener.screen([Query(n, PERSON) for n in names])
    scores = []
    for i in range(len(names)):
        rows = result[(result["query"] == i) & (result["uid"] == 1)]
        scores.append(rows["score"].max() if len(rows) else 0.0)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 1.0 and scores[1] > scores[3]


def test_every_feature_is_monotone_in_the_score():
    """Raising any feature of a pair, with non-negative weights, never lowers its score."""
    base = {f: 0.5 for f in FEATURES} | {
        "type_mismatch": 0.0,
        "year_match": 0.0,
        "year_mismatch": 0.0,
        "country_match": 0.0,
    }
    config = ScreeningConfig()
    for feature in FEATURES:
        frame = pd.DataFrame([base, base | {feature: 0.9}])
        low, high = score_pairs(frame, config)
        assert high >= low, feature


def test_attributes_adjust_the_score_in_the_expected_direction(screener):
    def score(query: Query) -> float:
        rows = screener.screen([query])
        rows = rows[rows["uid"] == 1]
        return float(rows["score"].max()) if len(rows) else 0.0

    plain = score(Query("Odalys Quenbiry", PERSON))
    assert score(Query("Odalys Quenbiry", PERSON, birth_year=1962)) > plain
    assert score(Query("Odalys Quenbiry", PERSON, birth_year=1990)) < plain
    assert score(Query("Odalys Quenbiry", PERSON, country="Lemuria")) > plain
    assert score(Query("Odalys Quenbiry", ORGANIZATION)) < plain
    name_only = Screener(screener.index, screener.config.with_updates(use_attributes=False))
    rows = name_only.screen([Query("Odalys Quenbiry", ORGANIZATION, birth_year=1990)])
    assert rows[rows["uid"] == 1]["score"].max() == pytest.approx(plain)


def test_soft_agreement_weighs_rare_tokens_more():
    # A shared rare token covers more of the name than a shared common one.
    soft_rare, _ = agreement(["quenbury", "ali"], ["quenbury", "omar"], [5.0, 1.0], [5.0, 1.0])
    soft_common, _ = agreement(["quenbury", "ali"], ["zoltan", "ali"], [5.0, 1.0], [5.0, 1.0])
    assert soft_rare > soft_common


def test_joined_tokens_are_keys():
    assert "e:abdulqandil" in token_keys(["abdul", "qandil"])


def test_screening_in_worker_processes_matches_one_process(screener):
    queries = [Query(n) for n in ("Odalys Quenbry", "Fabnorth", "Sea Wandrer", "Nobody Here")] * 5
    one, _ = screener.pair_frame(queries, workers=1)
    many, _ = screener.pair_frame(queries, workers=3)
    pd.testing.assert_frame_equal(one, many)


def test_queries_from_a_frame_with_missing_values():
    frame = pd.DataFrame(
        {
            "name": ["A B", "C D"],
            "kind": [PERSON, None],
            "birth_year": pd.array([1970, None], dtype="Int64"),
        }
    )
    queries = queries_from_frame(frame)
    assert queries[0] == Query("A B", PERSON, 1970, None)
    assert queries[1] == Query("C D", None, None, None)
