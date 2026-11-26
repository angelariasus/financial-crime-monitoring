"""Name normalisation and phonetic keys, on made-up names."""

import pytest

from fincrime.names import (
    AIRCRAFT,
    ORGANIZATION,
    PERSON,
    deletion_keys,
    normalise_text,
    parse_name,
    skeleton,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Zoë  Ångström-Ñúñez", "zoe angstrom nunez"),
        ("O" + chr(0x2019) + "Brannagh d" + chr(0xB4) + "Valle", "obrannagh dvalle"),
        ("ŁUKASZ ØSTERGÅRD STRAßE", "lukasz ostergard strasse"),
        ("Иван Петрович Сидоренко", "ivan petrovich sidorenko"),
        ("Fabrikam & Sons", "fabrikam and sons"),
        ("Contoso S.A. de C.V.", "contoso sa de cv"),
        ("  ", ""),
    ],
)
def test_text_is_folded_to_lower_case_ascii_words(raw, expected):
    assert normalise_text(raw) == expected


def test_legal_forms_are_removed_from_organisations_and_kept_as_a_class():
    for raw, form in [
        ("Contoso Trading LLC", "limited_liability"),
        ("CONTOSO TRADING L.L.C.", "limited_liability"),
        ("Contoso Trading Limited Liability Company", "limited_liability"),
        ("Contoso Trading Co., Ltd.", "limited"),
        ("Contoso Trading S.A.", "joint_stock"),
        ("Public Joint Stock Company Contoso Trading", "joint_stock"),
        ('OOO "Contoso Trading"', "limited_liability"),
        ("Contoso Trading, S. de R.L. de C.V.", "limited_liability"),
    ]:
        parsed = parse_name(raw, ORGANIZATION)
        assert parsed.tokens == ("contoso", "trading"), raw
        assert parsed.legal_form == form, raw


def test_ambiguous_legal_forms_stay_in_person_names_and_unknown_kinds():
    # "As" and "Sa" are legal forms in some countries and name particles elsewhere.
    assert parse_name("Zarif As Qandil", PERSON).tokens == ("zarif", "as", "qandil")
    assert parse_name("Sa Fabrikam", None).tokens == ("sa", "fabrikam")
    assert parse_name("Sa Fabrikam", ORGANIZATION).tokens == ("fabrikam",)
    # Unambiguous forms go whatever the kind.
    assert parse_name("Fabrikam Holdings GmbH", None).tokens == ("fabrikam", "holdings")


def test_honorifics_and_connectors():
    assert parse_name("Dr. Mrs. Odalys Quenby", PERSON).tokens == ("odalys", "quenby")
    assert parse_name("Mr", PERSON).tokens == ("mr",)  # nothing else left: kept
    assert parse_name("Bank of the Northwind", ORGANIZATION).tokens == ("bank", "northwind")
    # Person names keep their particles.
    assert parse_name("Elio de la Fuente", PERSON).tokens == ("elio", "de", "la", "fuente")


def test_aircraft_registrations_are_one_token():
    assert parse_name("ZZ-QXA", AIRCRAFT).tokens == ("zzqxa",)
    assert parse_name("zz qxa", AIRCRAFT).tokens == ("zzqxa",)


def test_sorted_key_ignores_order_and_compact_ignores_spaces():
    a, b = parse_name("Quenby Odalys", PERSON), parse_name("ODALYS, Quenby", PERSON)
    assert a.sorted_key == b.sorted_key
    assert parse_name("Abdel Fabrikam", PERSON).compact == "abdelfabrikam"


@pytest.mark.parametrize(
    "variants",
    [
        ("mohammed", "muhammad", "mohamad", "mohammad"),
        ("yousef", "yusuf", "youssef", "jusuf"),
        ("ivanovek", "ivanoveck"),
        ("petrov", "petroff"),
        ("khaldorin", "haldorin"),
    ],
)
def test_skeleton_merges_romanisation_variants(variants):
    assert len({skeleton(v) for v in variants}) == 1


def test_deletion_keys_meet_for_one_edit():
    def meet(a: str, b: str) -> bool:
        return bool(({a, *deletion_keys(a)}) & ({b, *deletion_keys(b)}))

    base = "quenbury"
    assert meet(base, "quenbry")  # deletion
    assert meet(base, "quennbury")  # insertion
    assert meet(base, "quenbary")  # substitution
    assert meet(base, "qeunbury")  # transposition
    assert not meet(base, "qenbary")  # two edits
    assert deletion_keys("abc") == ()
