"""The screening bench on made-up lists and names: perturbations, determinism, no leakage
between the parts, tuning and metrics, and the gold table of screened entities."""

import json
import math
import random

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fincrime import screening_bench as sb
from fincrime.datasets import DatasetPaths
from fincrime.names import ORGANIZATION, PERSON, parse_name

GIVEN = ["Odalys", "Quillon", "Marisol", "Teodric", "Ysolde", "Bramwell", "Ilsabet", "Corwen"]
FAMILY = ["Quenbury", "Abdulqandil", "Ivanovek", "Zarifov", "Hollensby", "Marchetti"]
WORDS = [
    "Fabrikam",
    "Northwind",
    "Contoso",
    "Tailspin",
    "Wingtip",
    "Proseware",
    "Litware",
    "Adventure",
    "Woodgrove",
    "Lucerne",
    "Fourth",
    "Coffee",
    "Margie",
    "Alpine",
]
SUFFIXES = ["Trading LLC", "International Ltd", "Shipping Company", "Bank", "Group S.A."]


def made_up_inputs(seed: int = 7, people: int = 40, companies: int = 40) -> dict:
    rng = random.Random(seed)
    entries, names = [], []
    uid = 1
    for kind, count in (
        ("individual", people),
        ("entity", companies),
        ("vessel", 6),
        ("aircraft", 4),
    ):
        for _ in range(count):
            if kind == "individual":
                first, last = f"{rng.choice(GIVEN)} {rng.choice(GIVEN)}", rng.choice(FAMILY)
                last = last + rng.choice(["", "a", "o", "in"])
            elif kind == "entity":
                first, last = (
                    None,
                    f"{rng.choice(WORDS)} {rng.choice(WORDS)} {rng.choice(SUFFIXES)}",
                )
            elif kind == "vessel":
                first, last = None, f"{rng.choice(WORDS)} Star {uid}"
            else:
                first, last = None, f"ZZ-{uid:03d}"
            full = f"{first} {last}" if first else last
            entries.append(
                {
                    "list": "SDN",
                    "uid": uid,
                    "entity_type": kind,
                    "name": full,
                    "birth_years": [1950 + uid % 40] if kind == "individual" else [],
                    "countries": ["Lemuria"] if uid % 2 else ["Atlantis"],
                    "legal_entity_numbers": [f"TESTLEI{uid:013d}"] if kind == "entity" else [],
                }
            )
            names.append(
                {
                    "name_id": f"SDN:{uid}:0",
                    "list": "SDN",
                    "uid": uid,
                    "entity_type": kind,
                    "name_type": "primary",
                    "quality": "strong",
                    "first_name": first,
                    "last_name": last,
                    "name": full,
                }
            )
            if uid % 3 == 0:
                alias = (
                    f"{last} {rng.choice(WORDS)}"
                    if kind != "individual"
                    else (f"{rng.choice(GIVEN)} {last}")
                )
                names.append(
                    {
                        "name_id": f"SDN:{uid}:1",
                        "list": "SDN",
                        "uid": uid,
                        "entity_type": kind,
                        "name_type": "aka",
                        "quality": "strong",
                        "first_name": None,
                        "last_name": alias,
                        "name": alias,
                    }
                )
            uid += 1
    company_rows = [
        {
            "lei": f"GLEIF{i:015d}",
            "name": f"{rng.choice(WORDS)} {w} Holdings GmbH",
            "legal_name": None,
            "country_code": "ZZ",
            "country": "Lemuria",
            "category": "GENERAL",
        }
        for i, w in enumerate(f"Unlisted{j}" for j in range(120))
    ]
    # One GLEIF company is listed by LEI, one by name.
    company_rows[0]["lei"] = entries[people]["legal_entity_numbers"][0]
    company_rows[1]["name"] = entries[people + 1]["name"]
    person_rows = (
        [
            {"source": "wikidata", "language": lang, "part": "given", "name": g, "weight": 1.0}
            for lang in ("arabic", "spanish")
            for g in GIVEN + [f"Given{k}" for k in range(30)]
        ]
        + [
            {"source": "wikidata", "language": lang, "part": "family", "name": f, "weight": 1.0}
            for lang in ("arabic", "spanish")
            for f in FAMILY + [f"Family{k}" for k in range(30)]
        ]
        + [
            {
                "source": "census1990",
                "language": "us",
                "part": "given",
                "name": f"Usgiven{k}",
                "weight": 1.0 / (k + 1),
            }
            for k in range(40)
        ]
        + [
            {
                "source": "census1990",
                "language": "us",
                "part": "family",
                "name": f"Usfamily{k}",
                "weight": 1.0 / (k + 1),
            }
            for k in range(40)
        ]
    )
    return {
        "entries": pd.DataFrame(entries),
        "names": pd.DataFrame(names),
        "companies": pd.DataFrame(company_rows),
        "person_names": pd.DataFrame(person_rows),
    }


SMALL = sb.BenchSettings(
    seed=3,
    entries_per_type={"individual": 12, "entity": 12, "vessel": 3, "aircraft": 2},
    persons_intl=60,
    persons_us=40,
    hard_persons=20,
    hard_company_max=20,
)


@pytest.fixture(scope="module")
def bench():
    return sb.build_bench(made_up_inputs(), SMALL)


def test_perturbations_change_names_in_the_labelled_way():
    rng = random.Random(0)
    for kind in ("insert", "delete", "substitute", "transpose"):
        changed = sb.typo("Odalys Quenbury", kind, random.Random(1))
        assert changed and changed != "Odalys Quenbury"
        lengths = {"insert": 1, "delete": -1, "substitute": 0, "transpose": 0}
        assert len(changed) - len("Odalys Quenbury") == lengths[kind]
    assert sb.typo("Al Bo", "delete", rng) is None  # no token of four letters
    assert sb.reorder("Odalys Maren Quenbury", PERSON, rng) == "Quenbury Odalys Maren"
    assert sb.initials("Odalys Quenbury", PERSON, random.Random(2)) == "O. Quenbury"
    assert sb.initials("Fabrikam International Trading", ORGANIZATION, rng) in {
        "Fabrikam Intl Trading",
        "Fabrikam International Trdg",
    }
    assert sb.token_missing("Odalys Maren Quenbury", PERSON, rng) == "Odalys Quenbury"
    assert sb.token_missing("Odalys Quenbury", PERSON, rng) is None
    assert sb.legal_form("Fabrikam Trading", PERSON, rng) is None
    changed = sb.legal_form("FABRIKAM TRADING LLC", ORGANIZATION, rng)
    assert parse_name(changed, ORGANIZATION).tokens == ("fabrikam", "trading")
    assert parse_name(changed, ORGANIZATION).legal_form != "limited_liability"
    assert sb.transliterate("Mohammed Quenbury", random.Random(5)) != "Mohammed Quenbury"
    assert sb.transliterate("Bbb Ccc", rng) is None


def test_formatting_is_undone_by_normalisation():
    rng = random.Random(9)
    for _ in range(50):
        text = sb.formatting("Quenbury, Odalys-Maren", rng)
        assert parse_name(text, PERSON).sorted_key == "maren odalys quenbury"


def test_the_bench_is_deterministic_for_a_seed(bench):
    queries, _ = bench
    again, _ = sb.build_bench(made_up_inputs(), SMALL)
    pd.testing.assert_frame_equal(queries, again)
    assert sb.bench_digest(queries) == sb.bench_digest(again)
    other, _ = sb.build_bench(made_up_inputs(), sb.BenchSettings(**{**SMALL.__dict__, "seed": 4}))
    assert sb.bench_digest(other) != sb.bench_digest(queries)


def test_no_entry_and_no_negative_name_is_in_both_parts(bench):
    queries, _ = bench
    assert sb.check_parts(queries) == {
        "entries_in_both_parts": 0,
        "negative_names_in_both_parts": 0,
    }
    assert set(queries["part"]) == set(sb.PARTS)


def test_the_bench_has_every_kind_of_query(bench):
    queries, counts = bench
    positives = queries[queries["label"] == 1]
    assert set(positives["perturbation"]) >= {"exact", "typo_delete", "reorder", "legal_form"}
    assert set(positives["entity_type"]) == {"individual", "entity", "vessel", "aircraft"}
    assert {
        "company",
        "person_intl",
        "person_us",
        "hard_person_surname",
        "hard_person_swap",
    } <= set(queries["category"])
    # Listed companies (by LEI and by name) are not negatives.
    assert counts["companies_removed"]["listed_lei"] == 1
    assert counts["companies_removed"]["listed_name"] == 1
    negatives = queries[queries["label"] == 0]
    listed = {
        parse_name(n, k).sorted_key
        for n, k in zip(
            made_up_inputs()["names"]["name"], made_up_inputs()["names"]["entity_type"], strict=True
        )
    }
    assert not any(
        parse_name(n, k).sorted_key in listed
        for n, k in zip(negatives["name"], negatives["kind"], strict=True)
    )


def test_metrics_on_hand_made_scores():
    queries = pd.DataFrame(
        {
            "query_id": [0, 1, 2, 3],
            "label": [1, 1, 0, 0],
            "category": ["positive", "positive", "company", "hard_company"],
        }
    )
    qs = pd.DataFrame(
        {
            "true_score": [0.95, 0.70, 0.0, 0.0],
            "other_score": [0.2, 0.9, 0.92, 0.6],
            "max_score": [0.95, 0.9, 0.92, 0.6],
            "true_candidate": [True, True, False, False],
        },
        index=pd.Index([0, 1, 2, 3], name="query_id"),
    )
    table = sb.threshold_table(queries, qs).set_index("threshold")
    row = table.loc[0.9]
    assert (row["found"], row["missed"], row["wrong_entry_alerts"], row["false_alerts"]) == (
        1,
        1,
        1,
        1,
    )
    assert row["company_alerts_per_10k"] == 10_000 and row["hard_company_alerts_per_10k"] == 0
    assert row["recall"] == 0.5 and row["precision"] == 0.5
    assert sb.recall_threshold(np.array([0.95, 0.70]), 0.5) == 0.95
    assert sb.recall_threshold(np.array([0.95, 0.70]), 1.0) == 0.70
    assert sb.average_precision(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7])) == pytest.approx(
        (1 + 2 / 3) / 2
    )


def test_weight_grid_is_convex():
    grid = sb.weight_grid(0.25)
    assert all(abs(sum(w.values()) - 1) < 1e-9 and min(w.values()) >= 0 for w in grid)
    units, parts = 4, len(sb.FEATURES)
    assert (
        len(grid)
        == len({tuple(w.values()) for w in grid})
        == math.comb(units + parts - 1, parts - 1)
    )


def _write_inputs(tmp_path, inputs):
    from fincrime import ofac
    from fincrime.name_sources import NamePaths

    op, np_ = ofac.OfacPaths(tmp_path), NamePaths(tmp_path)
    tables = {
        op.silver("entries"): inputs["entries"],
        op.silver("names"): inputs["names"],
        np_.silver("companies"): inputs["companies"],
        np_.silver("person_names"): inputs["person_names"],
    }
    for path, frame in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)


def test_run_bench_tunes_on_one_part_and_reports_the_other(tmp_path):
    _write_inputs(tmp_path, made_up_inputs())
    document = sb.run_bench(tmp_path, SMALL)
    paths = sb.ScreeningPaths(tmp_path)
    assert paths.metrics_file.exists() and paths.config_file.exists()
    chosen = document["results"]["with_attributes"]
    held = chosen["points"]["target_recall"]["held_out"]
    assert 0 <= held["recall"] <= 1 and held["positives"] > 0
    assert set(chosen["thresholds"]) == {"target_recall", "best_f1"}
    assert abs(sum(chosen["weights"].values()) - 1) < 1e-9
    thresholds = pq.read_table(paths.eval_table("thresholds")).to_pandas()
    assert set(thresholds["part"]) == {"tuning", "held_out"}
    breakdown = pq.read_table(paths.eval_table("breakdown")).to_pandas()
    assert {"perturbation", "entity_type"} == set(breakdown["by"])
    # Only aggregates in eval/: no column holds a name.
    for table in ("thresholds", "breakdown", "false_alert_patterns", "score_histogram"):
        columns = pq.read_schema(paths.eval_table(table)).names
        assert "name" not in columns and "matched_name" not in columns
    config = sb.load_config(tmp_path)
    assert config.threshold == chosen["thresholds"]["target_recall"]
    # A second run of the same bench reuses the screened pairs.
    messages = []
    sb.run_bench(tmp_path, SMALL, progress=messages.append)
    assert any("reused" in m for m in messages)
    # And the screened entities of an AMLworld-like dataset go to a gold table.
    from fincrime.screening_gold import screen_dataset

    dataset = DatasetPaths(tmp_path, "HI-Small")
    entities = pd.DataFrame(
        {
            "entity_id": [f"E{i:03d}" for i in range(60)],
            "entity_name": [f"Corporation #{i}" for i in range(60)],
            "entity_type": ["Corporation", "Sole Proprietorship", "Partnership"] * 20,
        }
    )
    accounts = pd.DataFrame(
        {
            "bank_id": np.arange(60, dtype=np.int32) % 3,
            "account": [f"A{i:03d}" for i in range(60)],
            "entity_id": entities["entity_id"],
        }
    )
    transactions = pd.DataFrame(
        {
            "sender_bank_id": np.array([0, 1], dtype=np.int32),
            "sender_account": ["A000", "A001"],
            "receiver_bank_id": np.array([1, 2], dtype=np.int32),
            "receiver_account": ["A001", "A002"],
        }
    )
    for table, frame in (("entities", entities), ("accounts", accounts)):
        dataset.silver(table).mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False),
            dataset.silver(table) / "part-0.parquet",
        )
    day = dataset.silver("transactions") / "transaction_date=2030-01-01"
    day.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(transactions, preserve_index=False), day / "p.parquet")
    silver_before = pq.read_table(dataset.silver("entities")).to_pandas()
    summary = screen_dataset(dataset, fraction=0.5, listed_rate=0.3, hard_rate=0.2, seed=1)
    assert summary["entities_screened"] == 30 and summary["synthetic"]
    gold = pq.read_table(dataset.gold_dir / "screening" / "entities.parquet").to_pandas()
    assert set(gold["name_origin"]) <= {"listed_variant", "hard_negative", "population"}
    assert (gold["alert"] == (gold["score"] >= summary["threshold"])).all()
    accounts_gold = pq.read_table(dataset.gold_dir / "screening" / "accounts.parquet")
    assert {"bank_id", "account", "screening_score", "screening_alert"} <= set(
        accounts_gold.schema.names
    )
    pd.testing.assert_frame_equal(
        silver_before, pq.read_table(dataset.silver("entities")).to_pandas()
    )
    stored = json.loads((dataset.gold_dir / "screening" / "summary.json").read_text())
    assert stored["entities_screened"] == 30

    # The report renders from these aggregates and shows no name.
    from fincrime import ofac
    from fincrime.name_sources import NamePaths
    from fincrime.screening_report import SCREENING_FIGURES, render_screening_report

    op = ofac.OfacPaths(tmp_path)
    op.raw_dir.mkdir(parents=True, exist_ok=True)
    publication = {"publish_date": "2031-03-14", "record_count": 90}
    op.manifest.write_text(json.dumps({"publications": {"SDN": publication, "CONS": publication}}))
    reconciliation = {
        "xml_entries": 90,
        "xml_aliases_strong": 30,
        "xml_aliases_weak": 0,
        "entry_names_differing_in_quotes_only": 0,
        "alias_names_differing_in_quotes_only": 1,
        "consistent": True,
    }
    op.quality_report.write_text(
        json.dumps(
            {
                "reconciliation": {"SDN": reconciliation},
                "entries_by_type": {"SDN/individual": 40},
                "names_by_type": {"primary/strong": 90},
                "resolution": {
                    "entries_sharing_a_name": 2,
                    "keys_shared_by_several_entries": 1,
                    "consolidated_entries_sharing_a_name_with_sdn": 0,
                },
                "with_birth_year": 40,
                "with_country": 90,
                "with_legal_entity_number": 40,
            }
        )
    )
    NamePaths(tmp_path).raw_dir.mkdir(parents=True, exist_ok=True)
    NamePaths(tmp_path).manifest.write_text(
        json.dumps(
            {"gleif_golden_copy_publish_date": "2031-03-14T08:00:00Z", "files": {"wikidata": {}}}
        )
    )
    docs = tmp_path / "docs"
    written = render_screening_report(tmp_path, ["HI-Small"], docs)
    assert {p.name for p in written} == {f"{f}.png" for f in SCREENING_FIGURES} | {"screening.md"}
    text = (docs / "screening.md").read_text(encoding="utf-8")
    assert "## Limitations" in text and "HI-Small" in text
    for word in WORDS + FAMILY:
        assert word not in text
