"""The screening test bench: constructed queries with known answers, tuning and evaluation.

No real screening outcome is public, and the AMLworld entities carry placeholder names, so the
screener is evaluated on a **constructed bench with a fixed seed**:

- **Positives** are listed names (primary names and strong aliases of OFAC entries) changed in
  controlled ways, each labelled with its perturbation (``PERTURBATIONS``): formatting, token
  order, initials and abbreviations, one typo of each kind, a missing or an extra token, a
  changed legal form, transliteration variants, and a combination. A positive is found when the
  entry it came from scores at or above the threshold.
- **Negatives** are real names of parties that are not listed: companies from GLEIF, and
  made-up persons combined from real given and family names (Wikidata by language; the 1990
  US census, by frequency). A company that is listed (its LEI is in OFAC's identifiers, or its
  normalised name equals a listed name) is removed. **Hard negatives** look like listed names
  without being listed: companies sharing a token that is rare both in the list and in GLEIF,
  and persons made of a listed person's surname with another given name, or of the given names
  of one listed person and the surname of another.

The OFAC entries are split in two parts, tuning and held-out, by entity type; positives and
hard negatives built from an entry belong to its part, and every other negative is drawn into
one part only. Weights, attribute adjustments and thresholds are chosen on the tuning part
(``tune``); the held-out part is scored once with them (``evaluate``).

Outputs under ``lake/screening/``: ``bench/`` (the queries and their candidate pairs, with the
synthetic names: never committed) and ``eval/`` (aggregates only: ``metrics.json``,
``config.json`` and Parquet tables the report reads).
"""

import hashlib
import itertools
import json
import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fincrime import ofac
from fincrime.name_sources import WIKIDATA_LANGUAGES, NamePaths
from fincrime.names import ORGANIZATION, PERSON, parse_name
from fincrime.screening import (
    FEATURES,
    Query,
    Screener,
    ScreeningConfig,
    ScreeningIndex,
    name_score,
    queries_from_frame,
    score_pairs,
)

log = logging.getLogger(__name__)

PARTS = ("tuning", "held_out")
PERTURBATIONS = (
    "exact",
    "formatting",
    "reorder",
    "initials",
    "typo_insert",
    "typo_delete",
    "typo_substitute",
    "typo_transpose",
    "token_missing",
    "token_extra",
    "legal_form",
    "transliteration",
    "combined",
)
NEGATIVE_KINDS = (
    "company",
    "person_intl",
    "person_us",
    "hard_company",
    "hard_person_surname",
    "hard_person_swap",
)
POPULATION_KINDS = ("company", "person_intl", "person_us")
HARD_KINDS = ("hard_company", "hard_person_surname", "hard_person_swap")
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.50, 1.0001, 0.01))
PER = 10_000  # workloads are alerts per 10,000 screened names


@dataclass(frozen=True)
class BenchSettings:
    seed: int = 42
    entries_per_type: dict[str, int] | None = None  # per part
    alias_share: float = 0.5  # chance that a positive starts from an alias, not the primary name
    attribute_share: float = 0.5  # chance that a query carries a birth year / a country
    persons_intl: int = 12_000  # per part
    persons_us: int = 6_000
    hard_persons: int = 4_000
    hard_company_max: int = 4_000
    target_recall: float = 0.95
    workers: int = 1

    def per_type(self) -> dict[str, int]:
        return self.entries_per_type or {
            "individual": 1_200,
            "entity": 1_200,
            "vessel": 300,
            "aircraft": 100,
        }


@dataclass(frozen=True)
class ScreeningPaths:
    data_dir: Path

    @property
    def root(self) -> Path:
        return self.data_dir / "lake" / "screening"

    def bench(self, table: str) -> Path:
        return self.root / "bench" / f"{table}.parquet"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval"

    def eval_table(self, table: str) -> Path:
        return self.eval_dir / f"{table}.parquet"

    @property
    def metrics_file(self) -> Path:
        return self.eval_dir / "metrics.json"

    @property
    def config_file(self) -> Path:
        return self.eval_dir / "config.json"


class BenchError(RuntimeError):
    """The inputs of the bench are missing."""


# Perturbations ----------------------------------------------------------------------------------

KEYBOARD = {
    c: n
    for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm")
    for i, c in enumerate(row)
    for n in [row[max(0, i - 1) : i] + row[i + 1 : i + 2]]
}
ABBREVIATIONS = {
    "international": "intl",
    "company": "co",
    "corporation": "corp",
    "limited": "ltd",
    "trading": "trdg",
    "industries": "inds",
    "industrial": "indl",
    "group": "grp",
    "development": "dev",
    "engineering": "eng",
    "technology": "tech",
    "technologies": "tech",
    "management": "mgmt",
    "services": "svcs",
    "investment": "inv",
    "national": "natl",
    "general": "gen",
    "manufacturing": "mfg",
    "association": "assn",
    "brothers": "bros",
    "shipping": "shpg",
    "petroleum": "petr",
    "commercial": "coml",
    "establishment": "est",
    "organization": "org",
    "university": "univ",
    "institute": "inst",
}
LEGAL_FORM_TEXT = (
    "LLC",
    "Ltd",
    "Limited",
    "S.A.",
    "GmbH",
    "JSC",
    "Inc.",
    "Co., Ltd.",
    "OOO",
    "PJSC",
    "FZE",
    "S.A. de C.V.",
    "Corp.",
)
EXTRA_COMPANY_WORDS = ("Group", "Holding", "International", "Trading", "Global", "Company")
# Romanisation variants, applied in both directions where it makes sense.
TRANSLITERATIONS = (
    ("mohammed", "muhammad"),
    ("mohammad", "mohamed"),
    ("muhammad", "mohamad"),
    ("abdul", "abdel"),
    ("abd al", "abdul"),
    ("hussein", "husayn"),
    ("hossein", "hussein"),
    ("yousef", "yusuf"),
    ("youssef", "yusuf"),
    ("aleksandr", "alexander"),
    ("aleksey", "alexei"),
    ("yevgeny", "evgeni"),
    ("sergey", "sergei"),
    ("dmitry", "dmitri"),
    ("ou", "u"),
    ("kh", "h"),
    ("iy", "y"),
    ("ya", "ia"),
    ("yu", "iu"),
    ("ee", "i"),
    ("q", "k"),
    ("ph", "f"),
    ("w", "v"),
    ("sch", "sh"),
    ("tch", "ch"),
    ("dzh", "j"),
    ("zh", "j"),
    ("ks", "x"),
    ("ov", "off"),
    ("ev", "eff"),
    ("ei", "ey"),
    ("j", "dj"),
)


def _word_tokens(name: str) -> list[str]:
    return name.split()


def _edit_position(rng: random.Random, tokens: list[str]) -> tuple[int, int] | None:
    eligible = [i for i, t in enumerate(tokens) if sum(c.isalpha() for c in t) >= 4]
    if not eligible:
        return None
    i = rng.choice(eligible)
    letters = [j for j, c in enumerate(tokens[i]) if c.isalpha()]
    return i, rng.choice(letters[1:]) if len(letters) > 1 else letters[0]


def _same_case(c: str, like: str) -> str:
    return c.upper() if like.isupper() else c


def typo(name: str, kind: str, rng: random.Random) -> str | None:
    """One edit of the given ``kind`` (insert, delete, substitute, transpose) in one token of
    four or more letters, away from its first letter."""
    tokens = _word_tokens(name)
    position = _edit_position(rng, tokens)
    if position is None:
        return None
    i, j = position
    t = tokens[i]
    lower = t[j].lower()
    if kind == "insert":
        new = _same_case(rng.choice(KEYBOARD.get(lower) or "aeiou"), t[j])
        t = t[:j] + new + t[j:]
    elif kind == "delete":
        t = t[:j] + t[j + 1 :]
    elif kind == "substitute":
        options = [c for c in (KEYBOARD.get(lower) or "aeiou") if c != lower]
        t = t[:j] + _same_case(rng.choice(options), t[j]) + t[j + 1 :]
    elif kind == "transpose":
        k = j - 1 if j == len(t) - 1 else j
        if t[k].lower() == t[k + 1].lower():
            return None
        t = t[:k] + t[k + 1] + t[k] + t[k + 2 :]
    tokens[i] = t
    return " ".join(tokens)


def formatting(name: str, rng: random.Random) -> str:
    """Case, punctuation and diacritics only: normalisation must undo every change."""
    text = rng.choice((str.lower, str.title, str.upper))(name)
    choice = rng.randrange(3)
    if choice == 0:
        text = text.replace("-", " ").replace(",", "").replace(".", "")
    elif choice == 1:
        text = text.replace(" ", "-", 1) if " " in text else text + "."
    else:
        accents = {"a": "á", "e": "é", "i": "í", "o": "ö", "u": "ü", "n": "ñ", "c": "ç"}
        positions = [i for i, c in enumerate(text) if c.lower() in accents]
        if positions:
            i = rng.choice(positions)
            accent = accents[text[i].lower()]
            text = text[:i] + (accent.upper() if text[i].isupper() else accent) + text[i + 1 :]
    return text


def reorder(name: str, kind: str, rng: random.Random) -> str | None:
    tokens = _word_tokens(name)
    if len(tokens) < 2:
        return None
    if kind == PERSON:
        return " ".join([tokens[-1], *tokens[:-1]])
    for _ in range(10):
        shuffled = tokens[:]
        rng.shuffle(shuffled)
        if shuffled != tokens:
            return " ".join(shuffled)
    return None


def initials(name: str, kind: str, rng: random.Random) -> str | None:
    tokens = _word_tokens(name)
    if kind == PERSON:
        if len(tokens) < 2:
            return None
        given = list(range(len(tokens) - 1))
        chosen = given if rng.random() < 0.5 else [rng.choice(given)]
        return " ".join(
            (t[0] + ".") if i in chosen and t[0].isalpha() else t for i, t in enumerate(tokens)
        )
    options = [i for i, t in enumerate(tokens) if t.lower().strip(",.") in ABBREVIATIONS]
    if not options:
        return None
    i = rng.choice(options)
    short = ABBREVIATIONS[tokens[i].lower().strip(",.")]
    tokens[i] = short.upper() if tokens[i].isupper() else short.title()
    return " ".join(tokens)


def token_missing(name: str, kind: str, rng: random.Random) -> str | None:
    tokens = _word_tokens(name)
    if len(tokens) < 3:
        return None
    # A person keeps the first given name and the surname; an organisation its first word.
    drop = rng.randrange(1, len(tokens) - 1) if kind == PERSON else rng.randrange(1, len(tokens))
    return " ".join(tokens[:drop] + tokens[drop + 1 :])


def token_extra(name: str, kind: str, rng: random.Random, given_names: Sequence[str]) -> str | None:
    tokens = _word_tokens(name)
    if kind == PERSON and len(tokens) >= 2 and given_names:
        extra = rng.choice(given_names)
        extra = extra.upper() if tokens[0].isupper() else extra
        return " ".join([*tokens[:-1], extra, tokens[-1]])
    if kind == ORGANIZATION:
        extra = rng.choice(EXTRA_COMPANY_WORDS)
        return " ".join([*tokens, extra.upper() if name.isupper() else extra])
    return None


def legal_form(name: str, kind: str, rng: random.Random) -> str | None:
    if kind != ORGANIZATION:
        return None
    parsed = parse_name(name, ORGANIZATION)
    base = " ".join(t.upper() if name.isupper() else t.title() for t in parsed.tokens)
    forms = [
        f
        for f in LEGAL_FORM_TEXT
        if parse_name("x " + f, ORGANIZATION).legal_form != parsed.legal_form
    ] or list(LEGAL_FORM_TEXT)
    if not base:
        return None
    return f"{base} {rng.choice(forms)}"


def transliterate(name: str, rng: random.Random) -> str | None:
    """Apply one or two romanisation variants (``TRANSLITERATIONS``, either direction)."""
    lower = name.lower()
    options = []
    for a, b in TRANSLITERATIONS:
        for old, new in ((a, b), (b, a)):
            if old in lower:
                options.append((old, new))
    if not options:
        return None
    text = name
    for old, new in rng.sample(options, min(len(options), rng.choice((1, 2)))):
        start = text.lower().find(old)
        if start < 0:
            continue
        piece = text[start : start + len(old)]
        replacement = new.upper() if piece.isupper() else new
        text = text[:start] + replacement + text[start + len(old) :]
    return None if text == name else text


def perturb(
    name: str, kind: str, perturbation: str, rng: random.Random, given_names: Sequence[str]
) -> str | None:
    """The name changed by ``perturbation``, or None when it does not apply to this name."""
    if perturbation == "exact":
        return name
    if perturbation == "formatting":
        return formatting(name, rng)
    if perturbation == "reorder":
        return reorder(name, kind, rng)
    if perturbation == "initials":
        return initials(name, kind, rng)
    if perturbation.startswith("typo_"):
        return typo(name, perturbation.removeprefix("typo_"), rng)
    if perturbation == "token_missing":
        return token_missing(name, kind, rng)
    if perturbation == "token_extra":
        return token_extra(name, kind, rng, given_names)
    if perturbation == "legal_form":
        return legal_form(name, kind, rng)
    if perturbation == "transliteration":
        return transliterate(name, rng)
    if perturbation == "combined":
        first = transliterate(name, rng) or reorder(name, kind, rng)
        return (
            typo(first, rng.choice(("insert", "delete", "substitute", "transpose")), rng)
            if (first)
            else None
        )
    raise ValueError(f"unknown perturbation {perturbation!r}")


# Bench construction -----------------------------------------------------------------------------


def assign_parts(entries: pd.DataFrame, seed: int) -> dict[tuple[str, int], str]:
    """Half of the entries of each type to tuning and half to held-out, by a seeded shuffle."""
    rng = random.Random(seed)
    parts: dict[tuple[str, int], str] = {}
    ordered = entries.sort_values(["entity_type", "list", "uid"])
    for _, group in ordered.groupby("entity_type", sort=True):
        keys = [(lst, int(uid)) for lst, uid in zip(group["list"], group["uid"], strict=True)]
        rng.shuffle(keys)
        half = len(keys) // 2
        for i, key in enumerate(keys):
            parts[key] = PARTS[0] if i < half else PARTS[1]
    return parts


def _pick_attributes(
    rng: random.Random, share: float, years: Sequence[int], countries: Sequence[str]
) -> tuple[int | None, str | None]:
    year = rng.choice(list(years)) if len(years) and rng.random() < share else None
    country = rng.choice(list(countries)) if len(countries) and rng.random() < share else None
    return year, country


def build_positives(
    entries: pd.DataFrame,
    names: pd.DataFrame,
    parts: dict[tuple[str, int], str],
    settings: BenchSettings,
    given_names: Sequence[str],
) -> pd.DataFrame:
    rng = random.Random(settings.seed + 1)
    strong = names[names["quality"] == "strong"].sort_values("name_id")
    by_entry = {key: group for key, group in strong.groupby(["list", "uid"], sort=True)}
    rows = []
    for part in PARTS:
        for kind, quota in sorted(settings.per_type().items()):
            pool = entries[(entries["entity_type"] == kind)].sort_values(["list", "uid"])
            keys = [
                (lst, int(uid))
                for lst, uid in zip(pool["list"], pool["uid"], strict=True)
                if parts[(lst, int(uid))] == part
            ]
            chosen = rng.sample(keys, min(quota, len(keys)))
            for key in sorted(chosen):
                entry = pool[(pool["list"] == key[0]) & (pool["uid"] == key[1])].iloc[0]
                own = by_entry.get(key)
                if own is None or own.empty:
                    continue
                aliases = own[own["name_type"] != "primary"]
                source = (
                    aliases
                    if len(aliases) and rng.random() < settings.alias_share
                    else own[own["name_type"] == "primary"]
                )
                if source.empty:
                    source = own
                row = source.iloc[rng.randrange(len(source))]
                for perturbation in PERTURBATIONS:
                    text = perturb(row["name"], kind, perturbation, rng, given_names)
                    if text is None or not parse_name(text, kind).tokens:
                        continue
                    year, country = _pick_attributes(
                        rng, settings.attribute_share, entry["birth_years"], entry["countries"]
                    )
                    rows.append(
                        {
                            "part": part,
                            "label": 1,
                            "category": "positive",
                            "perturbation": perturbation,
                            "entity_type": kind,
                            "name": text,
                            "kind": kind,
                            "birth_year": year,
                            "country": country,
                            "source_list": key[0],
                            "source_uid": key[1],
                            "source_name_type": row["name_type"],
                        }
                    )
    return pd.DataFrame(rows)


def _listed_keys(index_all: ScreeningIndex) -> set[str]:
    return set(index_all.sorted_keys)


def build_negatives(
    entries: pd.DataFrame,
    names: pd.DataFrame,
    parts: dict[tuple[str, int], str],
    companies: pd.DataFrame,
    person_names: pd.DataFrame,
    listed_index: ScreeningIndex,
    settings: BenchSettings,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Population and hard negatives of both parts, and the counts of removed companies."""
    rng = random.Random(settings.seed + 2)
    listed = _listed_keys(listed_index)
    leis = {lei for values in entries["legal_entity_numbers"] for lei in values}
    removed = {"listed_lei": 0, "listed_name": 0, "non_latin": 0, "empty": 0, "duplicate_name": 0}
    seen: set[str] = set()
    clean = []
    for row in companies.sort_values("lei").itertuples(index=False):
        key = parse_name(row.name, ORGANIZATION).sorted_key
        if row.lei in leis:
            removed["listed_lei"] += 1
        elif not all(ord(c) < 0x250 for c in row.name):
            # A legal name in another script with no Latin alternative in GLEIF: a bank would
            # hold a Latin name, which the sample does not give.
            removed["non_latin"] += 1
        elif not key:
            removed["empty"] += 1
        elif key in listed:
            removed["listed_name"] += 1
        elif key in seen:
            removed["duplicate_name"] += 1
        else:
            seen.add(key)
            clean.append(row)
    # Hard companies share a token that is rare in the list and in the GLEIF sample.
    gleif_df: dict[str, int] = {}
    parsed = [parse_name(r.name, ORGANIZATION) for r in clean]
    for p in parsed:
        for t in set(p.tokens):
            gleif_df[t] = gleif_df.get(t, 0) + 1
    gleif_cap = max(2, int(0.001 * len(parsed)))
    token_entries: dict[str, list[tuple[int, tuple[str, int]]]] = {}
    entity_names = listed_index.names
    for i, p in enumerate(listed_index.parsed):
        if entity_names["entity_type"].iat[i] != ORGANIZATION:
            continue
        key = (entity_names["list"].iat[i], int(entity_names["uid"].iat[i]))
        for t in set(p.tokens):
            token_entries.setdefault(t, []).append((i, key))
    rows = []
    hard_rows = []
    for row, p in zip(clean, parsed, strict=True):
        shared = [
            t
            for t in p.tokens
            if len(t) >= 4
            and t in token_entries
            and len(token_entries[t]) <= 50
            and gleif_df.get(t, 0) <= gleif_cap
        ]
        base = {
            "label": 0,
            "perturbation": None,
            "entity_type": ORGANIZATION,
            "name": row.name,
            "kind": ORGANIZATION,
            "birth_year": None,
            "country": row.country if rng.random() < settings.attribute_share else None,
            "source_list": None,
            "source_uid": None,
            "source_name_type": None,
        }
        if shared:
            rarest = min(shared, key=lambda t: (len(token_entries[t]), t))
            key = min(k for _, k in token_entries[rarest])
            hard_rows.append(
                {
                    **base,
                    "part": parts[key],
                    "category": "hard_company",
                    "source_list": key[0],
                    "source_uid": key[1],
                }
            )
        else:
            rows.append({**base, "part": rng.choice(PARTS), "category": "company"})
    if len(hard_rows) > settings.hard_company_max:
        hard_rows = rng.sample(hard_rows, settings.hard_company_max)
    rows += hard_rows

    # Persons from name parts.
    intl = person_names[person_names["source"] == "wikidata"].sort_values(
        ["language", "part", "name"]
    )
    pools = {
        language: (
            group[group["part"] == "given"]["name"].tolist(),
            group[group["part"] == "family"]["name"].tolist(),
        )
        for language, group in intl.groupby("language", sort=True)
    }
    pools = {k: v for k, v in pools.items() if v[0] and v[1]}
    census = person_names[person_names["source"] == "census1990"].sort_values(["part", "name"])
    us_given = census[census["part"] == "given"]
    us_family = census[census["part"] == "family"]
    all_given = sorted({n for g, _ in pools.values() for n in g} | set(us_given["name"]))

    def person_row(part: str, category: str, name: str, country: str | None, source=None):
        year = rng.randint(1940, 2005) if rng.random() < settings.attribute_share else None
        return {
            "part": part,
            "label": 0,
            "category": category,
            "perturbation": None,
            "entity_type": PERSON,
            "name": name,
            "kind": PERSON,
            "birth_year": year,
            "country": country if rng.random() < settings.attribute_share else None,
            "source_list": source[0] if source else None,
            "source_uid": source[1] if source else None,
            "source_name_type": None,
        }

    # A made-up person's name may repeat within a part (common names do), never across parts.
    used: dict[str, str] = {}

    def available(name: str, part: str) -> bool:
        key = parse_name(name, PERSON).sorted_key
        return key not in listed and used.setdefault(key, part) == part

    # A made-up name belongs to the part its key hashes to: both parts draw from the same
    # distribution, common names repeat within a part but never across parts.
    def name_part(name: str) -> str:
        key = parse_name(name, PERSON).sorted_key
        digest = hashlib.sha256(f"{settings.seed}:{key}".encode()).digest()
        return PARTS[digest[0] % 2]

    def population(category: str, quota: int, draw) -> None:
        made = dict.fromkeys(PARTS, 0)
        for _ in range(quota * 20):
            if min(made.values()) >= quota:
                return
            name, country = draw()
            part = name_part(name)
            if made[part] < quota and available(name, part):
                rows.append(person_row(part, category, name, country))
                made[part] += 1

    languages = sorted(pools)

    def draw_intl() -> tuple[str, str]:
        language = rng.choice(languages)
        given, family = pools[language]
        name = f"{rng.choice(given)} {rng.choice(family)}"
        return name, rng.choice(WIKIDATA_LANGUAGES[language][1])

    us_names = (
        us_given["name"].tolist(),
        list(itertools.accumulate(us_given["weight"])),
        us_family["name"].tolist(),
        list(itertools.accumulate(us_family["weight"])),
    )

    def draw_us() -> tuple[str, str]:
        given = rng.choices(us_names[0], cum_weights=us_names[1])[0]
        family = rng.choices(us_names[2], cum_weights=us_names[3])[0]
        return f"{given} {family}", "United States"

    if languages:
        population("person_intl", settings.persons_intl, draw_intl)
    if len(us_given) and len(us_family):
        population("person_us", settings.persons_us, draw_us)

    # Hard persons from listed individuals of the same part.
    primary = names[(names["name_type"] == "primary") & (names["entity_type"] == PERSON)]
    primary = primary[primary["first_name"].notna() & primary["last_name"].notna()]
    primary = primary.sort_values("name_id")
    countries = {
        (lst, int(uid)): list(c)
        for lst, uid, c in zip(entries["list"], entries["uid"], entries["countries"], strict=True)
    }
    for part in PARTS:
        people = [
            ((lst, int(uid)), first, last)
            for lst, uid, first, last in zip(
                primary["list"],
                primary["uid"],
                primary["first_name"],
                primary["last_name"],
                strict=True,
            )
            if parts[(lst, int(uid))] == part
        ]
        if len(people) < 2 or not all_given:
            continue
        for category in ("hard_person_surname", "hard_person_swap"):
            made, tries = 0, 0
            while made < settings.hard_persons // 2 and tries < settings.hard_persons * 20:
                tries += 1
                key, first, last = rng.choice(people)
                if category == "hard_person_surname":
                    name = f"{rng.choice(all_given)} {last}"
                else:
                    _, other_first, _ = rng.choice(people)
                    if other_first == first:
                        continue
                    name = f"{other_first} {last}"
                if available(name, part):
                    own = countries.get(key) or [None]
                    rows.append(person_row(part, category, name, rng.choice(own), key))
                    made += 1
    return pd.DataFrame(rows), removed


QUERY_COLUMNS = (
    "query_id",
    "part",
    "label",
    "category",
    "perturbation",
    "entity_type",
    "name",
    "kind",
    "birth_year",
    "country",
    "source_list",
    "source_uid",
    "source_name_type",
)


def load_inputs(data_dir: Path) -> dict[str, pd.DataFrame]:
    op, np_ = ofac.OfacPaths(data_dir), NamePaths(data_dir)
    needed = {
        op.silver("entries"): "fincrime ofac-download && fincrime ofac-ingest",
        op.silver("names"): "fincrime ofac-download && fincrime ofac-ingest",
        np_.silver("companies"): "fincrime names-download",
        np_.silver("person_names"): "fincrime names-download",
    }
    for path, command in needed.items():
        if not path.exists():
            raise BenchError(f"{path} not found; run: {command}")
    return {
        "entries": ofac.load_entries(op),
        "names": ofac.load_names(op),
        "companies": pq.read_table(np_.silver("companies")).to_pandas(),
        "person_names": pq.read_table(np_.silver("person_names")).to_pandas(),
    }


def build_bench(
    inputs: dict[str, pd.DataFrame], settings: BenchSettings
) -> tuple[pd.DataFrame, dict]:
    """Every query of both parts (``QUERY_COLUMNS``) and the construction counts."""
    entries, names = inputs["entries"], inputs["names"]
    parts = assign_parts(entries, settings.seed)
    all_names = ScreeningIndex(names, entries, include_weak_aliases=True)
    given = sorted(
        inputs["person_names"][inputs["person_names"]["part"] == "given"]["name"].unique()
    )
    positives = build_positives(entries, names, parts, settings, given)
    negatives, removed = build_negatives(
        entries, names, parts, inputs["companies"], inputs["person_names"], all_names, settings
    )
    queries = pd.concat([positives, negatives], ignore_index=True)
    queries = queries.astype({"birth_year": "Int64", "source_uid": "Int64"})
    queries.insert(0, "query_id", np.arange(len(queries), dtype=np.int64))
    counts = {
        "entries_by_part": {p: int(sum(1 for v in parts.values() if v == p)) for p in PARTS},
        "companies_removed": removed,
        "companies_kept": int((negatives["entity_type"] == ORGANIZATION).sum())
        if len(negatives)
        else 0,
    }
    return queries[list(QUERY_COLUMNS)], counts


def bench_digest(queries: pd.DataFrame) -> str:
    """SHA-256 of the bench's content: the same inputs and seed give the same digest."""
    text = queries[list(QUERY_COLUMNS)].to_csv(index=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Scoring and metrics ----------------------------------------------------------------------------


class PairScores:
    """Per-query maxima of pair scores, for many configurations of the same pairs.

    ``true_score`` is the best score of the entry a positive came from (0 if it was not a
    candidate), ``other_score`` the best score of any other entry, ``max_score`` the larger.
    """

    def __init__(self, queries: pd.DataFrame, pairs: pd.DataFrame, entries: pd.DataFrame) -> None:
        keys = (entries["list"].astype(str) + ":" + entries["uid"].astype(str)).to_numpy()
        q = queries.set_index("query_id")
        expected = (q["source_list"].astype(str) + ":" + q["source_uid"].astype(str)).where(
            q["label"] == 1
        )
        self.index = q.index
        self.order = np.argsort(pairs["query"].to_numpy(), kind="stable")
        sorted_queries = pairs["query"].to_numpy()[self.order]
        self.groups, self.starts = np.unique(sorted_queries, return_index=True)
        pair_keys = keys[pairs["entry_index"].to_numpy()][self.order]
        wanted = expected.reindex(sorted_queries).to_numpy()
        self.is_true = pair_keys == wanted
        self.position = self.index.get_indexer(self.groups)

    def _max(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.index))
        if len(values):
            out[self.position] = np.maximum(np.maximum.reduceat(values, self.starts), 0.0)
        return out

    def frame(self, scores: np.ndarray) -> pd.DataFrame:
        ordered = scores[self.order]
        true = self._max(np.where(self.is_true, ordered, -1.0))
        other = self._max(np.where(self.is_true, -1.0, ordered))
        candidate = np.zeros(len(self.index), dtype=bool)
        if len(ordered):
            candidate[self.position] = (
                np.maximum.reduceat(self.is_true.astype(np.int8), self.starts) > 0
            )
        return pd.DataFrame(
            {
                "true_score": true,
                "other_score": other,
                "max_score": np.maximum(true, other),
                "true_candidate": candidate,
            },
            index=self.index,
        )


def query_scores(
    queries: pd.DataFrame, pairs: pd.DataFrame, scores: np.ndarray, entries: pd.DataFrame
) -> pd.DataFrame:
    """Per query: ``true_score``, ``other_score``, ``max_score`` and ``true_candidate`` (see
    ``PairScores``)."""
    return PairScores(queries, pairs, entries).frame(scores)


def ranking_score(queries: pd.DataFrame, qs: pd.DataFrame) -> np.ndarray:
    """The score that decides a query: a positive's true-entry score, a negative's best."""
    label = queries.set_index("query_id")["label"].reindex(qs.index).to_numpy()
    return np.where(label == 1, qs["true_score"].to_numpy(), qs["max_score"].to_numpy())


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    y = labels[order]
    if y.sum() == 0:
        return float("nan")
    hits = np.cumsum(y)
    precision = hits / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def recall_threshold(positive_scores: np.ndarray, target: float) -> float:
    """The highest threshold (on the ``THRESHOLDS`` grid) with recall at least ``target``."""
    for t in sorted(THRESHOLDS, reverse=True):
        if (positive_scores >= t).mean() >= target:
            return t
    return THRESHOLDS[0]


def threshold_table(queries: pd.DataFrame, qs: pd.DataFrame) -> pd.DataFrame:
    """Recall, workloads and bench precision/F1 at every threshold of ``THRESHOLDS``."""
    q = queries.set_index("query_id").loc[qs.index]
    positive = (q["label"] == 1).to_numpy()
    true = qs["true_score"].to_numpy()
    other = qs["other_score"].to_numpy()
    best = qs["max_score"].to_numpy()
    category = q["category"].to_numpy()
    rows = []
    for t in THRESHOLDS:
        found = positive & (true >= t)
        wrong = positive & (true < t) & (other >= t)
        fp = ~positive & (best >= t)
        tp, fn = int(found.sum()), int((positive & ~found).sum())
        fp_n = int(fp.sum())
        precision = tp / (tp + fp_n) if tp + fp_n else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        row = {
            "threshold": t,
            "positives": int(positive.sum()),
            "found": tp,
            "missed": fn,
            "wrong_entry_alerts": int(wrong.sum()),
            "false_alerts": fp_n,
            "recall": recall,
            "precision": precision,
            "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        }
        population = np.isin(category, POPULATION_KINDS)
        row["population_alerts_per_10k"] = (
            PER * float(fp[population].mean()) if population.any() else float("nan")
        )
        for kind in NEGATIVE_KINDS:
            mask = category == kind
            row[f"{kind}_alerts_per_10k"] = (
                PER * float(fp[mask].mean()) if mask.any() else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def best_f1_threshold(table: pd.DataFrame) -> float:
    return float(
        table.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]["threshold"]
    )


WEIGHT_STEP = 0.1


def weight_grid(step: float = WEIGHT_STEP) -> list[dict[str, float]]:
    """Every convex combination of ``FEATURES`` on a grid of ``step``."""
    units = round(1 / step)
    grid = []
    for combo in itertools.product(range(units + 1), repeat=len(FEATURES) - 1):
        rest = units - sum(combo)
        if rest < 0:
            continue
        grid.append({f: round(u * step, 4) for f, u in zip(FEATURES, (*combo, rest), strict=True)})
    return grid


ATTRIBUTE_GRID = {
    "type_penalty": (0.0, 0.1, 0.2, 0.3, 0.5),
    "year_bonus": (0.0, 0.03, 0.05, 0.1),
    "year_penalty": (0.0, 0.05, 0.1, 0.2),
    "country_bonus": (0.0, 0.02, 0.05),
}


def tune(
    queries: pd.DataFrame,
    pairs: pd.DataFrame,
    entries: pd.DataFrame,
    base: ScreeningConfig,
    target_recall: float,
) -> dict[str, Any]:
    """Choose the weights (name only), then the attribute adjustments, by average precision on
    the tuning part, and the thresholds: the highest reaching ``target_recall`` and the best F1.
    Returns both configurations, name only and with attributes."""
    labels = queries.set_index("query_id")["label"]
    ranker = PairScores(queries, pairs, entries)
    label_array = labels.reindex(ranker.index).to_numpy()
    tried = []

    def ap_of(config: ScreeningConfig) -> float:
        qs = ranker.frame(score_pairs(pairs, config))
        ranking = np.where(label_array == 1, qs["true_score"], qs["max_score"])
        return average_precision(label_array, ranking)

    name_only = base.with_updates(use_attributes=False)
    best_weights, best_ap = None, -1.0
    for weights in weight_grid():
        if weights["exact"] > 0.5:
            continue
        ap = ap_of(name_only.with_updates(weights=weights))
        tried.append({"weights": weights, "average_precision": ap})
        if ap > best_ap + 1e-12:
            best_weights, best_ap = weights, ap
    name_only = name_only.with_updates(weights=best_weights)
    best_attr, best_attr_ap = {}, -1.0
    for values in itertools.product(*ATTRIBUTE_GRID.values()):
        changes = dict(zip(ATTRIBUTE_GRID, values, strict=True))
        ap = ap_of(name_only.with_updates(use_attributes=True, **changes))
        if ap > best_attr_ap + 1e-12:
            best_attr, best_attr_ap = changes, ap
    with_attributes = name_only.with_updates(use_attributes=True, **best_attr)
    result: dict[str, Any] = {
        "weight_trials": len(tried),
        "attribute_trials": math.prod(len(v) for v in ATTRIBUTE_GRID.values()),
    }
    for label, config, ap in (
        ("name_only", name_only, best_ap),
        ("with_attributes", with_attributes, best_attr_ap),
    ):
        qs = ranker.frame(score_pairs(pairs, config))
        positives = qs["true_score"][labels.reindex(qs.index) == 1].to_numpy()
        table = threshold_table(queries, qs)
        result[label] = {
            "config": config.with_updates(threshold=recall_threshold(positives, target_recall)),
            "average_precision": ap,
            "thresholds": {
                "target_recall": recall_threshold(positives, target_recall),
                "best_f1": best_f1_threshold(table),
            },
            "table": table,
            "scores": qs,
        }
    return result


def breakdown(queries: pd.DataFrame, qs: pd.DataFrame, threshold: float, by: str) -> pd.DataFrame:
    """Recall of positives at ``threshold`` and the share whose entry was a candidate at all,
    grouped by ``by`` (``perturbation`` or ``entity_type``)."""
    q = queries.set_index("query_id").loc[qs.index]
    positive = q["label"] == 1
    frame = pd.DataFrame(
        {
            by: q.loc[positive, by],
            "found": (qs.loc[positive, "true_score"] >= threshold).to_numpy(),
            "candidate": qs.loc[positive, "true_candidate"].to_numpy(),
        }
    )
    out = frame.groupby(by).agg(
        positives=("found", "size"), recall=("found", "mean"), blocking_recall=("candidate", "mean")
    )
    return out.reset_index()


def false_alert_patterns(
    queries: pd.DataFrame, pairs: pd.DataFrame, scores: np.ndarray, threshold: float
) -> pd.DataFrame:
    """What the best-scoring pair of each false alert looks like, counted by negative source:
    ``identical`` (same tokens after normalisation), ``contained`` (one name's tokens inside the
    other's), ``variant`` (every token close in spelling or sound) or ``partial`` (some tokens
    shared)."""
    q = queries.set_index("query_id")
    frame = pairs.assign(score=scores)
    frame = frame[frame["score"] >= threshold]
    frame = frame[q["label"].reindex(frame["query"]).to_numpy() == 0]
    if frame.empty:
        return pd.DataFrame(columns=["category", "pattern", "false_alerts"])
    top = frame.sort_values("score", ascending=False).drop_duplicates("query")
    pattern = np.select(
        [top["exact"] >= 1, top["token_set"] >= 0.999, top["soft_tokens"] >= 0.9],
        ["identical", "contained", "variant"],
        default="partial",
    )
    out = pd.DataFrame(
        {"category": q["category"].reindex(top["query"]).to_numpy(), "pattern": pattern}
    )
    return out.value_counts().rename("false_alerts").reset_index()


# The command ------------------------------------------------------------------------------------


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)


def run_bench(
    data_dir: Path,
    settings: BenchSettings | None = None,
    *,
    reuse_pairs: bool = True,
    progress: Callable[[str], None] = log.info,
) -> dict[str, Any]:
    """Build the bench, screen it, tune on the tuning part, score the held-out part once."""
    settings = settings or BenchSettings()
    paths = ScreeningPaths(data_dir)
    started = time.perf_counter()
    timings: dict[str, float] = {}
    inputs = load_inputs(data_dir)
    queries, counts = build_bench(inputs, settings)
    digest = bench_digest(queries)
    timings["build_bench"] = time.perf_counter() - started
    progress(f"bench: {len(queries):,} queries (digest {digest[:12]})")

    base = ScreeningConfig()
    t = time.perf_counter()
    index = ScreeningIndex(
        inputs["names"],
        inputs["entries"],
        include_weak_aliases=base.include_weak_aliases,
        max_key_postings=base.max_key_postings,
    )
    timings["build_index"] = time.perf_counter() - t
    screener = Screener(index, base)

    run_file = paths.root / "bench" / "run.json"
    previous = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {}
    if reuse_pairs and previous.get("digest") == digest and paths.bench("pairs").exists():
        pairs = pq.read_table(paths.bench("pairs")).to_pandas()
        screen_seconds = previous["screen_seconds"]
        progress("pairs reused from an earlier run of the same bench")
    else:
        pairs, screen_seconds = screener.pair_frame(queries_from_frame(queries), settings.workers)
        _write(queries, paths.bench("queries"))
        _write(pairs, paths.bench("pairs"))
        run_file.write_text(
            json.dumps(
                {"digest": digest, "screen_seconds": screen_seconds, "workers": settings.workers}
            )
            + "\n",
            encoding="utf-8",
        )
    timings["screen"] = screen_seconds
    progress(f"screened in {screen_seconds:.1f} s; {len(pairs):,} candidate pairs")

    by_part = {}
    query_part = queries.set_index("query_id")["part"]
    for part in PARTS:
        by_part[part] = (
            queries[queries["part"] == part],
            pairs[query_part.reindex(pairs["query"]).to_numpy() == part].reset_index(drop=True),
        )
    t = time.perf_counter()
    tuned = tune(*by_part["tuning"], index.entries, base, settings.target_recall)
    timings["tune"] = time.perf_counter() - t

    # The held-out part, scored once with what tuning chose.
    held_queries, held_pairs = by_part["held_out"]
    results: dict[str, Any] = {}
    tables = []
    breakdowns = []
    patterns = []
    for variant in ("name_only", "with_attributes"):
        config = tuned[variant]["config"]
        scores = score_pairs(held_pairs, config)
        qs = query_scores(held_queries, held_pairs, scores, index.entries)
        labels = held_queries.set_index("query_id")["label"].reindex(qs.index).to_numpy()
        table = threshold_table(held_queries, qs)
        thresholds = tuned[variant]["thresholds"]
        results[variant] = {
            "weights": config.weights,
            "adjustments": {k: getattr(config, k) for k in ATTRIBUTE_GRID}
            if config.use_attributes
            else None,
            "tuning_average_precision": tuned[variant]["average_precision"],
            "held_out_average_precision": average_precision(
                labels, ranking_score(held_queries, qs)
            ),
            "thresholds": thresholds,
            "points": {},
        }
        for point, value in thresholds.items():
            for part, frame in (("tuning", tuned[variant]["table"]), ("held_out", table)):
                row = frame[np.isclose(frame["threshold"], value)].iloc[0].to_dict()
                results[variant]["points"].setdefault(point, {})[part] = row
            for by in ("perturbation", "entity_type"):
                b = breakdown(held_queries, qs, value, by)
                breakdowns.append(
                    b.assign(variant=variant, point=point, by=by).rename(columns={by: "group"})
                )
            patterns.append(
                false_alert_patterns(held_queries, held_pairs, scores, value).assign(
                    variant=variant, point=point
                )
            )
        tables.append(table.assign(variant=variant, part="held_out"))
        tables.append(tuned[variant]["table"].assign(variant=variant, part="tuning"))

    # Which attribute does the work: the chosen configuration without one kind of adjustment,
    # at the same threshold, on the held-out part.
    chosen_config = tuned["with_attributes"]["config"]
    ablations = {}
    for label, changes in (
        ("kind_only", {"year_bonus": 0.0, "year_penalty": 0.0, "country_bonus": 0.0}),
        ("without_kind", {"type_penalty": 0.0}),
    ):
        config = chosen_config.with_updates(**changes)
        qs = query_scores(held_queries, held_pairs, score_pairs(held_pairs, config), index.entries)
        table = threshold_table(held_queries, qs)
        row = table[np.isclose(table["threshold"], chosen_config.threshold)].iloc[0].to_dict()
        ablations[label] = {"changes": changes, "held_out": row}
    results["with_attributes"]["ablations"] = ablations

    sizes = queries.groupby(["part", "category"]).size().rename("queries").reset_index()
    perturbation_sizes = (
        queries[queries["label"] == 1]
        .groupby(["part", "perturbation"])
        .size()
        .rename("queries")
        .reset_index()
    )
    candidates_per_query = pairs.groupby("query").size()
    chosen = tuned["with_attributes"]["config"]
    timings["total"] = time.perf_counter() - started
    document = {
        "digest": digest,
        "settings": {k: v for k, v in settings.__dict__.items() if k != "workers"},
        "entries_per_type_used": settings.per_type(),
        "workers": settings.workers,
        "index": {
            "names": index.size,
            "entries": len(index.entries),
            "keys": len(index.postings),
            "weak_aliases_indexed": base.include_weak_aliases,
            "max_key_postings": base.max_key_postings,
            "max_candidates": base.max_candidates,
            "keep_names": base.keep_names,
        },
        "construction": counts,
        "leakage": check_parts(queries),
        "sizes": sizes.to_dict(orient="records"),
        "perturbation_sizes": perturbation_sizes.to_dict(orient="records"),
        "throughput": {
            "queries": len(queries),
            "seconds": screen_seconds,
            "queries_per_second": len(queries) / screen_seconds if screen_seconds else None,
            "workers": settings.workers
            if previous.get("digest") != digest
            else previous.get("workers", settings.workers),
            "mean_pairs_per_query": float(candidates_per_query.mean()),
            "queries_without_candidates": int(len(queries) - candidates_per_query.size),
        },
        "tuning": {
            "weight_trials": tuned["weight_trials"],
            "attribute_trials": tuned["attribute_trials"],
            "target_recall": settings.target_recall,
            "objective": "average precision of the tuning part (positives: score of their own"
            " entry; negatives: best score)",
        },
        "results": results,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
    }
    paths.eval_dir.mkdir(parents=True, exist_ok=True)
    _write(pd.concat(tables, ignore_index=True), paths.eval_table("thresholds"))
    _write(pd.concat(breakdowns, ignore_index=True), paths.eval_table("breakdown"))
    _write(pd.concat(patterns, ignore_index=True), paths.eval_table("false_alert_patterns"))
    score_rows = []
    for variant in ("name_only", "with_attributes"):
        config = tuned[variant]["config"]
        qs = query_scores(held_queries, held_pairs, score_pairs(held_pairs, config), index.entries)
        q = held_queries.set_index("query_id").loc[qs.index]
        score_rows.append(
            pd.DataFrame(
                {
                    "variant": variant,
                    "category": q["category"].to_numpy(),
                    "score": ranking_score(held_queries, qs),
                }
            )
        )
    # Score distributions as histograms (aggregates), not per-query scores.
    hist = []
    edges = np.linspace(0, 1, 51)
    for (variant, category), group in pd.concat(score_rows).groupby(["variant", "category"]):
        counts_, _ = np.histogram(group["score"], bins=edges)
        hist += [
            {
                "variant": variant,
                "category": category,
                "bin_low": edges[i],
                "bin_high": edges[i + 1],
                "queries": int(c),
            }
            for i, c in enumerate(counts_)
        ]
    _write(pd.DataFrame(hist), paths.eval_table("score_histogram"))
    paths.config_file.write_text(json.dumps(chosen.to_dict(), indent=2) + "\n", encoding="utf-8")
    paths.metrics_file.write_text(
        json.dumps(document, indent=2, default=_json) + "\n", encoding="utf-8"
    )
    return document


def _json(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value))


def load_config(data_dir: Path) -> ScreeningConfig:
    path = ScreeningPaths(data_dir).config_file
    if not path.exists():
        raise BenchError(f"{path} not found; run: fincrime screening-bench")
    return ScreeningConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def check_parts(queries: pd.DataFrame) -> dict[str, int]:
    """Leakage counts between the parts (all must be zero): entries behind queries of both
    parts, and negative names in both parts."""
    sourced = queries.dropna(subset=["source_uid"])
    entry_parts = sourced.groupby(["source_list", "source_uid"])["part"].nunique()
    negatives = queries[queries["label"] == 0]
    keys = negatives.assign(
        key=[
            parse_name(n, k).sorted_key
            for n, k in zip(negatives["name"], negatives["kind"], strict=True)
        ]
    )
    name_parts = keys.groupby("key")["part"].nunique()
    return {
        "entries_in_both_parts": int((entry_parts > 1).sum()),
        "negative_names_in_both_parts": int((name_parts > 1).sum()),
    }


__all__ = [
    "PERTURBATIONS",
    "BenchSettings",
    "Query",
    "ScreeningPaths",
    "build_bench",
    "check_parts",
    "load_config",
    "name_score",
    "run_bench",
]
