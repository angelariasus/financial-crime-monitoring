"""Name screening against the sanctions lists: blocking, similarity features, one score.

The index holds every name of the silver ``names`` table (primary names and aliases; weak
aliases only when asked, since OFAC does not expect them to be screened), normalised by
``fincrime.names``. A query is screened in three steps:

1. **Blocking.** Every token of the query yields keys: the token and the strings one deletion
   away from it (so one insertion, deletion, substitution or transposition still meets the
   listed token), its Double Metaphone codes and its transliteration skeleton; adjacent tokens
   are also joined (``abdul rahman`` meets ``abdulrahman``). Listed names sharing a key are
   candidates, ranked by the summed rarity (``log(N / postings)``) of the keys they share;
   keys held by more than ``max_key_postings`` names are skipped unless nothing else matches.
2. **Pre-ranking.** The ``max_candidates`` best-ranked candidates are compared with the query
   by rapidfuzz's token-set ratio (in C++, the whole batch at once) and the best
   ``keep_names`` go on.
3. **Scoring.** Each remaining pair gets six similarities in [0, 1] (``FEATURES``): token-set
   ratio (1 when one name's tokens are all in the other), token-sort ratio (penalises tokens
   only one name has), Jaro-Winkler of the joined tokens, a rarity-weighted soft token
   agreement (equal, one edit away, same initial, or same phonetic key), a rarity-weighted
   phonetic agreement and an exact-match flag. The name score is their weighted mean
   (``ScreeningConfig.weights``, tuned on the bench's tuning part); an entry's score is the
   best of its names. When the query carries them, secondary attributes adjust it: a type
   that cannot match (a person against a company), a birth year within a year of a listed
   one or not, a listed country.

Entity resolution of the list is OFAC's own: every alias belongs to the entry (``uid``) it is
published under, so a hit names the entry, not the alias.
"""

import math
import multiprocessing
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

from fincrime.names import (
    AIRCRAFT,
    ORGANIZATION,
    PERSON,
    VESSEL,
    ParsedName,
    deletion_keys,
    parse_name,
    phonetic_codes,
    skeleton,
)

FEATURES = ("token_set", "token_sort", "jaro_winkler", "soft_tokens", "phonetic", "exact")
ATTRIBUTE_FLAGS = ("type_mismatch", "year_match", "year_mismatch", "country_match")
# Kinds a query and a listed entry can have and still be the same party.
COMPATIBLE = {
    PERSON: {PERSON},
    ORGANIZATION: {ORGANIZATION},
    VESSEL: {VESSEL},
    AIRCRAFT: {AIRCRAFT},
}


@dataclass(frozen=True)
class ScreeningConfig:
    """How names are matched and scored. The defaults of ``weights``, the adjustments and the
    threshold are placeholders until ``fincrime screening-bench`` tunes them."""

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "token_set": 0.2,
            "token_sort": 0.1,
            "jaro_winkler": 0.2,
            "soft_tokens": 0.3,
            "phonetic": 0.1,
            "exact": 0.1,
        }
    )
    threshold: float = 0.85
    type_penalty: float = 0.3
    year_bonus: float = 0.05
    year_penalty: float = 0.1
    country_bonus: float = 0.03
    use_attributes: bool = True
    include_weak_aliases: bool = False
    max_key_postings: int = 2_000
    max_candidates: int = 250
    keep_names: int = 25
    top_entities: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ScreeningConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in values.items() if k in known})

    def with_updates(self, **changes: Any) -> "ScreeningConfig":
        return replace(self, **changes)


@dataclass(frozen=True)
class Query:
    """A name to screen, with what the bank knows about the party (any of it may be None)."""

    name: str
    kind: str | None = None
    birth_year: int | None = None
    country: str | None = None


def token_keys(tokens: Sequence[str]) -> set[str]:
    """Blocking keys of a token sequence (see the module docstring)."""
    keys: set[str] = set()
    joined = ["".join(tokens[i : i + 2]) for i in range(len(tokens) - 1)]
    for token in (*tokens, *joined):
        if len(token) < 2:
            continue
        keys.add("e:" + token)
        keys.update("e:" + d for d in deletion_keys(token))
        if token.isalpha():
            keys.update("p:" + c for c in phonetic_codes(token))
            if len(token) >= 3:
                keys.add("s:" + skeleton(token))
    return keys


@lru_cache(maxsize=1_000_000)
def token_match(a: str, b: str) -> tuple[float, float]:
    """How well two tokens agree: (soft, phonetic).

    Soft agreement is 1 for equal tokens, 0.7 for an initial and a token it starts, at least
    0.9 for tokens with a common phonetic key or skeleton, else their Jaro-Winkler similarity
    if it is at least 0.85, else 0. Phonetic agreement is 1 for equal tokens or a common
    phonetic key or skeleton, else 0.
    """
    if a == b:
        return 1.0, 1.0
    if len(a) == 1 or len(b) == 1:
        return (0.7 if a[0] == b[0] else 0.0), 0.0
    phonetic = bool(set(phonetic_codes(a)) & set(phonetic_codes(b))) or skeleton(a) == skeleton(b)
    soft = JaroWinkler.normalized_similarity(a, b)
    if phonetic:
        soft = max(soft, 0.9)
    return (soft if soft >= 0.85 else 0.0), float(phonetic)


def _f_measure(grid: list[list[float]], qw: Sequence[float], cw: Sequence[float]) -> float:
    cover_q = sum(w * max(row) for w, row in zip(qw, grid, strict=True)) / sum(qw)
    cover_c = sum(w * max(col) for w, col in zip(cw, zip(*grid, strict=True), strict=True)) / sum(
        cw
    )
    total = cover_q + cover_c
    return 0.0 if total == 0 else 2 * cover_q * cover_c / total


def agreement(
    q: Sequence[str], c: Sequence[str], qw: Sequence[float], cw: Sequence[float]
) -> tuple[float, float]:
    """Soft and phonetic agreement of two token sequences: the F-measure of two
    rarity-weighted coverages, of the query's tokens by the candidate's and the other way."""
    if not q or not c:
        return 0.0, 0.0
    pairs = [[token_match(a, b) for b in c] for a in q]
    soft = [[m[0] for m in row] for row in pairs]
    phonetic = [[m[1] for m in row] for row in pairs]
    return _f_measure(soft, qw, cw), _f_measure(phonetic, qw, cw)


class ScreeningIndex:
    """The listed names, normalised, with their blocking keys and token rarities."""

    def __init__(
        self,
        names: pd.DataFrame,
        entries: pd.DataFrame,
        *,
        include_weak_aliases: bool = False,
        max_key_postings: int = 2_000,
    ) -> None:
        if not include_weak_aliases:
            names = names[names["quality"] != "weak"]
        self.entries = entries.reset_index(drop=True)
        self.entry_index = {
            (lst, int(uid)): i
            for i, (lst, uid) in enumerate(
                zip(self.entries["list"], self.entries["uid"], strict=True)
            )
        }
        parsed: list[ParsedName] = []
        rows: list[int] = []
        for i, (name, kind) in enumerate(zip(names["name"], names["entity_type"], strict=True)):
            p = parse_name(name, kind)
            if p.tokens:
                parsed.append(p)
                rows.append(i)
        kept = names.iloc[rows].reset_index(drop=True)
        self.names = kept
        self.parsed = parsed
        keys = zip(kept["list"], kept["uid"], strict=True)
        self.name_entry = np.array(
            [self.entry_index[(lst, int(uid))] for lst, uid in keys], dtype=np.int64
        )
        self.sorted_keys = [p.sorted_key for p in parsed]
        self.compacts = [p.compact for p in parsed]
        document_frequency: dict[str, int] = {}
        postings: dict[str, list[int]] = {}
        for i, p in enumerate(parsed):
            for token in set(p.tokens):
                document_frequency[token] = document_frequency.get(token, 0) + 1
            for key in token_keys(p.tokens):
                postings.setdefault(key, []).append(i)
        self.size = len(parsed)
        self.idf = {t: math.log(self.size / df) for t, df in document_frequency.items()}
        self.max_idf = math.log(self.size)
        self.postings = {k: np.asarray(v, dtype=np.int64) for k, v in postings.items()}
        self.max_key_postings = max_key_postings
        self.entry_kinds = self.entries["entity_type"].tolist()
        self.entry_years = [set(map(int, y)) for y in self.entries["birth_years"]]
        self.entry_countries = [
            {c.casefold() for c in countries} for countries in self.entries["countries"]
        ]

    def weight(self, token: str) -> float:
        return self.idf.get(token, self.max_idf) or 1e-3

    def candidates(self, tokens: Sequence[str], limit: int) -> np.ndarray:
        """Indices of the ``limit`` names sharing the rarest keys with ``tokens``."""
        lists, weights = [], []
        skipped = []
        for key in token_keys(tokens):
            posting = self.postings.get(key)
            if posting is None:
                continue
            if len(posting) > self.max_key_postings:
                skipped.append(posting)
                continue
            lists.append(posting)
            weights.append(math.log(self.size / len(posting)))
        if not lists:
            # Only frequent keys: use the least frequent of them.
            if not skipped:
                return np.empty(0, dtype=np.int64)
            lists = [min(skipped, key=len)]
            weights = [math.log(self.size / len(lists[0]))]
        ids = np.concatenate(lists)
        scores = np.repeat(np.asarray(weights), [len(p) for p in lists])
        unique, inverse = np.unique(ids, return_inverse=True)
        totals = np.bincount(inverse, weights=scores)
        if len(unique) <= limit:
            return unique
        best = np.argpartition(-totals, limit - 1)[:limit]
        return unique[best]


class Screener:
    """Screens queries against a ``ScreeningIndex`` with a ``ScreeningConfig``."""

    def __init__(self, index: ScreeningIndex, config: ScreeningConfig | None = None) -> None:
        self.index = index
        self.config = config or ScreeningConfig()

    # Pairs and their features -------------------------------------------------------------------

    def pairs(self, query: Query) -> list[dict[str, Any]]:
        """The kept candidate names of one query with their features and attribute flags."""
        cfg, idx = self.config, self.index
        q = parse_name(query.name, query.kind)
        if not q.tokens:
            return []
        candidates = idx.candidates(q.tokens, cfg.max_candidates)
        if len(candidates) == 0:
            return []
        choices = [idx.sorted_keys[i] for i in candidates]
        first = process.cdist([q.sorted_key], choices, scorer=fuzz.token_set_ratio)[0]
        order = np.argsort(-first, kind="stable")[: cfg.keep_names]
        qw = [idx.weight(t) for t in q.tokens]
        country = query.country.casefold() if query.country else None
        out = []
        for position in order:
            n = int(candidates[position])
            c = idx.parsed[n]
            cw = [idx.weight(t) for t in c.tokens]
            entry = int(idx.name_entry[n])
            kind = idx.entry_kinds[entry]
            years = idx.entry_years[entry]
            soft, phonetic = agreement(q.tokens, c.tokens, qw, cw)
            out.append(
                {
                    "name_index": n,
                    "entry_index": entry,
                    "token_set": float(first[position]) / 100,
                    "token_sort": fuzz.ratio(q.sorted_key, c.sorted_key) / 100,
                    "jaro_winkler": JaroWinkler.normalized_similarity(q.compact, c.compact),
                    "soft_tokens": soft,
                    "phonetic": phonetic,
                    "exact": float(q.sorted_key == c.sorted_key),
                    "type_mismatch": float(
                        query.kind is not None and kind not in COMPATIBLE.get(query.kind, {kind})
                    ),
                    "year_match": float(
                        query.birth_year is not None
                        and any(abs(query.birth_year - y) <= 1 for y in years)
                    ),
                    "year_mismatch": float(
                        query.birth_year is not None
                        and bool(years)
                        and all(abs(query.birth_year - y) > 1 for y in years)
                    ),
                    "country_match": float(
                        country is not None and country in idx.entry_countries[entry]
                    ),
                }
            )
        return out

    def pair_frame(self, queries: Sequence[Query], workers: int = 1) -> tuple[pd.DataFrame, float]:
        """Features of every kept pair of every query (``query`` is the position in
        ``queries``), and the seconds the screening took."""
        started = time.perf_counter()
        if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
            chunks = _chunks(len(queries), workers * 8)
            global _WORKER
            _WORKER = (self, queries)
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                parts = pool.map(_screen_chunk, chunks)
            _WORKER = None
            rows = [row for part in parts for row in part]
        else:
            rows = _screen_range(self, queries, 0, len(queries))
        seconds = time.perf_counter() - started
        columns = ["query", "name_index", "entry_index", *FEATURES, *ATTRIBUTE_FLAGS]
        frame = pd.DataFrame(rows, columns=columns)
        return frame.astype(
            {"query": np.int64, "name_index": np.int64, "entry_index": np.int64}
        ), seconds

    # Scores ------------------------------------------------------------------------------------

    def screen(self, queries: Sequence[Query], workers: int = 1) -> pd.DataFrame:
        """The ``top_entities`` best entries of every query with their scores and whether they
        reach the threshold. Queries without any candidate get no row."""
        pairs, _ = self.pair_frame(queries, workers)
        return self.results(pairs)

    def results(self, pairs: pd.DataFrame) -> pd.DataFrame:
        scored = pairs.assign(score=score_pairs(pairs, self.config))
        best = (
            scored.sort_values(["query", "score"], ascending=[True, False], kind="stable")
            .drop_duplicates(["query", "entry_index"])
            .groupby("query", sort=True)
            .head(self.config.top_entities)
        )
        entries = self.index.entries
        names = self.index.names
        best = best.assign(
            rank=best.groupby("query").cumcount() + 1,
            list=entries["list"].to_numpy()[best["entry_index"]],
            uid=entries["uid"].to_numpy()[best["entry_index"]],
            entity_type=entries["entity_type"].to_numpy()[best["entry_index"]],
            matched_name=names["name"].to_numpy()[best["name_index"]],
            matched_name_type=names["name_type"].to_numpy()[best["name_index"]],
            alert=best["score"] >= self.config.threshold,
        )
        return best.reset_index(drop=True)


def name_score(pairs: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    matrix = pairs[list(FEATURES)].to_numpy(dtype=float)
    vector = np.array([weights.get(f, 0.0) for f in FEATURES]) / total
    return matrix @ vector


def score_pairs(pairs: pd.DataFrame, config: ScreeningConfig) -> np.ndarray:
    """The final score of each pair: the weighted name score, adjusted by the attributes."""
    score = name_score(pairs, config.weights)
    if config.use_attributes:
        score = (
            score
            - config.type_penalty * pairs["type_mismatch"].to_numpy()
            + config.year_bonus * pairs["year_match"].to_numpy()
            - config.year_penalty * pairs["year_mismatch"].to_numpy()
            + config.country_bonus * pairs["country_match"].to_numpy()
        )
    return np.clip(score, 0.0, 1.0)


_WORKER: tuple[Screener, Sequence[Query]] | None = None


def _chunks(n: int, parts: int) -> list[tuple[int, int]]:
    size = max(1, math.ceil(n / max(parts, 1)))
    return [(start, min(n, start + size)) for start in range(0, n, size)]


def _screen_range(screener: Screener, queries: Sequence[Query], start: int, stop: int) -> list:
    rows = []
    for i in range(start, stop):
        for pair in screener.pairs(queries[i]):
            rows.append({"query": i, **pair})
    return rows


def _screen_chunk(bounds: tuple[int, int]) -> list:
    assert _WORKER is not None
    screener, queries = _WORKER
    return _screen_range(screener, queries, *bounds)


def queries_from_frame(frame: pd.DataFrame) -> list[Query]:
    """Queries from a frame with a ``name`` column and optional ``kind``, ``birth_year`` and
    ``country`` columns (missing values are None)."""

    def column(name: str) -> Iterable:
        if name not in frame:
            return [None] * len(frame)
        return [None if pd.isna(v) else v for v in frame[name]]

    return [
        Query(str(name), kind, None if year is None else int(year), country)
        for name, kind, year, country in zip(
            frame["name"], column("kind"), column("birth_year"), column("country"), strict=True
        )
    ]
