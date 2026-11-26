"""Open sources of real names that are not on a sanctions list: the screening bench's negatives.

- **Companies: GLEIF.** The Global Legal Entity Identifier Foundation's LEI records (legal name,
  legal-address country), under CC0 1.0 (GLEIF's terms of use of LEI data). The API caps a query
  at 10,000 records (``page[number] * page[size]``), so the sample is stratified: for each
  country of ``GLEIF_COUNTRIES``, a few pages of active entities drawn with a fixed seed among
  those reachable. Only a small sample is fetched, never the multi-gigabyte golden copy.
- **Person names: Wikidata.** Family-name and given-name items (``Q101352``, ``Q12308941``,
  ``Q11879590``) by language of the name (``P407``), with their English label; Wikidata's
  structured data are under CC0 1.0. The items are names, not people: the bench combines them
  into made-up persons.
- **Person names: US Census Bureau, 1990.** The surname and first-name frequency files of the
  1990 census, works of the US government and in the public domain. Frequency-weighted, they
  model a US retail customer base.

Layout: ``raw/names/{gleif,wikidata,census1990}/`` and ``raw/names/manifest.json`` (every
request with its parameters, size and SHA-256, and GLEIF's golden-copy publication date), then
``lake/names/silver/{companies,person_names}.parquet``. The raw names are never committed; only
aggregates reach the documentation.
"""

import csv
import gzip
import hashlib
import io
import json
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

USER_AGENT = "fincrime-screening/0.1 (python-httpx)"
GLEIF_API = "https://api.gleif.org/api/v1/lei-records"
GLEIF_PAGE_SIZE = 200
GLEIF_MAX_RESULTS = 10_000  # the API's limit on page[number] * page[size]
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
CENSUS_1990 = "https://www2.census.gov/topics/genealogy/1990surnames/{name}"
CENSUS_FILES = {"dist.all.last": "family", "dist.male.first": "given", "dist.female.first": "given"}

LICENCES = {
    "gleif": "CC0 1.0 (https://www.gleif.org/en/meta/lei-data-terms-of-use)",
    "wikidata": "CC0 1.0 (https://www.wikidata.org/wiki/Wikidata:Licensing)",
    "census1990": "US government work, public domain (17 U.S.C. 105)",
}

# Legal-address countries sampled from GLEIF, with the name OFAC's lists use for each.
GLEIF_COUNTRIES = {
    "US": "United States",
    "GB": "United Kingdom",
    "DE": "Germany",
    "FR": "France",
    "IT": "Italy",
    "ES": "Spain",
    "NL": "Netherlands",
    "BE": "Belgium",
    "CH": "Switzerland",
    "LU": "Luxembourg",
    "IE": "Ireland",
    "AT": "Austria",
    "SE": "Sweden",
    "PL": "Poland",
    "GR": "Greece",
    "PT": "Portugal",
    "CY": "Cyprus",
    "TR": "Turkey",
    "RU": "Russia",
    "UA": "Ukraine",
    "AE": "United Arab Emirates",
    "SA": "Saudi Arabia",
    "IL": "Israel",
    "EG": "Egypt",
    "IN": "India",
    "PK": "Pakistan",
    "CN": "China",
    "HK": "Hong Kong",
    "SG": "Singapore",
    "JP": "Japan",
    "KR": "Korea, South",
    "MY": "Malaysia",
    "TH": "Thailand",
    "AU": "Australia",
    "CA": "Canada",
    "MX": "Mexico",
    "BR": "Brazil",
    "CO": "Colombia",
    "ZA": "South Africa",
    "NG": "Nigeria",
}

# Wikidata languages of names, with the countries (OFAC spelling) their bearers are given.
WIKIDATA_LANGUAGES = {
    "arabic": (
        "Q13955",
        (
            "Egypt",
            "Saudi Arabia",
            "Iraq",
            "Syria",
            "Lebanon",
            "Jordan",
            "United Arab Emirates",
            "Yemen",
            "Morocco",
        ),
    ),
    "persian": ("Q9168", ("Iran", "Afghanistan")),
    "urdu": ("Q1617", ("Pakistan",)),
    "russian": ("Q7737", ("Russia", "Belarus", "Kazakhstan")),
    "ukrainian": ("Q8798", ("Ukraine",)),
    "turkish": ("Q256", ("Turkey",)),
    "chinese": ("Q7850", ("China", "Hong Kong", "Taiwan", "Singapore")),
    "korean": ("Q9176", ("Korea, South",)),
    "japanese": ("Q5287", ("Japan",)),
    "vietnamese": ("Q9199", ("Vietnam",)),
    "hindi": ("Q1568", ("India",)),
    "spanish": ("Q1321", ("Mexico", "Spain", "Colombia", "Venezuela", "Argentina")),
    "portuguese": ("Q5146", ("Brazil", "Portugal")),
    "french": ("Q150", ("France", "Belgium")),
    "german": ("Q188", ("Germany", "Austria", "Switzerland")),
    "italian": ("Q652", ("Italy",)),
    "polish": ("Q809", ("Poland",)),
    "english": ("Q1860", ("United States", "United Kingdom", "Canada", "Australia")),
}
WIKIDATA_CLASSES = {"family": "Q101352", "given_male": "Q12308941", "given_female": "Q11879590"}
WIKIDATA_QUERY = (
    "SELECT ?item ?label WHERE {{ ?item wdt:P31 wd:{cls}; wdt:P407 wd:{lang}; rdfs:label ?label."
    ' FILTER(LANG(?label) = "en") }} LIMIT 50000'
)


class NameSourceError(RuntimeError):
    """A name source could not be fetched or parsed."""


@dataclass(frozen=True)
class NamePaths:
    data_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / "names"

    @property
    def manifest(self) -> Path:
        return self.raw_dir / "manifest.json"

    def silver(self, table: str) -> Path:
        return self.data_dir / "lake" / "names" / "silver" / f"{table}.parquet"


def default_client(timeout: float = 120.0) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=30.0),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


def _get(
    client: httpx.Client,
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    attempts: int = 5,
    backoff_seconds: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url, params=params, headers=headers)
            if response.status_code in {429, 500, 502, 503, 504}:
                raise httpx.RemoteProtocolError(f"HTTP {response.status_code}")
            response.raise_for_status()
            return response
        except httpx.TransportError as error:
            if attempt == attempts:
                raise NameSourceError(
                    f"{url}: gave up after {attempt} attempts ({error})"
                ) from error
            wait = backoff_seconds * 2 ** (attempt - 1)
            log.warning("%s: attempt %d failed (%s), retrying in %.0f s", url, attempt, error, wait)
            sleep(wait)
    raise AssertionError("unreachable")


def _record(path: Path, url: str, params: dict | None = None) -> dict:
    data = path.read_bytes()
    return {
        "file": path.name,
        "url": url,
        "params": params or {},
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _gleif_params(country: str, page: int, size: int) -> dict[str, str | int]:
    return {
        "filter[entity.legalAddress.country]": country,
        "filter[entity.status]": "ACTIVE",
        "fields[lei-records]": "lei,entity",
        "page[size]": size,
        "page[number]": page,
    }


def download_gleif(
    paths: NamePaths,
    client: httpx.Client,
    *,
    pages_per_country: int = 3,
    seed: int = 42,
    pause_seconds: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    known: dict[str, dict] | None = None,
) -> tuple[dict[str, dict], str | None]:
    """Fetch ``pages_per_country`` pages of active entities per country (pages drawn with
    ``seed`` among the reachable ones). Pages already on disk are kept; returns the file records
    and GLEIF's golden-copy publication date."""
    out = paths.raw_dir / "gleif"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records: dict[str, dict] = {}
    known = known or {}
    published = None
    for country in GLEIF_COUNTRIES:
        probe = _get(client, GLEIF_API, params=_gleif_params(country, 1, 1), sleep=sleep).json()
        published = published or probe["meta"].get("goldenCopy", {}).get("publishDate")
        total = int(probe["meta"]["pagination"]["total"])
        reachable = max(1, min(total, GLEIF_MAX_RESULTS) // GLEIF_PAGE_SIZE)
        pages = sorted(rng.sample(range(1, reachable + 1), min(pages_per_country, reachable)))
        for page in pages:
            name = f"{country}_{page:03d}.json.gz"
            target = out / name
            params = _gleif_params(country, page, GLEIF_PAGE_SIZE)
            if target.exists() and name in known:
                records[name] = known[name]
                continue
            sleep(pause_seconds)  # the API allows 60 requests per minute
            body = _get(client, GLEIF_API, params=params, sleep=sleep).content
            target.write_bytes(gzip.compress(body, mtime=0))
            records[name] = {**_record(target, GLEIF_API, params), "country_total": total}
        log.info("GLEIF %s: %d active entities, pages %s", country, total, pages)
    return records, published


def complete_csv(content: bytes) -> tuple[bytes, bool]:
    """A SPARQL CSV answer cut to its complete rows, and whether it was cut.

    When the query service times out mid-answer, it ends the stream with the Java exception's
    name, possibly in the middle of a row; what came before is valid.
    """
    cut = content
    marker = cut.find(b"java.util.concurrent.TimeoutException")
    if marker >= 0:
        cut = cut[:marker]
    if not cut.endswith(b"\n"):
        cut = cut[: cut.rfind(b"\n") + 1]
    return cut, cut != content


def download_wikidata(
    paths: NamePaths,
    client: httpx.Client,
    *,
    pause_seconds: float = 2.0,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    known: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """One CSV per language and name class. An answer cut by a time-out is asked again up to
    ``attempts`` times; if it stays cut, its longest version is kept, trimmed to complete rows,
    and recorded as ``truncated``."""
    out = paths.raw_dir / "wikidata"
    out.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    known = known or {}
    for language, (qid, _) in WIKIDATA_LANGUAGES.items():
        for part, cls in WIKIDATA_CLASSES.items():
            name = f"{language}_{part}.csv"
            target = out / name
            query = WIKIDATA_QUERY.format(cls=cls, lang=qid)
            if target.exists() and name in known and not complete_csv(target.read_bytes())[1]:
                records[name] = known[name]
                continue
            best, truncated = b"", True
            for _ in range(attempts):
                sleep(pause_seconds)
                response = _get(
                    client,
                    WIKIDATA_SPARQL,
                    params={"query": query},
                    headers={"Accept": "text/csv"},
                    sleep=sleep,
                )
                content, cut = complete_csv(response.content)
                if len(content) > len(best) or not cut:
                    best, truncated = content, cut
                if not cut:
                    break
            target.write_bytes(best)
            records[name] = {
                **_record(target, WIKIDATA_SPARQL, {"query": query}),
                "truncated": truncated,
            }
            log.info(
                "Wikidata %s %s: %d bytes%s",
                language,
                part,
                len(best),
                " (cut by a time-out)" if truncated else "",
            )
    return records


def download_census(
    paths: NamePaths, client: httpx.Client, *, sleep: Callable[[float], None] = time.sleep
) -> dict[str, dict]:
    out = paths.raw_dir / "census1990"
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in CENSUS_FILES:
        url = CENSUS_1990.format(name=name)
        response = _get(client, url, sleep=sleep)
        if response.content.lstrip().startswith(b"<"):
            raise NameSourceError(f"{url} answered with a web page, not the name file")
        (out / name).write_bytes(response.content)
        records[name] = _record(out / name, url)
    return records


def download_names(
    paths: NamePaths,
    *,
    client: httpx.Client | None = None,
    gleif_pages_per_country: int = 3,
    seed: int = 42,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Fetch the three sources; GLEIF pages and Wikidata answers already on disk are reused."""
    own_client = client is None
    client = client or default_client()
    previous = (
        json.loads(paths.manifest.read_text(encoding="utf-8")) if paths.manifest.exists() else {}
    )
    known = previous.get("files", {})
    try:
        gleif, published = download_gleif(
            paths,
            client,
            pages_per_country=gleif_pages_per_country,
            seed=seed,
            sleep=sleep,
            known=known.get("gleif"),
        )
        wikidata = download_wikidata(paths, client, sleep=sleep, known=known.get("wikidata"))
        census = download_census(paths, client, sleep=sleep)
    finally:
        if own_client:
            client.close()
    manifest = {
        "licences": LICENCES,
        "gleif_golden_copy_publish_date": published
        or previous.get("gleif_golden_copy_publish_date"),
        "seed": seed,
        "gleif_pages_per_country": gleif_pages_per_country,
        "files": {"gleif": gleif, "wikidata": wikidata, "census1990": census},
    }
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# Parsing ---------------------------------------------------------------------------------------


def _latin_name(entity: dict) -> str:
    """The name a bank would hold: the legal name if it is in Latin script, else an English or
    transliterated alternative name if GLEIF has one, else the legal name (the screener
    transliterates it)."""
    legal = (entity.get("legalName") or {}).get("name") or ""
    if all(ord(c) < 0x250 for c in legal):  # Latin script, accents included
        return legal
    for other in entity.get("transliteratedOtherNames") or []:
        if other.get("name"):
            return other["name"]
    for other in entity.get("otherNames") or []:
        if (other.get("language") or "").startswith("en") and other.get("name"):
            return other["name"]
    return legal


def parse_gleif_page(data: bytes) -> list[dict]:
    body = json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    rows = []
    for record in body.get("data", []):
        entity = record["attributes"]["entity"]
        country = (entity.get("legalAddress") or {}).get("country")
        rows.append(
            {
                "lei": record["attributes"].get("lei") or record.get("id"),
                "name": _latin_name(entity),
                "legal_name": (entity.get("legalName") or {}).get("name"),
                "country_code": country,
                "country": GLEIF_COUNTRIES.get(country or ""),
                "category": entity.get("category"),
            }
        )
    return rows


def parse_wikidata_csv(data: bytes) -> list[str]:
    reader = csv.DictReader(io.StringIO(complete_csv(data)[0].decode("utf-8")))
    labels = ((row.get("label") or "").strip() for row in reader)
    return sorted({label for label in labels if label})


def parse_census(data: bytes) -> list[tuple[str, float]]:
    """``NAME  FREQ  CUMFREQ  RANK`` lines -> (name, frequency in percent)."""
    rows = []
    for line in data.decode("ascii").splitlines():
        fields = line.split()
        if len(fields) == 4:
            rows.append((fields[0], float(fields[1])))
    return rows


COMPANIES_SCHEMA = pa.schema(
    [
        ("lei", pa.string()),
        ("name", pa.string()),
        ("legal_name", pa.string()),
        ("country_code", pa.string()),
        ("country", pa.string()),
        ("category", pa.string()),
    ]
)
PERSON_NAMES_SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("language", pa.string()),
        ("part", pa.string()),
        ("name", pa.string()),
        ("weight", pa.float64()),
    ]
)


def build_name_tables(paths: NamePaths) -> dict[str, int]:
    """Silver tables of the raw sources: ``companies`` (one row per LEI) and ``person_names``
    (one row per source, language, part and name)."""
    companies: dict[str, dict] = {}
    for path in sorted((paths.raw_dir / "gleif").glob("*.json.gz")):
        for row in parse_gleif_page(path.read_bytes()):
            if row["name"]:
                companies[row["lei"]] = row
    people: list[dict] = []
    for path in sorted((paths.raw_dir / "wikidata").glob("*.csv")):
        language, part = path.stem.split("_", 1)
        for name in parse_wikidata_csv(path.read_bytes()):
            # Labels of family-name items sometimes carry a qualifier: "Kim (surname)".
            if "(" not in name and any(c.isalpha() for c in name):
                people.append(
                    {
                        "source": "wikidata",
                        "language": language,
                        "part": "family" if part == "family" else "given",
                        "name": name,
                        "weight": 1.0,
                    }
                )
    # Male and female first-name frequencies are shares of each sex: halved, they are shares of
    # the population, and a name in both files gets the sum.
    census: dict[tuple[str, str], float] = {}
    for file, part in CENSUS_FILES.items():
        path = paths.raw_dir / "census1990" / file
        if path.exists():
            share = 1.0 if part == "family" else 0.5
            for name, frequency in parse_census(path.read_bytes()):
                key = (part, name.title())
                census[key] = census.get(key, 0.0) + share * frequency
    people += [
        {"source": "census1990", "language": "us", "part": part, "name": name, "weight": weight}
        for (part, name), weight in sorted(census.items())
    ]
    tables = {
        "companies": pa.Table.from_pylist(
            sorted(companies.values(), key=lambda r: r["lei"]), schema=COMPANIES_SCHEMA
        ),
        "person_names": pa.Table.from_pylist(people, schema=PERSON_NAMES_SCHEMA),
    }
    for table, data in tables.items():
        paths.silver(table).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(data, paths.silver(table))
    return {table: data.num_rows for table, data in tables.items()}
