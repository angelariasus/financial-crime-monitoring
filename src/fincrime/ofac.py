"""The US Treasury OFAC sanctions lists: download, parsing and ingestion to bronze and silver.

OFAC's Sanctions List Service publishes the Specially Designated Nationals list (SDN) and the
consolidated non-SDN lists in several formats; each export URL answers with a redirect to a
short-lived signed storage URL. The lists are works of the US government and in the public
domain.

The XML exports (``SDN.XML``, ``CONSOLIDATED.XML``) are the source of the silver tables: they
give the first and last name of individuals separately, every alias with its type (a.k.a.,
f.k.a., n.k.a.) and its quality (strong or weak), the entity type, the programs, dates and
places of birth, nationalities, citizenships, addresses and identity documents. The legacy CSV
exports carry the same entries but put weak aliases only in the free-text remarks; they are
downloaded too and reconciled with the XML (``reconcile``), and their parser (``read_csv``)
follows OFAC's data specification: no header row, comma-separated, double-quoted text, ``-0-``
for an empty field, a DOS end-of-file byte at the end.

Layout under the data directory: ``raw/ofac/`` (the files and ``manifest.json``),
``lake/ofac/bronze/`` (every record as published, as text), ``lake/ofac/silver/`` (``entries``
and ``names``) and ``lake/ofac/quality.json``.
"""

import csv
import hashlib
import io
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

EXPORTS_URL = "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/{name}"
USER_AGENT = "fincrime-screening/0.1 (python-httpx)"
SPEC_URLS = {
    "SDN": "https://ofac.treasury.gov/media/29976/download",
    "CONS": "https://www.treasury.gov/ofac/downloads/consolidated/cons_dat_spec.txt",
}
LISTS = ("SDN", "CONS")
XML_FILES = {"SDN": "SDN.XML", "CONS": "CONSOLIDATED.XML"}
NULL = "-0-"

# Column layouts of OFAC's "SDN CSV" data specification (SDN.CSV and CONS_PRIM.CSV share the
# main layout, ALT and CONS_ALT the alias layout, ADD and CONS_ADD the address layout).
MAIN_COLUMNS = (
    "ent_num",
    "sdn_name",
    "sdn_type",
    "program",
    "title",
    "call_sign",
    "vess_type",
    "tonnage",
    "grt",
    "vess_flag",
    "vess_owner",
    "remarks",
)
ALT_COLUMNS = ("ent_num", "alt_num", "alt_type", "alt_name", "alt_remarks")
ADD_COLUMNS = ("ent_num", "add_num", "address", "city_state_postal", "country", "add_remarks")
COMMENTS_COLUMNS = ("ent_num", "remarks_extension")
CSV_FILES: dict[str, tuple[str, ...]] = {
    "SDN.CSV": MAIN_COLUMNS,
    "ALT.CSV": ALT_COLUMNS,
    "ADD.CSV": ADD_COLUMNS,
    "SDN_COMMENTS.CSV": COMMENTS_COLUMNS,
    "CONS_PRIM.CSV": MAIN_COLUMNS,
    "CONS_ALT.CSV": ALT_COLUMNS,
}
FILES = (*XML_FILES.values(), *CSV_FILES)
ENTITY_TYPES = {
    "individual": "individual",
    "entity": "entity",
    "vessel": "vessel",
    "aircraft": "aircraft",
}
# The response metadata worth keeping: when and in which publication the file was issued.
KEPT_HEADERS = (
    "last-modified",
    "etag",
    "x-amz-meta-publication-id",
    "x-amz-meta-delta-name",
    "x-amz-meta-preview-date",
)


class OfacError(RuntimeError):
    """A list file is missing, incomplete or not in the expected format."""


@dataclass(frozen=True)
class OfacPaths:
    data_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / "ofac"

    def raw(self, name: str) -> Path:
        return self.raw_dir / name

    @property
    def manifest(self) -> Path:
        return self.raw_dir / "manifest.json"

    @property
    def lake_dir(self) -> Path:
        return self.data_dir / "lake" / "ofac"

    def bronze(self, table: str) -> Path:
        return self.lake_dir / "bronze" / f"{table}.parquet"

    def silver(self, table: str) -> Path:
        return self.lake_dir / "silver" / f"{table}.parquet"

    @property
    def quality_report(self) -> Path:
        return self.lake_dir / "quality.json"


# Download --------------------------------------------------------------------------------------


def default_client(timeout: float = 120.0) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=30.0),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(
    client: httpx.Client,
    url: str,
    target: Path,
    *,
    attempts: int = 4,
    backoff_seconds: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """GET ``url`` into ``target`` through ``<target>.part``; return the kept response headers.

    Network and server errors are retried; a body shorter than its ``Content-Length`` is an
    error. The redirect target (a signed URL) is never logged.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with client.stream("GET", url) as response:
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.RemoteProtocolError(f"HTTP {response.status_code}")
                response.raise_for_status()
                with part.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        handle.write(chunk)
                expected = response.headers.get("content-length")
                if expected is not None and part.stat().st_size != int(expected):
                    raise httpx.RemoteProtocolError(
                        f"{part.stat().st_size} of {expected} bytes received"
                    )
                headers = {k: response.headers[k] for k in KEPT_HEADERS if k in response.headers}
        except httpx.TransportError as error:
            part.unlink(missing_ok=True)
            if attempt == attempts:
                raise OfacError(
                    f"{target.name}: gave up after {attempt} attempts ({error})"
                ) from error
            wait = backoff_seconds * 2 ** (attempt - 1)
            log.warning(
                "%s: attempt %d failed (%s), retrying in %.0f s", target.name, attempt, error, wait
            )
            sleep(wait)
            continue
        part.replace(target)
        return headers
    raise AssertionError("unreachable")


def publish_info(xml_path: Path) -> dict[str, str | int]:
    """``Publish_Date`` (as ISO date) and ``Record_Count`` from an OFAC XML export's header."""
    info: dict[str, str | int] = {}
    for _, element in ET.iterparse(xml_path, events=("end",)):
        tag = _local(element.tag)
        if tag == "Publish_Date" and element.text:
            info["publish_date"] = datetime.strptime(element.text, "%m/%d/%Y").date().isoformat()
        elif tag == "Record_Count" and element.text:
            info["record_count"] = int(element.text)
        elif tag == "publshInformation":
            break
    return info


def download_lists(
    paths: OfacPaths,
    *,
    client: httpx.Client | None = None,
    files: tuple[str, ...] = FILES,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Fetch every export into ``raw/ofac/`` and write the manifest.

    The lists change between publications, so every run downloads them again; the manifest
    records each file's size, SHA-256, the storage headers (publication id, last modified) and,
    from the XML headers, the publication date and record count of each list.
    """
    own_client = client is None
    client = client or default_client()
    records: dict[str, dict] = {}
    try:
        for name in files:
            target = paths.raw(name)
            log.info("%s: downloading", name)
            headers = fetch(client, EXPORTS_URL.format(name=name), target, sleep=sleep)
            records[name] = {
                "name": name,
                "url": EXPORTS_URL.format(name=name),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
                "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "headers": headers,
            }
    finally:
        if own_client:
            client.close()
    publications = {}
    for list_name, xml_name in XML_FILES.items():
        if xml_name in records:
            publications[list_name] = publish_info(paths.raw(xml_name))
    ids = {r["headers"].get("x-amz-meta-publication-id") for r in records.values()} - {None}
    if len(ids) > 1:
        log.warning("files come from different publications: %s", sorted(ids))
    manifest = {
        "source": "US Treasury, Office of Foreign Assets Control (OFAC), Sanctions List Service",
        "licence": "Work of the US government: public domain (17 U.S.C. 105)",
        "specifications": SPEC_URLS,
        "publications": publications,
        "files": records,
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# CSV -------------------------------------------------------------------------------------------


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252")


def parse_csv(data: bytes, columns: tuple[str, ...]) -> list[dict[str, str | None]]:
    """Rows of an OFAC CSV export as dicts, with ``-0-`` (padded or not) read as None.

    The files have no header; the column names come from the data specification. A row with
    another number of fields is an error, and so is a first row that looks like a header.
    """
    text = _decode(data).rstrip("\x1a\r\n ")
    rows: list[dict[str, str | None]] = []
    for line, fields in enumerate(csv.reader(io.StringIO(text, newline="")), start=1):
        if not fields or fields == [""]:
            continue
        if len(fields) != len(columns):
            raise OfacError(f"line {line}: {len(fields)} fields, expected {len(columns)}")
        if line == 1 and not fields[0].strip().isdigit():
            raise OfacError(f"line 1 starts with {fields[0]!r}, not an entry number")
        rows.append(
            {
                column: (None if value.strip() in {NULL, ""} else value.strip())
                for column, value in zip(columns, fields, strict=True)
            }
        )
    return rows


def read_csv(path: Path) -> list[dict[str, str | None]]:
    if path.name not in CSV_FILES:
        raise OfacError(f"{path.name} is not one of the CSV exports")
    return parse_csv(path.read_bytes(), CSV_FILES[path.name])


# XML -------------------------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(element: ET.Element, name: str) -> str | None:
    for child in element:
        if _local(child.tag) == name:
            text = (child.text or "").strip()
            return text or None
    return None


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _local(child.tag) == name]


def _items(entry: ET.Element, list_name: str, item_name: str) -> list[ET.Element]:
    return [item for lst in _children(entry, list_name) for item in _children(lst, item_name)]


def iter_xml_entries(path: Path, list_name: str) -> Iterator[dict]:
    """One dict per ``sdnEntry`` with its fields, aliases and details, all as text."""
    for _, element in ET.iterparse(path, events=("end",)):
        if _local(element.tag) != "sdnEntry":
            continue
        uid = _text(element, "uid")
        entry = {
            "list": list_name,
            "uid": uid,
            "sdn_type": _text(element, "sdnType"),
            "first_name": _text(element, "firstName"),
            "last_name": _text(element, "lastName"),
            "title": _text(element, "title"),
            "remarks": _text(element, "remarks"),
            "akas": [
                {
                    "list": list_name,
                    "uid": uid,
                    "aka_uid": _text(aka, "uid"),
                    "aka_type": _text(aka, "type"),
                    "category": _text(aka, "category"),
                    "first_name": _text(aka, "firstName"),
                    "last_name": _text(aka, "lastName"),
                }
                for aka in _items(element, "akaList", "aka")
            ],
            "details": [],
        }
        details = entry["details"]
        for program in _items(element, "programList", "program"):
            details.append(("program", (program.text or "").strip(), None))
        for list_tag, item_tag, field in (
            ("dateOfBirthList", "dateOfBirthItem", "dateOfBirth"),
            ("placeOfBirthList", "placeOfBirthItem", "placeOfBirth"),
            ("nationalityList", "nationality", "country"),
            ("citizenshipList", "citizenship", "country"),
        ):
            for item in _items(element, list_tag, item_tag):
                value = _text(item, field)
                if value:
                    details.append((item_tag, value, _text(item, "mainEntry")))
        for address in _items(element, "addressList", "address"):
            if country := _text(address, "country"):
                details.append(("address_country", country, None))
        for document in _items(element, "idList", "id"):
            kind, number = _text(document, "idType"), _text(document, "idNumber")
            if kind and number:
                details.append((f"id:{kind}", number, _text(document, "idCountry")))
        for vessel in _children(element, "vesselInfo"):
            for field in ("vesselFlag", "vesselType", "callSign"):
                if value := _text(vessel, field):
                    details.append((field, value, None))
        yield entry
        element.clear()


def _table(rows: list[dict], schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=schema)


def _strings(*names: str) -> pa.Schema:
    return pa.schema([(n, pa.string()) for n in names])


BRONZE_ENTRIES = _strings("list", "uid", "sdn_type", "first_name", "last_name", "title", "remarks")
BRONZE_AKAS = _strings("list", "uid", "aka_uid", "aka_type", "category", "first_name", "last_name")
BRONZE_DETAILS = _strings("list", "uid", "field", "value", "qualifier")


def read_xml_bronze(path: Path, list_name: str) -> dict[str, pa.Table]:
    entries, akas, details = [], [], []
    for entry in iter_xml_entries(path, list_name):
        akas.extend(entry.pop("akas"))
        for field, value, qualifier in entry.pop("details"):
            details.append(
                {
                    "list": list_name,
                    "uid": entry["uid"],
                    "field": field,
                    "value": value,
                    "qualifier": qualifier,
                }
            )
        entries.append(entry)
    return {
        "xml_entries": _table(entries, BRONZE_ENTRIES),
        "xml_akas": _table(akas, BRONZE_AKAS),
        "xml_details": _table(details, BRONZE_DETAILS),
    }


# Silver ----------------------------------------------------------------------------------------

_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")


def birth_years(text: str) -> list[int]:
    """Years a date of birth allows: ``01 Jan 1951`` -> [1951]; ``1951 to 1953`` -> 1951-1953;
    ``circa 1951`` -> [1951]."""
    years = [int(y) for y in _YEAR.findall(text)]
    if len(years) == 2 and " to " in text and 0 < years[1] - years[0] <= 15:
        return list(range(years[0], years[1] + 1))
    return sorted(set(years))


def full_name(first: str | None, last: str | None) -> str:
    """A name in the order customers write it: given names, then the surname."""
    return " ".join(part for part in (first, last) if part)


ENTRIES_SCHEMA = pa.schema(
    [
        ("list", pa.string()),
        ("uid", pa.int64()),
        ("entity_type", pa.string()),
        ("name", pa.string()),
        ("title", pa.string()),
        ("programs", pa.list_(pa.string())),
        ("birth_years", pa.list_(pa.int32())),
        ("birth_places", pa.list_(pa.string())),
        ("nationalities", pa.list_(pa.string())),
        ("citizenships", pa.list_(pa.string())),
        ("address_countries", pa.list_(pa.string())),
        ("countries", pa.list_(pa.string())),
        ("vessel_flag", pa.string()),
        ("legal_entity_numbers", pa.list_(pa.string())),
        ("aliases_strong", pa.int32()),
        ("aliases_weak", pa.int32()),
    ]
)
NAMES_SCHEMA = pa.schema(
    [
        ("name_id", pa.string()),
        ("list", pa.string()),
        ("uid", pa.int64()),
        ("entity_type", pa.string()),
        ("name_type", pa.string()),
        ("quality", pa.string()),
        ("first_name", pa.string()),
        ("last_name", pa.string()),
        ("name", pa.string()),
    ]
)
ALIAS_TYPES = {"a.k.a.": "aka", "f.k.a.": "fka", "n.k.a.": "nka"}


def build_silver(bronze: dict[str, pa.Table]) -> dict[str, pa.Table]:
    """``entries`` (one row per listed entry) and ``names`` (its primary name and aliases)."""
    details: dict[tuple[str, str], dict[str, list[str]]] = {}
    for row in bronze["xml_details"].to_pylist():
        fields = details.setdefault((row["list"], row["uid"]), {})
        fields.setdefault(row["field"], []).append(row["value"])
    akas: dict[tuple[str, str], list[dict]] = {}
    for row in bronze["xml_akas"].to_pylist():
        akas.setdefault((row["list"], row["uid"]), []).append(row)

    entries, names = [], []
    for row in bronze["xml_entries"].to_pylist():
        key = (row["list"], row["uid"])
        kind = ENTITY_TYPES.get((row["sdn_type"] or "").lower())
        if kind is None:
            raise OfacError(f"{key}: unknown entity type {row['sdn_type']!r}")
        fields = details.get(key, {})
        places = fields.get("placeOfBirthItem", [])
        nationalities = fields.get("nationality", [])
        citizenships = fields.get("citizenship", [])
        addresses = fields.get("address_country", [])
        # The country of a place of birth is the last part of "City, Province, Country".
        birth_countries = [p.rsplit(",", 1)[-1].strip() for p in places]
        flag = (fields.get("vesselFlag") or [None])[0]
        countries = sorted(
            set(
                nationalities
                + citizenships
                + addresses
                + birth_countries
                + ([flag] if flag else [])
            )
        )
        aliases = akas.get(key, [])
        uid = int(row["uid"])
        entries.append(
            {
                "list": row["list"],
                "uid": uid,
                "entity_type": kind,
                "name": full_name(row["first_name"], row["last_name"]),
                "title": row["title"],
                "programs": fields.get("program", []),
                "birth_years": sorted(
                    {y for text in fields.get("dateOfBirthItem", []) for y in birth_years(text)}
                ),
                "birth_places": places,
                "nationalities": nationalities,
                "citizenships": citizenships,
                "address_countries": sorted(set(addresses)),
                "countries": countries,
                "vessel_flag": flag,
                "legal_entity_numbers": fields.get("id:Legal Entity Number", []),
                "aliases_strong": sum(a["category"] != "weak" for a in aliases),
                "aliases_weak": sum(a["category"] == "weak" for a in aliases),
            }
        )
        names.append(
            {
                "name_id": f"{row['list']}:{uid}:0",
                "list": row["list"],
                "uid": uid,
                "entity_type": kind,
                "name_type": "primary",
                "quality": "strong",
                "first_name": row["first_name"],
                "last_name": row["last_name"],
                "name": full_name(row["first_name"], row["last_name"]),
            }
        )
        for alias in aliases:
            names.append(
                {
                    "name_id": f"{row['list']}:{uid}:{alias['aka_uid']}",
                    "list": row["list"],
                    "uid": uid,
                    "entity_type": kind,
                    "name_type": ALIAS_TYPES.get(alias["aka_type"] or "", "aka"),
                    "quality": "weak" if alias["category"] == "weak" else "strong",
                    "first_name": alias["first_name"],
                    "last_name": alias["last_name"],
                    "name": full_name(alias["first_name"], alias["last_name"]),
                }
            )
    return {
        "entries": _table(entries, ENTRIES_SCHEMA),
        "names": _table([n for n in names if n["name"]], NAMES_SCHEMA),
    }


def csv_name(first: str | None, last: str | None) -> str:
    """How the CSV exports write a name: ``LAST, First``."""
    return ", ".join(part for part in (last, first) if part)


def _csv_quotes(name: str) -> str:
    """The CSV exports write the double quotes inside a name as single quotes."""
    return name.replace('"', "'")


def reconcile(bronze: dict[str, pa.Table]) -> dict:
    """Compare the XML and CSV exports of each list: same entries, same names, and the strong
    aliases of the XML equal to the rows of the alias CSV (which leaves weak aliases out)."""
    report: dict = {}
    for list_name, main, alt in (("SDN", "sdn", "alt"), ("CONS", "cons_prim", "cons_alt")):
        if main not in bronze or alt not in bronze:
            continue
        xml_entries = [r for r in bronze["xml_entries"].to_pylist() if r["list"] == list_name]
        xml_akas = [r for r in bronze["xml_akas"].to_pylist() if r["list"] == list_name]
        csv_entries = {r["ent_num"]: r for r in bronze[main].to_pylist()}
        csv_alts = {(r["ent_num"], r["alt_num"]): r for r in bronze[alt].to_pylist()}
        xml_names = {r["uid"]: csv_name(r["first_name"], r["last_name"]) for r in xml_entries}
        strong = {
            (r["uid"], r["aka_uid"]): csv_name(r["first_name"], r["last_name"])
            for r in xml_akas
            if r["category"] != "weak"
        }
        report[list_name] = {
            "xml_entries": len(xml_entries),
            "csv_entries": len(csv_entries),
            "entries_only_in_xml": len(set(xml_names) - set(csv_entries)),
            "entries_only_in_csv": len(set(csv_entries) - set(xml_names)),
            "entry_names_differing": sum(
                csv_entries[uid]["sdn_name"] != _csv_quotes(name)
                for uid, name in xml_names.items()
                if uid in csv_entries
            ),
            "entry_names_differing_in_quotes_only": sum(
                csv_entries[uid]["sdn_name"] != name
                and csv_entries[uid]["sdn_name"] == _csv_quotes(name)
                for uid, name in xml_names.items()
                if uid in csv_entries
            ),
            "xml_aliases_strong": len(strong),
            "xml_aliases_weak": len(xml_akas) - len(strong),
            "csv_aliases": len(csv_alts),
            "strong_aliases_missing_in_csv": len(set(strong) - set(csv_alts)),
            "csv_aliases_not_strong_in_xml": len(set(csv_alts) - set(strong)),
            "alias_names_differing": sum(
                csv_alts[key]["alt_name"] != _csv_quotes(name)
                for key, name in strong.items()
                if key in csv_alts
            ),
            "alias_names_differing_in_quotes_only": sum(
                csv_alts[key]["alt_name"] != name and csv_alts[key]["alt_name"] == _csv_quotes(name)
                for key, name in strong.items()
                if key in csv_alts
            ),
        }
        report[list_name]["consistent"] = all(
            report[list_name][k] == 0
            for k in (
                "entries_only_in_xml",
                "entries_only_in_csv",
                "entry_names_differing",
                "strong_aliases_missing_in_csv",
                "csv_aliases_not_strong_in_xml",
                "alias_names_differing",
            )
        )
    return report


def resolution(names) -> dict[str, int]:
    """How the list's own entity resolution holds up once names are normalised: entries that
    share a normalised name with another entry (homonyms, or one party listed twice), within a
    list and across the SDN and consolidated lists."""
    from fincrime.names import parse_name

    strong = names[names["quality"] == "strong"]
    keys = [
        parse_name(n, k).sorted_key
        for n, k in zip(strong["name"], strong["entity_type"], strict=True)
    ]
    frame = strong.assign(key=keys)[["list", "uid", "entity_type", "key"]].drop_duplicates()
    frame = frame[frame["key"] != ""]
    per_key = frame.groupby("key").agg(entries=("uid", "size"), lists=("list", "nunique"))
    shared = frame[frame["key"].isin(per_key.index[per_key["entries"] > 1])]
    across = frame[frame["key"].isin(per_key.index[per_key["lists"] > 1])]
    return {
        "names_normalised": len(frame),
        "keys_shared_by_several_entries": int((per_key["entries"] > 1).sum()),
        "entries_sharing_a_name": int(shared[["list", "uid"]].drop_duplicates().shape[0]),
        "keys_in_both_lists": int((per_key["lists"] > 1).sum()),
        "consolidated_entries_sharing_a_name_with_sdn": int(
            across.loc[across["list"] == "CONS", "uid"].nunique()
        ),
    }


def ingest_lists(paths: OfacPaths) -> dict:
    """Write bronze (CSV and XML records as text) and silver tables, and the reconciliation."""
    missing = [name for name in FILES if not paths.raw(name).exists()]
    if missing:
        raise OfacError(
            f"missing {', '.join(missing)} in {paths.raw_dir}; run: fincrime ofac-download"
        )
    started = time.perf_counter()
    bronze: dict[str, pa.Table] = {}
    for name, columns in CSV_FILES.items():
        rows = read_csv(paths.raw(name))
        bronze[name.removesuffix(".CSV").lower()] = _table(rows, _strings(*columns))
    parts = [read_xml_bronze(paths.raw(xml), list_name) for list_name, xml in XML_FILES.items()]
    for table in ("xml_entries", "xml_akas", "xml_details"):
        bronze[table] = pa.concat_tables([p[table] for p in parts])
    silver = build_silver(bronze)
    for layer, tables in (("bronze", bronze), ("silver", silver)):
        for table, data in tables.items():
            path = paths.bronze(table) if layer == "bronze" else paths.silver(table)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(data, path)
    manifest = (
        json.loads(paths.manifest.read_text(encoding="utf-8")) if paths.manifest.exists() else {}
    )
    entries = silver["entries"].to_pandas()
    names = silver["names"].to_pandas()
    report = {
        "publications": manifest.get("publications", {}),
        "reconciliation": reconcile(bronze),
        "rows": {
            **{f"bronze/{t}": d.num_rows for t, d in bronze.items()},
            **{f"silver/{t}": d.num_rows for t, d in silver.items()},
        },
        "entries_by_type": {
            f"{lst}/{kind}": int(count)
            for (lst, kind), count in entries.groupby(["list", "entity_type"]).size().items()
        },
        "names_by_type": {
            f"{nt}/{q}": int(count)
            for (nt, q), count in names.groupby(["name_type", "quality"]).size().items()
        },
        "with_birth_year": int((entries["birth_years"].map(len) > 0).sum()),
        "with_country": int((entries["countries"].map(len) > 0).sum()),
        "with_legal_entity_number": int((entries["legal_entity_numbers"].map(len) > 0).sum()),
        "resolution": resolution(names),
        "seconds": round(time.perf_counter() - started, 1),
    }
    paths.quality_report.parent.mkdir(parents=True, exist_ok=True)
    paths.quality_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_entries(paths: OfacPaths):
    return pq.read_table(paths.silver("entries")).to_pandas()


def load_names(paths: OfacPaths):
    return pq.read_table(paths.silver("names")).to_pandas()
