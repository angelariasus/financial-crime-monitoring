"""The open name sources of the screening negatives, against a fake HTTP service with made-up
names."""

import gzip
import json

import httpx
import pyarrow.parquet as pq

from fincrime import name_sources as ns


def gleif_body(country: str, page: int, size: int, total: int) -> dict:
    records = [
        {
            "id": f"TEST{country}{page:04d}{i:08d}",
            "attributes": {
                "lei": f"TEST{country}{page:04d}{i:08d}",
                "entity": {
                    "legalName": {"name": f"Fabrikam {country} {page}-{i} Ltd"},
                    "legalAddress": {"country": country},
                    "category": "GENERAL",
                    "otherNames": [],
                    "transliteratedOtherNames": [],
                },
            },
        }
        for i in range(size)
    ]
    return {
        "meta": {
            "goldenCopy": {"publishDate": "2031-03-14T08:00:00Z"},
            "pagination": {"total": total},
        },
        "data": records,
    }


class FakeSources:
    def __init__(self, truncate=()):
        self.truncate = set(truncate)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert "fincrime" in request.headers["user-agent"]
        if request.url.host == "api.gleif.org":
            params = request.url.params
            size = int(params["page[size]"])
            country = params["filter[entity.legalAddress.country]"]
            return httpx.Response(
                200, json=gleif_body(country, int(params["page[number]"]), min(size, 3), 450)
            )
        if request.url.host == "query.wikidata.org":
            query = request.url.params["query"]
            body = "item,label\nhttp://x/Q1,Quenbury\nhttp://x/Q2,Zarifov (surname)\n"
            body += "http://x/Q3,Ilsabet\n"
            if query in self.truncate:
                self.truncate.discard(query)
                body = body[:-4] + "java.util.concurrent.TimeoutException\n"
            return httpx.Response(200, text=body)
        name = request.url.path.rsplit("/", 1)[1]
        rows = {
            "dist.all.last": "QUENBURY 1.000 1.000 1\nZARIFOV 0.500 1.500 2\n",
            "dist.male.first": "BRAMWELL 2.000 2.000 1\n",
            "dist.female.first": "ILSABET 1.000 1.000 1\nBRAMWELL 0.100 1.100 2\n",
        }
        return httpx.Response(200, text=rows[name])


def test_complete_csv_cuts_a_timed_out_answer_to_its_complete_rows():
    full = b"item,label\nq1,Alpha\nq2,Beta\n"
    assert ns.complete_csv(full) == (full, False)
    cut, truncated = ns.complete_csv(b"item,label\nq1,Alpha\nq2,Be")
    assert (cut, truncated) == (b"item,label\nq1,Alpha\n", True)
    cut, truncated = ns.complete_csv(
        b"item,label\nq1,Alpha\nq2,Bejava.util.concurrent.TimeoutException\n\tat x\n"
    )
    assert (cut, truncated) == (b"item,label\nq1,Alpha\n", True)
    assert ns.parse_wikidata_csv(b"item,label\nq1,Alpha\nq2,Be") == ["Alpha"]


def test_download_and_tables(tmp_path):
    # Every Wikidata answer for the first language is cut once, then complete.
    first = next(iter(ns.WIKIDATA_LANGUAGES.values()))[0]
    truncated = {ns.WIKIDATA_QUERY.format(cls=c, lang=first) for c in ns.WIKIDATA_CLASSES.values()}
    service = FakeSources(truncate=truncated)
    client = httpx.Client(
        transport=httpx.MockTransport(service), headers={"User-Agent": ns.USER_AGENT}
    )
    paths = ns.NamePaths(tmp_path)
    manifest = ns.download_names(
        paths, client=client, gleif_pages_per_country=2, sleep=lambda s: None
    )
    assert manifest["gleif_golden_copy_publish_date"] == "2031-03-14T08:00:00Z"
    assert len(manifest["files"]["gleif"]) == 2 * len(ns.GLEIF_COUNTRIES)
    assert not any(r["truncated"] for r in manifest["files"]["wikidata"].values())
    assert set(manifest["licences"]) == {"gleif", "wikidata", "census1990"}
    page = next(iter(manifest["files"]["gleif"].values()))
    assert page["params"]["filter[entity.status]"] == "ACTIVE" and len(page["sha256"]) == 64

    # A second run reuses what is on disk: only the country totals are asked again.
    before = len(service.requests)
    ns.download_names(paths, client=client, gleif_pages_per_country=2, sleep=lambda s: None)
    gleif_pages = [
        r
        for r in service.requests[before:]
        if r.url.host == "api.gleif.org" and r.url.params["page[size]"] != "1"
    ]
    assert gleif_pages == []

    counts = ns.build_name_tables(paths)
    companies = pq.read_table(paths.silver("companies")).to_pandas()
    assert counts["companies"] == len(companies) == 2 * 3 * len(ns.GLEIF_COUNTRIES)
    assert set(companies["country"]) == set(ns.GLEIF_COUNTRIES.values())
    people = pq.read_table(paths.silver("person_names")).to_pandas()
    wikidata = people[people["source"] == "wikidata"]
    assert "Zarifov (surname)" not in set(wikidata["name"])  # qualified labels are dropped
    census = people[people["source"] == "census1990"].set_index(["part", "name"])["weight"]
    assert census[("given", "Bramwell")] == 0.5 * 2.0 + 0.5 * 0.1  # shares of both sexes
    assert census[("family", "Quenbury")] == 1.0


def test_a_non_latin_legal_name_falls_back_to_a_transliterated_one():
    body = gleif_body("ZZ", 1, 1, 1)
    entity = body["data"][0]["attributes"]["entity"]
    entity["legalName"] = {"name": "Фабрикам"}
    entity["transliteratedOtherNames"] = [{"name": "Fabrikam"}]
    rows = ns.parse_gleif_page(gzip.compress(json.dumps(body).encode()))
    assert rows[0]["name"] == "Fabrikam" and rows[0]["country"] is None
