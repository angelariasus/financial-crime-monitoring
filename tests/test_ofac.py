"""OFAC list parsing, ingestion and download, on made-up entries and a fake HTTP service.

Every entry below is invented; only the layout follows OFAC's published formats.
"""

import json

import httpx
import pyarrow.parquet as pq
import pytest

from fincrime import ofac

NS = "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/XML"
SDN_XML = f"""<?xml version="1.0" standalone="yes"?>
<sdnList xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns="{NS}">
  <publshInformation>
    <Publish_Date>03/14/2031</Publish_Date>
    <Record_Count>3</Record_Count>
  </publshInformation>
  <sdnEntry>
    <uid>101</uid>
    <lastName>FABRIKAM NORTHWIND TRADING LLC</lastName>
    <sdnType>Entity</sdnType>
    <programList><program>TEST-A</program></programList>
    <idList>
      <id><uid>9</uid><idType>Legal Entity Number</idType>
        <idNumber>ZZZZ00TEST0000000001</idNumber></id>
    </idList>
    <akaList>
      <aka><uid>11</uid><type>a.k.a.</type><category>strong</category>
        <lastName>FABRIKAM "NORTHWIND"</lastName></aka>
      <aka><uid>12</uid><type>a.k.a.</type><category>weak</category><lastName>FNT</lastName></aka>
    </akaList>
    <addressList><address><uid>5</uid><city>Nowhere</city><country>Atlantis</country></address>
    </addressList>
  </sdnEntry>
  <sdnEntry>
    <uid>102</uid>
    <firstName>Odalys</firstName>
    <lastName>QUENBY</lastName>
    <sdnType>Individual</sdnType>
    <programList><program>TEST-B</program><program>TEST-C</program></programList>
    <akaList>
      <aka><uid>21</uid><type>f.k.a.</type><category>strong</category>
        <lastName>QUENBYE</lastName><firstName>Odalis</firstName></aka>
    </akaList>
    <dateOfBirthList>
      <dateOfBirthItem><uid>31</uid><dateOfBirth>01 Feb 1961</dateOfBirth>
        <mainEntry>true</mainEntry></dateOfBirthItem>
      <dateOfBirthItem><uid>32</uid><dateOfBirth>1963 to 1965</dateOfBirth>
        <mainEntry>false</mainEntry></dateOfBirthItem>
    </dateOfBirthList>
    <placeOfBirthList>
      <placeOfBirthItem><uid>33</uid><placeOfBirth>Port Imaginary, Lemuria</placeOfBirth>
        <mainEntry>true</mainEntry></placeOfBirthItem>
    </placeOfBirthList>
    <nationalityList><nationality><uid>34</uid><country>Lemuria</country>
      <mainEntry>true</mainEntry></nationality></nationalityList>
  </sdnEntry>
  <sdnEntry>
    <uid>103</uid>
    <lastName>SEA WANDERER</lastName>
    <sdnType>Vessel</sdnType>
    <programList><program>TEST-A</program></programList>
    <vesselInfo><callSign>ZZZ9</callSign><vesselFlag>Atlantis</vesselFlag></vesselInfo>
  </sdnEntry>
</sdnList>
"""
CONS_XML = f"""<?xml version="1.0" standalone="yes"?>
<sdnList xmlns="{NS}">
  <publshInformation><Publish_Date>02/01/2031</Publish_Date><Record_Count>1</Record_Count>
  </publshInformation>
  <sdnEntry><uid>201</uid><lastName>CONTOSO BANK</lastName><sdnType>Entity</sdnType>
    <programList><program>TEST-D</program></programList></sdnEntry>
</sdnList>
"""
# The CSV exports: no header, -0- (with or without a trailing space) for empty fields, double
# quotes inside names written as single quotes, weak aliases only in the remarks, a DOS
# end-of-file byte at the end.
CSV = {
    "SDN.CSV": (
        '101,"FABRIKAM NORTHWIND TRADING LLC",-0- ,"TEST-A",-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,'
        "\"a.k.a. 'FNT'.\"\r\n"
        '102,"QUENBY, Odalys","individual","TEST-B] [TEST-C",-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0-,'
        "-0- \r\n"
        '103,"SEA WANDERER","vessel","TEST-A",-0- ,"ZZZ9",-0- ,-0- ,-0- ,"Atlantis",-0- ,-0- \r\n'
        "\x1a"
    ),
    "ALT.CSV": (
        '101,11,"aka","FABRIKAM \'NORTHWIND\'",-0- \r\n102,21,"fka","QUENBYE, Odalis",-0- \r\n\x1a'
    ),
    "ADD.CSV": '101,5,-0- ,"Nowhere","Atlantis",-0- \r\n\x1a',
    "SDN_COMMENTS.CSV": '101,"more remarks"\r\n\x1a',
    "CONS_PRIM.CSV": (
        '201,"CONTOSO BANK",-0- ,"TEST-D",-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- \r\n\x1a'
    ),
    "CONS_ALT.CSV": "\x1a",
}
CONTENT = {"SDN.XML": SDN_XML, "CONSOLIDATED.XML": CONS_XML, **CSV}


def test_csv_without_header_reads_null_markers_as_none():
    rows = ofac.parse_csv(CSV["SDN.CSV"].encode("ascii"), ofac.MAIN_COLUMNS)
    assert [r["ent_num"] for r in rows] == ["101", "102", "103"]
    assert rows[0]["sdn_type"] is None  # "-0- " with its padding
    assert rows[1]["remarks"] is None and rows[1]["vess_owner"] is None  # "-0-" unpadded
    assert rows[1]["sdn_name"] == "QUENBY, Odalys"
    assert rows[2]["vess_flag"] == "Atlantis"
    assert ofac.parse_csv(CSV["CONS_ALT.CSV"].encode(), ofac.ALT_COLUMNS) == []


def test_csv_with_a_header_or_a_wrong_field_count_is_rejected():
    header = b"ent_num,alt_num,alt_type,alt_name,alt_remarks\r\n101,11,aka,X,-0-\r\n"
    with pytest.raises(ofac.OfacError, match="not an entry number"):
        ofac.parse_csv(header, ofac.ALT_COLUMNS)
    with pytest.raises(ofac.OfacError, match="4 fields"):
        ofac.parse_csv(b'101,11,"aka","X"\r\n', ofac.ALT_COLUMNS)


def test_birth_years_from_dates_and_ranges():
    assert ofac.birth_years("01 Feb 1961") == [1961]
    assert ofac.birth_years("1963 to 1965") == [1963, 1964, 1965]
    assert ofac.birth_years("circa 1970") == [1970]
    assert ofac.birth_years("Feb 1961") == [1961]


def _write_raw(paths: ofac.OfacPaths, content=CONTENT) -> None:
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    for name, text in content.items():
        paths.raw(name).write_bytes(text.encode("utf-8"))


def test_ingest_builds_entries_and_names_and_reconciles_with_the_csv(tmp_path):
    paths = ofac.OfacPaths(tmp_path)
    _write_raw(paths)
    report = ofac.ingest_lists(paths)

    entries = pq.read_table(paths.silver("entries")).to_pandas().set_index("uid")
    assert entries.loc[101, "entity_type"] == "entity"
    assert list(entries.loc[101, "legal_entity_numbers"]) == ["ZZZZ00TEST0000000001"]
    assert entries.loc[102, "name"] == "Odalys QUENBY"
    assert list(entries.loc[102, "birth_years"]) == [1961, 1963, 1964, 1965]
    assert list(entries.loc[102, "countries"]) == ["Lemuria"]
    assert list(entries.loc[102, "programs"]) == ["TEST-B", "TEST-C"]
    assert entries.loc[103, "vessel_flag"] == "Atlantis"
    assert entries.loc[201, "list"] == "CONS"

    names = pq.read_table(paths.silver("names")).to_pandas().set_index("name_id")
    assert names.loc["SDN:101:12", "quality"] == "weak"
    assert names.loc["SDN:102:21", ["name_type", "name"]].tolist() == ["fka", "Odalis QUENBYE"]
    assert len(names) == 4 + 3  # four primary names, three aliases

    sdn = report["reconciliation"]["SDN"]
    assert sdn["consistent"], sdn
    assert sdn["xml_aliases_weak"] == 1 and sdn["csv_aliases"] == 1 + 1
    assert sdn["alias_names_differing_in_quotes_only"] == 1
    assert report["entries_by_type"] == {
        "CONS/entity": 1,
        "SDN/entity": 1,
        "SDN/individual": 1,
        "SDN/vessel": 1,
    }


def test_reconciliation_reports_an_alias_missing_from_the_csv(tmp_path):
    paths = ofac.OfacPaths(tmp_path)
    _write_raw(paths, {**CONTENT, "ALT.CSV": '101,11,"aka","FABRIKAM \'NORTHWIND\'",-0-\r\n'})
    sdn = ofac.ingest_lists(paths)["reconciliation"]["SDN"]
    assert sdn["strong_aliases_missing_in_csv"] == 1 and not sdn["consistent"]


def test_ingest_without_raw_files_names_the_command(tmp_path):
    with pytest.raises(ofac.OfacError, match="ofac-download"):
        ofac.ingest_lists(ofac.OfacPaths(tmp_path))


class FakeService:
    """The export endpoint redirects to signed storage, which serves the file."""

    def __init__(self, content=CONTENT, fail_first=()):
        self.content = {k: v.encode("utf-8") for k, v in content.items()}
        self.fail_first = set(fail_first)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert "fincrime" in request.headers["user-agent"]
        name = request.url.path.rsplit("/", 1)[1]
        if request.url.host == "sanctionslistservice.ofac.treas.gov":
            return httpx.Response(
                302, headers={"Location": f"https://storage.example/pub/{name}?X-Amz-Signature=s"}
            )
        if name in self.fail_first:
            self.fail_first.discard(name)
            return httpx.Response(503)
        headers = {"x-amz-meta-publication-id": "77", "last-modified": "Fri, 14 Mar 2031"}
        return httpx.Response(200, headers=headers, content=self.content[name])


def test_download_follows_redirects_retries_and_records_the_publication(tmp_path):
    service = FakeService(fail_first={"SDN.XML"})
    client = httpx.Client(
        transport=httpx.MockTransport(service),
        follow_redirects=True,
        headers={"User-Agent": ofac.USER_AGENT},
    )
    paths = ofac.OfacPaths(tmp_path)
    manifest = ofac.download_lists(paths, client=client, sleep=lambda s: None)

    assert set(manifest["files"]) == set(ofac.FILES)
    assert manifest["publications"]["SDN"] == {"publish_date": "2031-03-14", "record_count": 3}
    assert manifest["publications"]["CONS"]["publish_date"] == "2031-02-01"
    record = manifest["files"]["SDN.XML"]
    assert record["bytes"] == len(SDN_XML.encode()) and len(record["sha256"]) == 64
    assert record["headers"]["x-amz-meta-publication-id"] == "77"
    assert "Signature" not in json.dumps(manifest)  # the signed URL is never kept
    assert paths.raw("SDN.CSV").read_bytes() == CSV["SDN.CSV"].encode()
    assert not list(paths.raw_dir.glob("*.part"))
    stored = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert stored["licence"].startswith("Work of the US government")


def test_download_gives_up_after_repeated_failures(tmp_path):
    def always_down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    client = httpx.Client(transport=httpx.MockTransport(always_down))
    with pytest.raises(ofac.OfacError, match="gave up"):
        ofac.download_lists(
            ofac.OfacPaths(tmp_path), client=client, sleep=lambda s: None, files=("SDN.XML",)
        )
