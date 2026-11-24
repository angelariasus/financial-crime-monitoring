"""The downloader against a fake Kaggle + Cloud Storage built on httpx.MockTransport."""

import base64
import hashlib
import json

import httpx
import pytest

from fincrime import download
from fincrime.datasets import DatasetPaths

CONTENT = {
    "HI-Small_Trans.csv": b"Timestamp,From Bank\n" + b"2030/01/01 00:05,070\n" * 50,
    "HI-Small_accounts.csv": b"Bank Name,Bank ID\nAtlantis Bank #12,70\n",
    "HI-Small_Patterns.txt": b"BEGIN LAUNDERING ATTEMPT - STACK\n",
}


def md5_header(data: bytes) -> str:
    return "crc32c=AAAAAA==, md5=" + base64.b64encode(hashlib.md5(data).digest()).decode()


class FakeKaggle:
    """Lists the files, redirects downloads to storage, serves byte ranges."""

    def __init__(self, content=CONTENT, *, honour_range=True, corrupt=(), fail_first=()):
        self.content = dict(content)
        self.honour_range = honour_range
        self.corrupt = set(corrupt)
        self.fail_first = set(fail_first)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        assert "Mozilla" in request.headers["user-agent"]
        if path.startswith("/api/v1/datasets/list/"):
            names = sorted(self.content)
            if request.url.params.get("pageToken") == "2":
                page, token = names[2:], None
            else:
                page, token = names[:2], "2"
            body = {
                "datasetFiles": [{"name": n, "totalBytes": len(self.content[n])} for n in page],
                "nextPageToken": token,
            }
            return httpx.Response(200, json=body)
        if path.startswith("/api/v1/datasets/download/"):
            name = path.rsplit("/", 1)[1]
            return httpx.Response(
                302, headers={"Location": f"https://storage.example/bucket/{name}?sig=x"}
            )
        if request.url.host == "storage.example":
            name = path.rsplit("/", 1)[1]
            data = self.content[name]
            served = data[:-1] + b"#" if name in self.corrupt else data
            headers = {"x-goog-hash": md5_header(data)}
            if name in self.fail_first:
                self.fail_first.discard(name)
                # Half the file, then the connection drops.
                return httpx.Response(200, headers=headers, stream=Interrupted(served[:10]))
            requested = request.headers.get("range")
            if requested and self.honour_range:
                start = int(requested.removeprefix("bytes=").rstrip("-"))
                headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
                return httpx.Response(206, headers=headers, content=served[start:])
            return httpx.Response(200, headers=headers, content=served)
        return httpx.Response(404)

    def downloads(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == "storage.example"]


class Interrupted(httpx.SyncByteStream):
    def __init__(self, head: bytes):
        self.head = head

    def __iter__(self):
        yield self.head
        raise httpx.ReadError("connection reset")


@pytest.fixture
def paths(tmp_path):
    return DatasetPaths(tmp_path / "data", "HI-Small")


def client_for(fake: FakeKaggle) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(fake),
        headers={"User-Agent": download.USER_AGENT},
        follow_redirects=True,
    )


def no_sleep(_seconds: float) -> None:
    pass


def test_downloads_every_file_and_writes_a_manifest(paths):
    fake = FakeKaggle()
    manifest = download.download_dataset(paths, client=client_for(fake), sleep=no_sleep)

    for name, data in CONTENT.items():
        assert (paths.raw_dir / name).read_bytes() == data
        record = manifest["files"][name]
        assert record["bytes"] == len(data)
        assert record["sha256"] == hashlib.sha256(data).hexdigest()
        assert record["md5"] == hashlib.md5(data).hexdigest()
    assert json.loads(paths.manifest.read_text(encoding="utf-8")) == manifest
    assert not list(paths.raw_dir.glob("*.part"))


def test_complete_files_are_not_downloaded_again(paths):
    download.download_dataset(paths, client=client_for(FakeKaggle()), sleep=no_sleep)
    fake = FakeKaggle()
    manifest = download.download_dataset(paths, client=client_for(fake), sleep=no_sleep)

    assert fake.downloads() == []
    assert set(manifest["files"]) == set(CONTENT)


def test_present_file_without_manifest_is_hashed_not_downloaded(paths):
    paths.raw_dir.mkdir(parents=True)
    for name, data in CONTENT.items():
        (paths.raw_dir / name).write_bytes(data)
    fake = FakeKaggle()
    manifest = download.download_dataset(paths, client=client_for(fake), sleep=no_sleep)
    assert fake.downloads() == []
    name = "HI-Small_Trans.csv"
    assert manifest["files"][name]["sha256"] == hashlib.sha256(CONTENT[name]).hexdigest()


def test_a_wrong_size_file_is_downloaded_again(paths):
    paths.raw_dir.mkdir(parents=True)
    (paths.raw_dir / "HI-Small_accounts.csv").write_bytes(b"truncated")
    download.download_dataset(paths, client=client_for(FakeKaggle()), sleep=no_sleep)
    assert (paths.raw_dir / "HI-Small_accounts.csv").read_bytes() == CONTENT[
        "HI-Small_accounts.csv"
    ]


def test_partial_file_is_resumed_with_a_range_request(paths):
    name = "HI-Small_Trans.csv"
    paths.raw_dir.mkdir(parents=True)
    (paths.raw_dir / f"{name}.part").write_bytes(CONTENT[name][:30])
    fake = FakeKaggle()
    download.download_dataset(paths, client=client_for(fake), sleep=no_sleep)

    ranges = [r.headers.get("range") for r in fake.downloads() if r.url.path.endswith(name)]
    assert ranges == ["bytes=30-"]
    assert (paths.raw_dir / name).read_bytes() == CONTENT[name]


def test_a_server_ignoring_range_restarts_the_file(paths):
    name = "HI-Small_Trans.csv"
    paths.raw_dir.mkdir(parents=True)
    (paths.raw_dir / f"{name}.part").write_bytes(b"x" * 30)
    download.download_dataset(
        paths, client=client_for(FakeKaggle(honour_range=False)), sleep=no_sleep
    )
    assert (paths.raw_dir / name).read_bytes() == CONTENT[name]


def test_a_dropped_connection_is_retried_from_where_it_stopped(paths):
    name = "HI-Small_Trans.csv"
    fake = FakeKaggle(fail_first={name})
    waits: list[float] = []
    download.download_dataset(paths, client=client_for(fake), sleep=waits.append)

    ranges = [r.headers.get("range") for r in fake.downloads() if r.url.path.endswith(name)]
    assert ranges == [None, "bytes=10-"]
    assert waits == [5.0]
    assert (paths.raw_dir / name).read_bytes() == CONTENT[name]


def test_a_corrupt_download_is_deleted_and_reported(paths):
    name = "HI-Small_Patterns.txt"
    fake = FakeKaggle(corrupt={name})
    with pytest.raises(download.DownloadError, match="MD5"):
        download.download_dataset(paths, client=client_for(fake), sleep=no_sleep)
    assert not (paths.raw_dir / name).exists()
    assert not (paths.raw_dir / f"{name}.part").exists()


def test_a_file_missing_from_the_listing_is_an_error(paths):
    content = {k: v for k, v in CONTENT.items() if "Patterns" not in k}
    with pytest.raises(download.DownloadError, match="not listed"):
        download.download_dataset(paths, client=client_for(FakeKaggle(content)), sleep=no_sleep)
