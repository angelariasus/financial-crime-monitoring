"""Download the AMLworld files from Kaggle's public dataset endpoint.

The dataset is public, so the API answers without credentials, but only to clients that look
like a browser. A download request is redirected to a signed Cloud Storage URL that honours
``Range`` requests and reports the object's MD5 in ``x-goog-hash``: interrupted downloads resume
from the partial file, and every finished file is checked against that digest before it takes
its final name.
"""

import base64
import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from fincrime.datasets import DatasetPaths

log = logging.getLogger(__name__)

KAGGLE_DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
KAGGLE_API = "https://www.kaggle.com/api/v1"
LIST_URL = f"{KAGGLE_API}/datasets/list/{KAGGLE_DATASET}"
DOWNLOAD_URL = f"{KAGGLE_API}/datasets/download/{KAGGLE_DATASET}/{{name}}"

# Kaggle rejects requests whose User-Agent does not resemble a browser's.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
CHUNK_BYTES = 1 << 20


class DownloadError(RuntimeError):
    """A file could not be downloaded completely and intact."""


@dataclass(frozen=True)
class FileRecord:
    name: str
    bytes: int
    sha256: str
    md5: str
    downloaded_at: str


def default_client(timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=30.0),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


def list_files(client: httpx.Client) -> dict[str, int]:
    """Return every file of the Kaggle dataset with its size in bytes."""
    sizes: dict[str, int] = {}
    params: dict[str, str] = {}
    while True:
        response = client.get(LIST_URL, params=params)
        response.raise_for_status()
        body = response.json()
        for entry in body.get("datasetFiles", []):
            sizes[entry["name"]] = int(entry["totalBytes"])
        token = body.get("nextPageToken")
        if not token:
            return sizes
        params = {"pageToken": token}


def _server_md5(response: httpx.Response) -> str | None:
    """The object's MD5 from Cloud Storage's ``x-goog-hash: md5=<base64>`` header, as hex."""
    for header in response.headers.get_list("x-goog-hash", split_commas=True):
        algorithm, _, value = header.strip().partition("=")
        if algorithm == "md5":
            return base64.b64decode(value).hex()
    return None


def _digests(path: Path) -> tuple[str, str]:
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def _fetch_once(client: httpx.Client, name: str, size: int, part: Path) -> str | None:
    """Append the missing bytes of ``name`` to ``part``; return the server's MD5 if it sent one."""
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        part.unlink()
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", DOWNLOAD_URL.format(name=name), headers=headers) as response:
        if response.status_code == 416:
            # The partial file no longer matches the object: start over.
            part.unlink(missing_ok=True)
            raise httpx.RemoteProtocolError("range not satisfiable, restarting")
        if response.status_code in RETRYABLE_STATUS:
            raise httpx.RemoteProtocolError(f"HTTP {response.status_code}")
        response.raise_for_status()
        # A server that ignores Range answers 200 with the whole file.
        mode = "ab" if response.status_code == 206 else "wb"
        if mode == "ab":
            log.info("%s: resuming at %d of %d bytes", name, offset, size)
        with part.open(mode) as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
        return _server_md5(response)


def download_file(
    client: httpx.Client,
    name: str,
    size: int,
    target: Path,
    *,
    attempts: int = 5,
    backoff_seconds: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> FileRecord:
    """Download one file to ``target`` through ``<target>.part``, then rename it.

    Network errors and server errors are retried, resuming from the bytes already on disk.
    The file is only renamed once it has the listed size and, when the server reports one,
    the right MD5; a corrupt download is deleted.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    server_md5: str | None = None
    for attempt in range(1, attempts + 1):
        try:
            server_md5 = _fetch_once(client, name, size, part) or server_md5
        except httpx.TransportError as error:
            if attempt == attempts:
                raise DownloadError(
                    f"{name}: gave up after {attempt} attempts ({error})"
                ) from error
            wait = backoff_seconds * 2 ** (attempt - 1)
            log.warning(
                "%s: attempt %d failed (%s), retrying in %.0f s", name, attempt, error, wait
            )
            sleep(wait)
            continue
        if part.stat().st_size == size:
            break
        if attempt == attempts:
            raise DownloadError(f"{name}: {part.stat().st_size} of {size} bytes after retries")
        log.warning("%s: stream ended early at %d bytes", name, part.stat().st_size)
    sha256, md5 = _digests(part)
    if server_md5 is not None and md5 != server_md5:
        part.unlink()
        raise DownloadError(f"{name}: MD5 {md5} does not match the server's {server_md5}")
    part.replace(target)
    return FileRecord(name, size, sha256, md5, datetime.now(UTC).isoformat(timespec="seconds"))


def _read_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def download_dataset(
    paths: DatasetPaths,
    *,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Make ``paths.raw_files`` complete and record their size and digests in the manifest.

    A file already on disk with the listed size is kept; its digests are computed once and
    then reused from the manifest.
    """
    own_client = client is None
    client = client or default_client()
    try:
        listed = list_files(client)
        manifest = _read_manifest(paths.manifest)
        known: dict[str, dict] = manifest.get("files", {})
        records: dict[str, dict] = {}
        for target in paths.raw_files:
            name = target.name
            if name not in listed:
                raise DownloadError(f"{name} is not listed in {KAGGLE_DATASET}")
            size = listed[name]
            if target.exists() and target.stat().st_size == size:
                previous = known.get(name)
                if previous and previous.get("bytes") == size:
                    log.info("%s: already complete", name)
                    records[name] = previous
                    continue
                log.info("%s: present, computing digests", name)
                sha256, md5 = _digests(target)
                stamp = datetime.fromtimestamp(target.stat().st_mtime, UTC)
                record = FileRecord(name, size, sha256, md5, stamp.isoformat(timespec="seconds"))
            else:
                log.info("%s: downloading %.1f MB", name, size / 1e6)
                record = download_file(client, name, size, target, sleep=sleep)
            records[name] = asdict(record)
        manifest = {
            "source": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}",
            "dataset": paths.dataset,
            "files": records,
        }
        paths.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        if own_client:
            client.close()
