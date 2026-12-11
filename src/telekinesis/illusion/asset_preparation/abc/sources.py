"""Locate the archives of the ABC dataset and their checksums.

The dataset site publishes, per file format, a download list whose lines
hold an archive URL and file name, e.g.
``https://archive.nyu.edu/rest/bitstreams/88595/retrieve abc_0000_meta_v00.7z``,
plus ``md5.yml`` and ``size.yml`` that map each archive file name to its MD5
digest and its size in bytes.
"""

import dataclasses
import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path

import httpx

BASE_URL = "https://deep-geometry.github.io/abc-dataset/data"
VERSION = "v00"
FORMATS = ("meta", "step", "para", "stl2", "obj", "feat", "stat", "ofs")
NUM_CHUNKS = 100

_ARCHIVE_NAME = re.compile(r"^abc_(\d{4})_([a-z0-9]+)_(v\d{2})\.7z$")


@dataclasses.dataclass(frozen=True)
class ArchiveFile:
    """A downloadable archive of one chunk in one file format.

    Attributes:
        chunk: Chunk index, 0 to 99.
        fmt: File format, one of ``FORMATS``.
        url: Download URL.
        filename: Archive file name, e.g. ``abc_0014_meta_v00.7z``.
        md5: Expected MD5 hex digest.
        size: Expected size in bytes.
    """

    chunk: int
    fmt: str
    url: str
    filename: str
    md5: str
    size: int


def archive_name(chunk: int, fmt: str) -> str:
    """Return the file name of the archive of a chunk in a format."""
    return f"abc_{chunk:04d}_{fmt}_{VERSION}.7z"


def parse_download_list(text: str) -> dict[str, str]:
    """Parse a download list into the URL of each archive file name.

    Args:
        text: The list file content, one ``<url> <file name>`` per line.

    Returns:
        The URL of each archive file name.

    Raises:
        ValueError: If a non-empty line does not hold a URL and a file name.
    """
    urls = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not _ARCHIVE_NAME.match(parts[1]):
            raise ValueError(f"Line {number}: expected '<url> <file>': {line}")
        urls[parts[1]] = parts[0]
    return urls


def parse_mapping(text: str) -> dict[str, str]:
    """Parse ``md5.yml`` or ``size.yml`` into the value of each file name.

    The files are flat ``<file name>: <value>`` mappings. They are parsed
    line by line rather than as YAML, since a YAML parser would turn a digest
    of only digits into an integer and drop its leading zeros.

    Args:
        text: The file content.

    Returns:
        The value of each archive file name, as text.

    Raises:
        ValueError: If a non-empty line is not a ``key: value`` pair.
    """
    values = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        if not separator or not key.strip() or not value.strip():
            raise ValueError(f"Line {number}: expected '<file>: <value>'.")
        values[key.strip()] = value.strip()
    return values


def load_archives(
    fmt: str, chunks: Iterable[int], lists_dir: Path, client: httpx.Client
) -> list[ArchiveFile]:
    """Return the archives of the given chunks in one format.

    The download list, ``md5.yml`` and ``size.yml`` are downloaded once into
    ``lists_dir``.

    Args:
        fmt: File format, one of ``FORMATS``.
        chunks: Chunk indices.
        lists_dir: Cache directory of the list files.
        client: HTTP client for downloading the list files.

    Returns:
        The archives in the order of ``chunks``.

    Raises:
        ValueError: If the format or a chunk is unknown, or a list lacks an
            archive.
        httpx.HTTPError: If a list file cannot be downloaded.
    """
    if fmt not in FORMATS:
        raise ValueError(f"Unknown format '{fmt}', expected one of {FORMATS}.")
    urls = parse_download_list(
        fetch_list(f"{fmt}_{VERSION}.txt", lists_dir, client)
    )
    md5s = parse_mapping(fetch_list("md5.yml", lists_dir, client))
    sizes = parse_mapping(fetch_list("size.yml", lists_dir, client))
    archives = []
    for chunk in chunks:
        if not 0 <= chunk < NUM_CHUNKS:
            raise ValueError(f"Chunk {chunk} is not in 0..{NUM_CHUNKS - 1}.")
        name = archive_name(chunk, fmt)
        missing = [
            source
            for source, table in (
                ("list", urls),
                ("md5", md5s),
                ("size", sizes),
            )
            if name not in table
        ]
        if missing:
            raise ValueError(f"'{name}' is missing from: {', '.join(missing)}.")
        archives.append(
            ArchiveFile(
                chunk=chunk,
                fmt=fmt,
                url=urls[name],
                filename=name,
                md5=md5s[name].lower(),
                size=int(sizes[name]),
            )
        )
    return archives


def fetch_list(name: str, lists_dir: Path, client: httpx.Client) -> str:
    """Return a list file of the dataset site, downloading it once."""
    path = lists_dir / name
    if not path.is_file():
        response = client.get(f"{BASE_URL}/{name}")
        response.raise_for_status()
        lists_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "wb", dir=lists_dir, delete=False
        ) as file:
            file.write(response.content)
        os.replace(file.name, path)
    return path.read_text(encoding="utf-8")
