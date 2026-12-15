"""Download ABC archives with retries and MD5 verification.

A download is written to ``<archive>.part`` and moved into place only after
its size and MD5 match ``size.yml`` and ``md5.yml``. A ``<archive>.verified``
marker records the verification, so verified archives are never downloaded or
hashed again. archive.nyu.edu ignores HTTP range requests (checked on
2026-12-11), so an interrupted download restarts from the beginning.
"""

import hashlib
import json
import os
import shutil
import time
from collections.abc import Sequence
from concurrent import futures
from pathlib import Path

import httpx
from loguru import logger
from tqdm import tqdm

from telekinesis.illusion.asset_preparation.abc.sources import ArchiveFile

_CHUNK_BYTES = 1 << 20


class ChecksumError(Exception):
    """A downloaded archive does not match its expected size or MD5."""


class DownloadError(Exception):
    """One or more archives could not be downloaded."""


class InsufficientDiskSpaceError(Exception):
    """The free disk space is below what a step needs."""


def is_verified(path: Path, archive: ArchiveFile) -> bool:
    """Return whether an archive file was verified against its checksum."""
    marker = _marker_path(path)
    if not (path.is_file() and marker.is_file()):
        return False
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        recorded == {"md5": archive.md5, "size": archive.size}
        and path.stat().st_size == archive.size
    )


def ensure_disk_space(
    directory: Path, required_bytes: int, reserve_bytes: int
) -> None:
    """Check that a directory's disk has room for a step.

    Args:
        directory: A directory on the disk, created if missing.
        required_bytes: Bytes the step writes.
        reserve_bytes: Bytes that must stay free afterwards.

    Raises:
        InsufficientDiskSpaceError: If the free space is too small.
    """
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < required_bytes + reserve_bytes:
        raise InsufficientDiskSpaceError(
            f"'{directory}' has {free / 1e9:.1f} GB free, but "
            f"{required_bytes / 1e9:.1f} GB plus a reserve of "
            f"{reserve_bytes / 1e9:.1f} GB are needed."
        )


def download_archive(
    archive: ArchiveFile,
    raw_dir: Path,
    client: httpx.Client,
    retries: int = 4,
    backoff_seconds: float = 5.0,
) -> Path:
    """Download and verify one archive, unless it is already verified.

    Args:
        archive: The archive.
        raw_dir: Directory the archive is written to.
        client: HTTP client.
        retries: Number of retries after a failed attempt.
        backoff_seconds: Wait before the first retry; it doubles with each
            further retry.

    Returns:
        The verified archive path.

    Raises:
        httpx.HTTPError: If the last attempt fails to download.
        ChecksumError: If the last attempt downloads a mismatching file.
    """
    path = raw_dir / archive.filename
    if is_verified(path, archive):
        return path
    raw_dir.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        # The marker is missing or stale: verify the file instead of
        # downloading it again.
        if (
            path.stat().st_size == archive.size
            and _md5_of_file(path) == archive.md5
        ):
            _write_marker(path, archive)
            return path
        path.unlink()
    for attempt in range(retries + 1):
        try:
            _download_once(archive, path, client)
            return path
        except (httpx.HTTPError, ChecksumError) as error:
            if attempt == retries:
                raise
            delay = backoff_seconds * 2**attempt
            logger.warning(
                f"Download of '{archive.filename}' failed ({error}); "
                f"retry {attempt + 1}/{retries} in {delay:.0f} s."
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def download_archives(
    archives: Sequence[ArchiveFile],
    raw_dir: Path,
    client: httpx.Client,
    workers: int = 4,
    retries: int = 4,
    backoff_seconds: float = 5.0,
) -> dict[str, Path]:
    """Download and verify archives in parallel.

    Every archive is attempted even if another fails.

    Args:
        archives: The archives.
        raw_dir: Directory the archives are written to.
        client: HTTP client, shared by the workers.
        workers: Number of parallel downloads.
        retries: Retries per archive, see ``download_archive``.
        backoff_seconds: First retry wait, see ``download_archive``.

    Returns:
        The verified path of each archive file name.

    Raises:
        DownloadError: If any archive fails; the message names each one.
    """
    paths = {}
    failures = []
    with futures.ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = {
            executor.submit(
                download_archive,
                archive,
                raw_dir,
                client,
                retries,
                backoff_seconds,
            ): archive
            for archive in archives
        }
        for job in futures.as_completed(jobs):
            archive = jobs[job]
            try:
                paths[archive.filename] = job.result()
            except (httpx.HTTPError, ChecksumError) as error:
                failures.append(f"{archive.filename}: {error}")
            else:
                logger.info(f"Verified '{archive.filename}'.")
    if failures:
        raise DownloadError("; ".join(sorted(failures)))
    return paths


def _download_once(
    archive: ArchiveFile, path: Path, client: httpx.Client
) -> None:
    """Download an archive into a part file, verify it and move it."""
    part = path.with_name(path.name + ".part")
    digest = hashlib.md5()
    size = 0
    try:
        with client.stream("GET", archive.url) as response:
            response.raise_for_status()
            with part.open("wb") as file, tqdm(
                total=archive.size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=archive.filename,
                leave=False,
            ) as progress:
                for block in response.iter_bytes(_CHUNK_BYTES):
                    file.write(block)
                    digest.update(block)
                    size += len(block)
                    progress.update(len(block))
        if size != archive.size:
            raise ChecksumError(f"size {size} B, expected {archive.size} B")
        if digest.hexdigest() != archive.md5:
            raise ChecksumError(
                f"MD5 {digest.hexdigest()}, expected {archive.md5}"
            )
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    _write_marker(path, archive)


def _marker_path(path: Path) -> Path:
    return path.with_name(path.name + ".verified")


def _write_marker(path: Path, archive: ArchiveFile) -> None:
    _marker_path(path).write_text(
        json.dumps({"md5": archive.md5, "size": archive.size}),
        encoding="utf-8",
    )


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()
