"""List and extract the per-model files of ABC 7z archives.

Each archive holds one directory per model, named after the model's 8-digit
ABC index, e.g. ``00140000/00140000_5aeb2ec4341fe69afb50c283_metadata_003.yml``
in a meta archive. The middle part of a meta file name is the ID of the
Onshape document the model comes from; several models can share a document.
"""

import collections
import io
import re
from collections.abc import Callable, Collection
from pathlib import Path, PurePosixPath

from tqdm import tqdm

# py7zr comes with the optional 'abc' extra, which the rest of the package
# does not need.
try:
    import py7zr
    import py7zr.io
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "ABC preparation requires the 'abc' extra. Install it with "
        "'python -m pip install \"telekinesis-illusion[abc]\"'."
    ) from error

_MODEL_DIR = re.compile(r"^\d{8}$")


def model_index(member: str) -> str | None:
    """Return the 8-digit model index of an archive member.

    Args:
        member: Member path inside an archive.

    Returns:
        The index, or ``None`` if the member is not a file inside a model
        directory whose name starts with that index.
    """
    parts = PurePosixPath(member).parts
    if len(parts) != 2 or not _MODEL_DIR.match(parts[0]):
        return None
    return parts[0] if parts[1].startswith(f"{parts[0]}_") else None


def list_model_files(archive_path: Path) -> dict[str, list[str]]:
    """List the files of each model in an archive.

    Args:
        archive_path: The 7z archive.

    Returns:
        The sorted member paths of each model index, in index order. Members
        outside a model directory are omitted.
    """
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        infos = archive.list()
    files = collections.defaultdict(list)
    for info in infos:
        if info.is_directory:
            continue
        index = model_index(info.filename)
        if index is not None:
            files[index].append(info.filename)
    return {index: sorted(files[index]) for index in sorted(files)}


def stream_members(
    archive_path: Path,
    members: Collection[str],
    handle: Callable[[str, bytes], None],
) -> None:
    """Decompress archive members into memory and pass each one to a handler.

    The archive is decompressed once and nothing is written to disk. ABC
    archives are solid, so extracting members in several batches would
    decompress the archive once per batch.

    Args:
        archive_path: The 7z archive.
        members: Member paths to decompress; other members are skipped.
        handle: Called once per member, in archive order, with the member
            path and its content.
    """
    if not members:
        return
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        archive.extract(targets=list(members), factory=_HandlerFactory(handle))


class _HandlerFactory(py7zr.io.WriterFactory):
    """Creates in-memory writers that pass their content on when closed."""

    def __init__(self, handle: Callable[[str, bytes], None]) -> None:
        self._handle = handle

    def create(self, filename: str) -> py7zr.io.Py7zIO:
        return _HandlerIO(filename, self._handle)


class _HandlerIO(py7zr.io.Py7zIO):
    """Collects one member's content and hands it on when py7zr closes it."""

    def __init__(
        self, filename: str, handle: Callable[[str, bytes], None]
    ) -> None:
        self._filename = filename
        self._handle = handle
        self._buffer = io.BytesIO()

    def write(self, s: bytes | bytearray) -> int:
        return self._buffer.write(s)

    def read(self, size: int | None = None) -> bytes:
        return self._buffer.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._buffer.seek(offset, whence)

    def flush(self) -> None:
        self._buffer.flush()

    def size(self) -> int:
        return self._buffer.getbuffer().nbytes

    def close(self) -> None:
        data = self._buffer.getvalue()
        self._buffer = io.BytesIO()
        self._handle(self._filename, data)


def extract_members(
    archive_path: Path, members: Collection[str], destination: Path
) -> None:
    """Extract archive members into a directory, keeping their paths.

    Shows a progress bar of the extracted members.

    Args:
        archive_path: The 7z archive.
        members: Member paths to extract.
        destination: Directory the members are extracted into.

    Raises:
        ValueError: If a member path is absolute or leaves the destination.
    """
    for member in members:
        path = PurePosixPath(member)
        if path.is_absolute() or ".." in path.parts or ":" in member:
            raise ValueError(f"Unsafe archive member path '{member}'.")

    with tqdm(
        total=len(members), desc=f"Extracting {archive_path.name}", unit="file"
    ) as bar:

        def write(member: str, data: bytes) -> None:
            path = destination / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            bar.update()

        stream_members(archive_path, members, write)
