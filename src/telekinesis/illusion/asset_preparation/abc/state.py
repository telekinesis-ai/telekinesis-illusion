"""Per-model state of the pipeline steps, stored as JSON Lines."""

import datetime
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TextIO


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Write records atomically, one JSON object per line.

    Timestamps are written in ISO 8601 format.

    Args:
        path: The file; missing parent directories are created.
        records: The records.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as file:
        for record in records:
            file.write(json.dumps(record, default=_to_json, ensure_ascii=False))
            file.write("\n")
    os.replace(file.name, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read the records of a JSON Lines file."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def open_progress(path: Path) -> TextIO:
    """Open a JSON Lines file for appending records.

    A partly written last line of an interrupted run is ended first, so the
    next record starts on its own line.

    Args:
        path: The file; it and its parent directories are created if
            missing.

    Returns:
        The file, open for appending text.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as file:
            file.seek(-1, os.SEEK_END)
            ended = file.read(1) == b"\n"
        if not ended:
            with path.open("ab") as file:
                file.write(b"\n")
    return path.open("a", encoding="utf-8")


def append_jsonl(file: TextIO, record: Mapping[str, Any]) -> None:
    """Append one record to an open JSON Lines file and flush it.

    Args:
        file: The file, opened for appending text.
        record: The record.
    """
    file.write(json.dumps(record, default=_to_json, ensure_ascii=False))
    file.write("\n")
    file.flush()


def read_progress(path: Path, key: str) -> dict[str, dict[str, Any]]:
    """Read the records of an appended JSON Lines file, keyed by a field.

    The file may end with a partly written line from an interrupted run;
    that line is ignored. A later record replaces an earlier one with the
    same key.

    Args:
        path: The file; a missing file has no records.
        key: The field the records are keyed by.

    Returns:
        The last record of each key.
    """
    if not path.exists():
        return {}
    records = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[record[key]] = record
    return records


def _to_json(value: Any) -> Any:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    raise TypeError(f"{type(value).__name__} is not JSON serializable.")
