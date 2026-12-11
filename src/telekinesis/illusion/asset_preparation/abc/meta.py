"""Read ABC metadata files and summarise their fields.

Each model has one YAML file with the Onshape document summary it was taken
from, e.g. ``createdAt``, ``owner.name`` or ``permissionSet``. Nested
mappings are flattened to dotted field names such as ``owner.name``.
"""

import collections
import dataclasses
import datetime
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

_META_NAME = re.compile(r"^(\d{8})_([0-9a-f]+)_metadata_\d+\.yml$")
_MAX_EXAMPLE_LENGTH = 100
_NUM_EXAMPLES = 3


@dataclasses.dataclass(frozen=True)
class FieldStats:
    """Summary of one metadata field over many models.

    Attributes:
        name: Dotted field name.
        present: Number of models that have the field.
        filled: Number of models whose value is not null or empty.
        types: Number of filled values per Python type name.
        distinct: Number of distinct filled values.
        examples: Up to three distinct filled values, shortened.
        earliest: Earliest value, if every filled value is a timestamp.
        latest: Latest value, if every filled value is a timestamp.
    """

    name: str
    present: int
    filled: int
    types: dict[str, int]
    distinct: int
    examples: tuple[str, ...]
    earliest: datetime.datetime | None
    latest: datetime.datetime | None


def parse_meta_name(member: str) -> tuple[str, str]:
    """Return the model index and Onshape document ID of a meta file.

    Args:
        member: Archive member path or file name, e.g.
            ``00140000/00140000_5aeb2ec4341fe69afb50c283_metadata_003.yml``.

    Returns:
        The 8-digit model index and the document ID.

    Raises:
        ValueError: If the name does not follow the meta file pattern.
    """
    match = _META_NAME.match(PurePosixPath(member).name)
    if match is None:
        raise ValueError(f"'{member}' is not an ABC metadata file name.")
    return match.group(1), match.group(2)


def load_meta(path: Path) -> dict[str, Any]:
    """Load a metadata file as flattened fields.

    Args:
        path: The YAML file.

    Returns:
        The value of each dotted field name.

    Raises:
        ValueError: If the file does not hold a YAML mapping.
        yaml.YAMLError: If the file is not valid YAML.
    """
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"'{path}' does not hold a YAML mapping.")
    return flatten(data)


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings to dotted field names.

    Lists are kept as values and not flattened.

    Args:
        data: A mapping, possibly nested.
        prefix: Prefix of the field names.

    Returns:
        The value of each dotted field name.
    """
    fields = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            fields.update(flatten(value, f"{name}."))
        else:
            fields[name] = value
    return fields


def parse_timestamp(value: Any) -> datetime.datetime | None:
    """Parse a timestamp with a time zone.

    Args:
        value: A ``datetime`` or an ISO 8601 string such as
            ``2016-04-26T20:15:29.337+0000``.

    Returns:
        The timestamp, or ``None`` if the value is not a timestamp or has no
        time zone, which would make comparisons ambiguous.
    """
    if isinstance(value, str):
        try:
            value = datetime.datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime.datetime) or value.tzinfo is None:
        return None
    return value


def is_filled(value: Any) -> bool:
    """Return whether a value is neither null nor empty."""
    if value is None:
        return False
    if isinstance(value, (str, list, dict)):
        return bool(value)
    return True


def summarize_fields(
    records: Sequence[Mapping[str, Any]],
) -> list[FieldStats]:
    """Summarise every field over the given flattened metadata records.

    Args:
        records: Flattened metadata of each model.

    Returns:
        The summary of each field, sorted by name.
    """
    values = collections.defaultdict(list)
    for record in records:
        for name, value in record.items():
            values[name].append(value)
    summaries = []
    for name in sorted(values):
        present = values[name]
        filled = [value for value in present if is_filled(value)]
        texts = list(dict.fromkeys(_shorten(value) for value in filled))
        timestamps = [parse_timestamp(value) for value in filled]
        dated = bool(timestamps) and all(
            timestamp is not None for timestamp in timestamps
        )
        summaries.append(
            FieldStats(
                name=name,
                present=len(present),
                filled=len(filled),
                types=dict(
                    collections.Counter(
                        type(value).__name__ for value in filled
                    )
                ),
                distinct=len(texts),
                examples=tuple(texts[:_NUM_EXAMPLES]),
                earliest=min(timestamps) if dated else None,
                latest=max(timestamps) if dated else None,
            )
        )
    return summaries


def _shorten(value: Any) -> str:
    text = repr(value)
    if len(text) > _MAX_EXAMPLE_LENGTH:
        return text[: _MAX_EXAMPLE_LENGTH - 3] + "..."
    return text
