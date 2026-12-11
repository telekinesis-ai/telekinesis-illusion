"""Write the Markdown reports of the ABC pipeline steps."""

import collections
import datetime
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from telekinesis.illusion.asset_preparation.abc.meta import FieldStats
from telekinesis.illusion.asset_preparation.abc.sources import ArchiveFile

# Field names that may bear on a licence decision. This only shortlists
# fields for a human to read; it decides nothing.
_LICENCE_HINT = re.compile(
    r"created|modified|owner|author|user|public|visib|permission|plan|"
    r"licen|enterprise|education|anonymous|trash|share|copied|team|company",
    re.IGNORECASE,
)
_NUM_REASONS = 20


def write_meta_report(
    path: Path,
    chunk: int,
    archive: ArchiveFile,
    model_files: Mapping[str, Sequence[str]],
    records: Sequence[Mapping[str, Any]],
    field_stats: Sequence[FieldStats],
    policy_path: Path,
    policy_sha256: str,
) -> None:
    """Write the report of the meta step.

    Args:
        path: The Markdown file.
        chunk: Chunk index.
        archive: The meta archive.
        model_files: Archive members of each model index.
        records: Licence state record of each model.
        field_stats: Summary of each metadata field.
        policy_path: The licence policy file.
        policy_sha256: SHA-256 of the policy file.
    """
    total = len(records)
    documents = collections.Counter(
        record["document_id"] for record in records if record["document_id"]
    )
    statuses = collections.Counter(record["status"] for record in records)
    reasons = collections.Counter(
        (record["status"], record["reason"]) for record in records
    )
    read = sum(1 for record in records if record["document_id"])
    sample = [members[0] for members in list(model_files.values())[:3]]

    lines = [
        f"# ABC chunk {chunk:04d}: metadata and licence report",
        "",
        f"Created {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC.",
        "",
        "## Archive",
        "",
        f"- File: `{archive.filename}`, {archive.size:,} bytes, MD5 "
        f"`{archive.md5}` (verified)",
        f"- Models (directories): {total:,}",
        f"- Models with readable metadata: {read:,}",
        "- Layout: " + ", ".join(f"`{member}`" for member in sample),
        f"- Onshape documents: {len(documents):,}; models per document: "
        + _distribution(documents.values()),
        "",
        "## Licence decisions",
        "",
        f"Policy `{policy_path}` (SHA-256 `{policy_sha256[:16]}...`).",
        "",
        "| Status | Models | Share |",
        "|---|---:|---:|",
        *(
            f"| {status} | {count:,} | {_percent(count, total)} |"
            for status, count in sorted(statuses.items())
        ),
        "",
        "| Status | Reason | Models |",
        "|---|---|---:|",
        *(
            f"| {status} | {_cell(reason)} | {count:,} |"
            for (status, reason), count in reasons.most_common(_NUM_REASONS)
        ),
        "",
        "## Fields that may bear on licensing",
        "",
        "Shortlisted by name only; check the values in the full table.",
        "",
        *_field_table(
            [
                stats
                for stats in field_stats
                if _LICENCE_HINT.search(stats.name)
            ],
            read,
        ),
        "",
        "## All fields",
        "",
        *_field_table(field_stats, read),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_quality_report(
    path: Path,
    chunk: int,
    archives: Mapping[str, ArchiveFile],
    process_statuses: Sequence[str],
    limits: Any,
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Write the report of the quality step.

    Args:
        path: The Markdown file.
        chunk: Chunk index.
        archives: The step and obj archives.
        process_statuses: Licence statuses that were processed.
        limits: The mesh rejection thresholds.
        records: Quality record of each processed model.
    """
    total = len(records)
    results = collections.Counter(record["quality"] for record in records)
    reasons = collections.Counter(
        _reason_group(record["reason"])
        for record in records
        if record["quality"] == "rejected"
    )
    licences = collections.Counter(
        (record["licence"]["status"], record["quality"]) for record in records
    )
    units = collections.Counter(record.get("step_units") for record in records)
    passed = [record for record in records if record["quality"] == "passed"]
    rejected = [record for record in records if record["quality"] == "rejected"]

    lines = [
        f"# ABC chunk {chunk:04d}: quality report",
        "",
        f"Created {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC.",
        "",
        "## Inputs",
        "",
        *(
            f"- {fmt}: `{archive.filename}`, {archive.size:,} bytes, MD5 "
            f"`{archive.md5}` (verified)"
            for fmt, archive in archives.items()
        ),
        f"- Licence statuses processed: {', '.join(process_statuses)}",
        f"- Mesh limits: {limits}",
        "",
        "## Results",
        "",
        "| Quality | Models | Share |",
        "|---|---:|---:|",
        *(
            f"| {quality} | {count:,} | {_percent(count, total)} |"
            for quality, count in sorted(results.items())
        ),
        "",
        "| Licence status | Quality | Models |",
        "|---|---|---:|",
        *(
            f"| {status} | {quality} | {count:,} |"
            for (status, quality), count in sorted(licences.items())
        ),
        "",
        "| Rejection reason | Models |",
        "|---|---:|",
        *(
            f"| {_cell(reason)} | {count:,} |"
            for reason, count in reasons.most_common()
        ),
        "",
        "## STEP units",
        "",
        "| Units | Models |",
        "|---|---:|",
        *(
            f"| {_cell(unit)} | {count:,} |"
            for unit, count in units.most_common(_NUM_REASONS)
        ),
        "",
        f"## Passed meshes ({len(passed):,})",
        "",
        f"- Triangles: {_quantiles([record['faces'] for record in passed])}",
        f"- Bodies: {_quantiles([record['bodies'] for record in passed])}",
        "- Watertight: "
        + _percent(sum(record["watertight"] for record in passed), len(passed)),
        "- Longest extent (m): "
        + _quantiles([record["size_m"][0] for record in passed]),
        "- Shortest extent (m): "
        + _quantiles([record["size_m"][2] for record in passed]),
        "",
        f"## Rejected models ({len(rejected):,})",
        "",
        "| Model | Reason |",
        "|---|---|",
        *(
            f"| {record['index']} | {_cell(record['reason'])} |"
            for record in rejected
        ),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _reason_group(reason: Any) -> str:
    """Return a rejection reason without its error details."""
    return str(reason).split(":", 1)[0]


def _quantiles(values: Sequence[float]) -> str:
    if not values:
        return "none"
    ordered = sorted(values)

    def at(share: float) -> float:
        return ordered[min(len(ordered) - 1, int(share * len(ordered)))]

    return ", ".join(
        f"{label} {at(share):.4g}"
        for label, share in (
            ("min", 0.0),
            ("p10", 0.1),
            ("median", 0.5),
            ("p90", 0.9),
            ("max", 1.0),
        )
    )


def _field_table(stats: Sequence[FieldStats], total: int) -> list[str]:
    rows = [
        "| Field | Filled | Types | Distinct | Examples | Range |",
        "|---|---:|---|---:|---|---|",
    ]
    for field in stats:
        types = ", ".join(
            f"{name} {count}" for name, count in field.types.items()
        )
        value_range = (
            f"{field.earliest:%Y-%m-%d} to {field.latest:%Y-%m-%d}"
            if field.earliest is not None
            else ""
        )
        rows.append(
            f"| `{field.name}` | {_percent(field.filled, total)} | {types} | "
            f"{field.distinct:,} | "
            f"{'<br>'.join(_cell(example) for example in field.examples)} | "
            f"{value_range} |"
        )
    return rows


def _distribution(values: Any) -> str:
    counts = sorted(values)
    if not counts:
        return "none"
    return (
        f"min {counts[0]}, median {counts[len(counts) // 2]}, max {counts[-1]}"
    )


def _percent(count: int, total: int) -> str:
    return f"{100 * count / total:.1f} %" if total else "n/a"


def _cell(text: Any) -> str:
    """Escape text for a Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")
