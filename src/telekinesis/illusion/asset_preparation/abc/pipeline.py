"""Run the steps of the ABC pipeline on one chunk.

The ``meta`` step downloads a chunk's metadata, summarises every field and
decides the licence status of each model. It writes ``report_meta.md`` and
``state/licence.jsonl`` into the chunk directory. The later steps read the
licence state and only process allowed models.
"""

import collections
import dataclasses
import hashlib
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import yaml
from loguru import logger

from telekinesis.illusion.asset_preparation.abc import (
    download,
    extract,
    licence,
    mesh_quality,
    meta,
    report,
    sources,
    state,
)

DEFAULT_ROOT = Path(
    "~/.cache/telekinesis/telekinesis-illusion/abc"
).expanduser()
CONFIG_DIR = Path(__file__).parent / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "abc_pipeline.yaml"
DEFAULT_POLICY = CONFIG_DIR / "abc_licence_policy.yaml"


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    """Settings of the pipeline.

    Attributes:
        download_workers: Number of parallel downloads.
        retries: Retries per failed download.
        backoff_seconds: Wait before the first retry; it doubles per retry.
        reserve_gb: Disk space in GB that must stay free after a step.
        extract_factor: Extracted size per compressed byte of each format.
        process_statuses: Licence statuses whose models the later steps
            process. ``excluded`` is never allowed here.
        quality_workers: Worker processes of the quality step; 0 uses all
            CPUs but one.
        max_in_flight_mb: Most decompressed file content, in MB, queued for
            the quality workers at once.
        obj_scale_to_m: Size of one obj unit in metres. ABC obj files are in
            millimetres, whatever unit their STEP file declares.
        mesh_limits: Thresholds that reject a mesh.
    """

    download_workers: int = 4
    retries: int = 4
    backoff_seconds: float = 5.0
    reserve_gb: float = 20.0
    extract_factor: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: {"meta": 60.0, "step": 8.0, "obj": 4.0}
    )
    process_statuses: tuple[str, ...] = (licence.ALLOWED,)
    quality_workers: int = 0
    max_in_flight_mb: float = 2048.0
    obj_scale_to_m: float = 0.001
    mesh_limits: mesh_quality.MeshLimits = mesh_quality.MeshLimits()

    @classmethod
    def load(cls, path: Path) -> "PipelineConfig":
        """Load the settings from a YAML file.

        Raises:
            ValueError: If a setting is invalid.
        """
        with path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        downloads = data.get("download", {})
        disk = data.get("disk", {})
        quality = data.get("quality") or {}
        statuses = (data.get("licence") or {}).get(
            "process_statuses", [licence.ALLOWED]
        )
        if (
            not isinstance(statuses, list)
            or not statuses
            or not set(statuses) <= {licence.ALLOWED, licence.NEEDS_REVIEW}
        ):
            raise ValueError(
                "licence.process_statuses: a non-empty list of 'allowed' "
                "and 'needs_review'."
            )
        config = cls(
            download_workers=int(downloads.get("workers", 4)),
            retries=int(downloads.get("retries", 4)),
            backoff_seconds=float(downloads.get("backoff_seconds", 5.0)),
            reserve_gb=float(disk.get("reserve_gb", 20.0)),
            extract_factor={
                str(fmt): float(factor)
                for fmt, factor in (disk.get("extract_factor") or {}).items()
            },
            process_statuses=tuple(statuses),
            quality_workers=int(quality.get("workers", 0)),
            max_in_flight_mb=float(quality.get("max_in_flight_mb", 2048.0)),
            obj_scale_to_m=float(quality.get("obj_scale_to_m", 0.001)),
            mesh_limits=mesh_quality.MeshLimits(
                min_faces=int(quality.get("min_faces", 4)),
                max_faces=int(quality.get("max_faces", 500_000)),
                max_bodies=int(quality.get("max_bodies", 5)),
                flat_ratio=float(quality.get("flat_ratio", 0.01)),
            ),
        )
        if config.download_workers < 1 or config.retries < 0:
            raise ValueError("download: workers >= 1 and retries >= 0.")
        if (
            config.quality_workers < 0
            or config.max_in_flight_mb <= 0
            or config.obj_scale_to_m <= 0
        ):
            raise ValueError(
                "quality: workers >= 0, max_in_flight_mb > 0 and "
                "obj_scale_to_m > 0."
            )
        return config


@dataclasses.dataclass(frozen=True)
class ChunkPaths:
    """The directories and files of the pipeline for one chunk."""

    root: Path
    chunk: int

    @property
    def lists_dir(self) -> Path:
        """Cache of the download lists and checksums."""
        return self.root / "lists"

    @property
    def raw_dir(self) -> Path:
        """Verified archives."""
        return self.root / "raw"

    @property
    def chunk_dir(self) -> Path:
        """Outputs of the chunk."""
        return self.root / "chunks" / f"{self.chunk:04d}"

    @property
    def extracted_dir(self) -> Path:
        """Temporarily extracted archive members of the chunk."""
        return self.chunk_dir / "extracted"

    @property
    def licence_state(self) -> Path:
        """Licence decision of each model."""
        return self.chunk_dir / "state" / "licence.jsonl"

    @property
    def meta_report(self) -> Path:
        """Report of the meta step."""
        return self.chunk_dir / "report_meta.md"

    @property
    def step_progress(self) -> Path:
        """STEP features of each model, appended while the step runs."""
        return self.chunk_dir / "state" / "step_progress.jsonl"

    @property
    def mesh_progress(self) -> Path:
        """Mesh checks of each model, appended while the step runs."""
        return self.chunk_dir / "state" / "mesh_progress.jsonl"

    @property
    def quality_state(self) -> Path:
        """Quality result of each processed model."""
        return self.chunk_dir / "state" / "quality.jsonl"

    @property
    def quality_report(self) -> Path:
        """Report of the quality step."""
        return self.chunk_dir / "report_quality.md"


def run_meta_step(
    paths: ChunkPaths,
    config: PipelineConfig,
    policy_path: Path,
    client: httpx.Client,
    dry_run: bool = False,
) -> dict[str, int]:
    """Download a chunk's metadata, inspect it and apply the licence policy.

    Args:
        paths: Directories of the chunk.
        config: Pipeline settings.
        policy_path: Licence policy YAML file.
        client: HTTP client.
        dry_run: Only log the planned actions.

    Returns:
        The number of models per licence status.

    Raises:
        ValueError: If the policy is invalid.
        download.InsufficientDiskSpaceError: If the disk is too full.
        download.DownloadError: If the archive cannot be downloaded.
    """
    policy = licence.load_policy(policy_path)
    (archive,) = sources.load_archives(
        "meta", [paths.chunk], paths.lists_dir, client
    )
    meta_dir = paths.extracted_dir / "meta"
    if dry_run:
        verified = download.is_verified(
            paths.raw_dir / archive.filename, archive
        )
        logger.info(
            f"[dry run] {'use verified' if verified else 'download'} "
            f"'{archive.filename}' ({archive.size / 1e6:.1f} MB) into "
            f"'{paths.raw_dir}'; extract it into '{meta_dir}'; apply "
            f"'{policy_path}'; write '{paths.licence_state}' and "
            f"'{paths.meta_report}'; delete '{meta_dir}'."
        )
        return {}

    download.ensure_disk_space(
        paths.root,
        archive.size * (1 + config.extract_factor.get("meta", 60.0)),
        int(config.reserve_gb * 1e9),
    )
    archive_paths = download.download_archives(
        [archive],
        paths.raw_dir,
        client,
        workers=1,
        retries=config.retries,
        backoff_seconds=config.backoff_seconds,
    )
    archive_path = archive_paths[archive.filename]
    model_files = extract.list_model_files(archive_path)
    shutil.rmtree(meta_dir, ignore_errors=True)
    extract.extract_members(
        archive_path,
        [member for members in model_files.values() for member in members],
        meta_dir,
    )
    try:
        records, fields = _decide_licences(policy, model_files, meta_dir)
    finally:
        shutil.rmtree(meta_dir, ignore_errors=True)
        _remove_if_empty(paths.extracted_dir)

    state.write_jsonl(paths.licence_state, records)
    counts = collections.Counter(record["status"] for record in records)
    report.write_meta_report(
        paths.meta_report,
        chunk=paths.chunk,
        archive=archive,
        model_files=model_files,
        records=records,
        field_stats=meta.summarize_fields(fields),
        policy_path=policy_path,
        policy_sha256=_sha256(policy_path),
    )
    logger.info(
        f"Chunk {paths.chunk:04d}: {dict(sorted(counts.items()))}; report "
        f"'{paths.meta_report}'."
    )
    return dict(counts)


def _decide_licences(
    policy: licence.Policy,
    model_files: Mapping[str, list[str]],
    meta_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load each model's metadata and decide its licence status.

    A model without exactly one readable metadata file is ``needs_review``.

    Returns:
        The state record of each model, and the flattened metadata of each
        model whose metadata could be read.
    """
    records = []
    all_fields = []
    for index, members in model_files.items():
        record = {
            "index": index,
            "document_id": None,
            "meta_member": None,
            "status": licence.NEEDS_REVIEW,
            "reason": None,
            "rule": None,
            "fields": {},
            "attribution": {},
        }
        records.append(record)
        if len(members) != 1:
            record["reason"] = f"{len(members)} metadata files"
            continue
        member = members[0]
        record["meta_member"] = member
        try:
            _, record["document_id"] = meta.parse_meta_name(member)
            fields = meta.load_meta(meta_dir / member)
        except (ValueError, yaml.YAMLError, OSError) as error:
            record["reason"] = f"unreadable metadata: {error}"
            continue
        all_fields.append(fields)
        decision = licence.evaluate(policy, fields)
        record.update(
            status=decision.status,
            reason=decision.reason,
            rule=decision.rule,
            fields=decision.fields,
            attribution=licence.attribution(policy, fields),
        )
    return records, all_fields


def _remove_if_empty(directory: Path) -> None:
    """Delete a directory if it exists and is empty."""
    try:
        directory.rmdir()
    except OSError:
        pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
