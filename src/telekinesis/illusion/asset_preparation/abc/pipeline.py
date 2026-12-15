"""Download the archives of one ABC chunk and run the ``meta`` step on it.

``download_chunk`` downloads and verifies the chunk's meta, step and obj
archives. The steps only read these verified archives and never download.

The ``meta`` step summarises every field of the chunk's metadata and decides
the licence status of each model. It writes ``report_meta.md`` and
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
from tqdm import tqdm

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
    def archives_dir(self) -> Path:
        """Downloaded and verified archives."""
        return self.root / "archives"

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

    def verified_archive_path(self, archive: sources.ArchiveFile) -> Path:
        """Return the path of a downloaded and verified archive of the chunk.

        Raises:
            FileNotFoundError: If the archive is missing or not verified.
        """
        path = self.archives_dir / archive.filename
        if not download.is_verified(path, archive):
            raise FileNotFoundError(
                f"'{path}' is missing or unverified; run 'download --chunk "
                f"{self.chunk}' with the same root first."
            )
        return path


def download_chunk(
    paths: ChunkPaths,
    config: PipelineConfig,
    client: httpx.Client,
    dry_run: bool = False,
) -> None:
    """Download and verify the meta, step and obj archives of a chunk.

    Archives that are already verified are not downloaded again. The download
    lists and checksums are cached in the lists directory.

    Args:
        paths: Directories of the chunk.
        config: Pipeline settings.
        client: HTTP client.
        dry_run: Only log the archives to download and their size; download
            only the list files.

    Raises:
        download.InsufficientDiskSpaceError: If the disk is too full.
        download.DownloadError: If an archive cannot be downloaded.
    """
    archives = [
        archive
        for fmt in ("meta", "step", "obj")
        for archive in sources.load_archives(
            fmt, [paths.chunk], paths.lists_dir, client
        )
    ]
    missing = [
        archive
        for archive in archives
        if not download.is_verified(
            paths.archives_dir / archive.filename, archive
        )
    ]
    missing_bytes = sum(archive.size for archive in missing)
    if dry_run:
        logger.info(
            f"[dry run] download {[archive.filename for archive in missing]} "
            f"({missing_bytes / 1e9:.2f} GB) into '{paths.archives_dir}'."
        )
        return
    download.ensure_disk_space(
        paths.root, missing_bytes, int(config.reserve_gb * 1e9)
    )
    download.download_archives(
        archives,
        paths.archives_dir,
        client,
        workers=config.download_workers,
        retries=config.retries,
        backoff_seconds=config.backoff_seconds,
    )
    logger.info(
        f"Chunk {paths.chunk:04d}: archives verified in "
        f"'{paths.archives_dir}'."
    )


def run_meta_step(
    paths: ChunkPaths,
    config: PipelineConfig,
    policy_path: Path,
    client: httpx.Client,
) -> dict[str, int]:
    """Inspect a chunk's metadata and apply the licence policy.

    Args:
        paths: Directories of the chunk.
        config: Pipeline settings.
        policy_path: Licence policy YAML file.
        client: HTTP client; it downloads the list files if they are not
            cached yet.

    Returns:
        The number of models per licence status.

    Raises:
        ValueError: If the policy is invalid.
        FileNotFoundError: If the chunk's meta archive is not downloaded.
        download.InsufficientDiskSpaceError: If the disk is too full to
            extract the metadata.
    """
    policy = licence.load_policy(policy_path)
    (archive,) = sources.load_archives(
        "meta", [paths.chunk], paths.lists_dir, client
    )
    archive_path = paths.verified_archive_path(archive)
    meta_dir = paths.extracted_dir / "meta"
    download.ensure_disk_space(
        paths.root,
        archive.size * config.extract_factor.get("meta", 60.0),
        int(config.reserve_gb * 1e9),
    )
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
    for index, members in tqdm(
        model_files.items(), desc="Licence decisions", unit="model"
    ):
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
