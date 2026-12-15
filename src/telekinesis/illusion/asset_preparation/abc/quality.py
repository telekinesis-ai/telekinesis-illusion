"""The ``quality`` step: read STEP features and check the obj mesh of each model.

Only models whose licence status is listed in ``licence.process_statuses``
are processed. Each archive is decompressed once, in memory, and its files
are handed to worker processes. Finished models are appended to progress
files, so an interrupted run resumes where it stopped.

Result of each processed model:

- ``rejected`` with a reason: no STEP file, unknown STEP units, an unreadable
  STEP file, or a failed mesh check.
- ``unchecked``: the STEP file is fine but the model has no obj file.
- ``passed``: the STEP file is fine and the mesh passed its checks.
"""

import collections
import concurrent.futures
import os
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from tqdm import tqdm

from telekinesis.illusion.asset_preparation.abc import (
    extract,
    mesh_quality,
    report,
    sources,
    state,
    step_features,
)
from telekinesis.illusion.asset_preparation.abc.pipeline import (
    ChunkPaths,
    PipelineConfig,
)

UNCHECKED = "unchecked"
# Most queued tasks per worker process.
_QUEUE_PER_WORKER = 4


def run_quality_step(
    paths: ChunkPaths,
    config: PipelineConfig,
    client: httpx.Client,
    workers: int | None = None,
) -> dict[str, int]:
    """Check the models of a chunk that the licence step selected.

    Args:
        paths: Directories of the chunk.
        config: Pipeline settings.
        client: HTTP client; it downloads the list files if they are not
            cached yet.
        workers: Worker processes; ``None`` uses the config value.

    Returns:
        The number of models per quality result.

    Raises:
        FileNotFoundError: If the ``meta`` step has not run, or the chunk's
            step or obj archive is not downloaded.
    """
    if not paths.licence_state.exists():
        raise FileNotFoundError(
            f"'{paths.licence_state}' is missing; run the 'meta' step first."
        )
    licences = {
        record["index"]: record
        for record in state.read_jsonl(paths.licence_state)
        if record["status"] in config.process_statuses
    }
    archives = {
        fmt: archive
        for fmt in ("step", "obj")
        for archive in sources.load_archives(
            fmt, [paths.chunk], paths.lists_dir, client
        )
    }
    step_path = paths.verified_archive_path(archives["step"])
    obj_path = paths.verified_archive_path(archives["obj"])
    logger.info(f"Listing '{step_path.name}' and '{obj_path.name}'.")
    step_members = _single_members(extract.list_model_files(step_path))
    obj_members = _single_members(extract.list_model_files(obj_path))
    workers = workers if workers is not None else config.quality_workers
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    max_in_flight = int(config.max_in_flight_mb * 1e6)

    steps = _process_archive(
        step_path,
        {
            index: step_members[index]
            for index in licences
            if index in step_members
        },
        paths.step_progress,
        lambda index: (step_features.read_step, ()),
        workers,
        max_in_flight,
    )
    to_mesh = {
        index: obj_members[index]
        for index in licences
        if index in obj_members and _step_usable(steps.get(index))
    }
    meshes = _process_archive(
        obj_path,
        to_mesh,
        paths.mesh_progress,
        lambda index: (
            mesh_quality.check_mesh,
            (config.obj_scale_to_m, config.mesh_limits),
        ),
        workers,
        max_in_flight,
    )

    records = [
        _quality_record(
            licences[index],
            step_members.get(index),
            obj_members.get(index),
            steps.get(index),
            meshes.get(index),
            config.obj_scale_to_m,
        )
        for index in sorted(licences)
    ]
    state.write_jsonl(paths.quality_state, records)
    counts = collections.Counter(record["quality"] for record in records)
    report.write_quality_report(
        paths.quality_report,
        chunk=paths.chunk,
        archives=archives,
        process_statuses=config.process_statuses,
        limits=config.mesh_limits,
        records=records,
    )
    logger.info(
        f"Chunk {paths.chunk:04d}: {dict(sorted(counts.items()))}; report "
        f"'{paths.quality_report}'."
    )
    return dict(counts)


def _single_members(model_files: Mapping[str, list[str]]) -> dict[str, str]:
    """Keep the models with exactly one file in an archive."""
    return {
        index: members[0]
        for index, members in model_files.items()
        if len(members) == 1
    }


def _process_archive(
    archive_path: Path,
    members: Mapping[str, str],
    progress_path: Path,
    task: Callable[[str], tuple[Callable[..., dict[str, Any]], tuple]],
    workers: int,
    max_in_flight: int,
) -> dict[str, dict[str, Any]]:
    """Run a task on archive members in worker processes, with resume.

    Args:
        archive_path: The archive.
        members: Member path of each model index to process.
        progress_path: Progress file; models already in it are skipped.
        task: Returns the worker function and its extra arguments for a
            model index; the function is called with the member content
            first.
        workers: Worker processes.
        max_in_flight: Most bytes of content queued for the workers.

    Returns:
        The result record of each processed model, including earlier runs.
    """
    done = state.read_progress(progress_path, "index")
    todo = {
        member: index for index, member in members.items() if index not in done
    }
    logger.info(
        f"'{archive_path.name}': {len(members) - len(todo):,} models done "
        f"earlier, {len(todo):,} to process with {workers} workers."
    )
    if not todo:
        return {index: done[index] for index in members if index in done}

    pending: dict[concurrent.futures.Future, tuple[str, int]] = {}
    in_flight = 0
    lock = threading.Lock()

    with (
        state.open_progress(progress_path) as progress,
        concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool,
        tqdm(
            total=len(members),
            initial=len(members) - len(todo),
            desc=archive_path.name,
            unit="model",
        ) as bar,
    ):

        def collect(block: bool) -> None:
            """Record finished tasks; if ``block``, wait for at least one."""
            nonlocal in_flight
            finished = [future for future in pending if future.done()]
            if block and not finished:
                finished, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
            for future in finished:
                index, size = pending.pop(future)
                in_flight -= size
                try:
                    result = future.result()
                except Exception as error:  # noqa: BLE001 - record and go on.
                    result = {"error": f"{type(error).__name__}: {error}"}
                record = {"index": index, **result}
                done[index] = record
                state.append_jsonl(progress, record)
                bar.update()

        def handle(member: str, data: bytes) -> None:
            nonlocal in_flight
            index = todo[member]
            function, arguments = task(index)
            with lock:
                collect(block=False)
                # Bound the queue by bytes and by count, so results are
                # recorded soon after they finish.
                while pending and (
                    in_flight + len(data) > max_in_flight
                    or len(pending) >= _QUEUE_PER_WORKER * workers
                ):
                    collect(block=True)
                future = pool.submit(function, data, *arguments)
                pending[future] = (index, len(data))
                in_flight += len(data)

        extract.stream_members(archive_path, list(todo), handle)
        while pending:
            collect(block=True)
    return {index: done[index] for index in members if index in done}


def _step_usable(step: Mapping[str, Any] | None) -> bool:
    """Return whether a STEP result has known units and at least one face."""
    return (
        step is not None
        and "error" not in step
        and step["scale_to_m"] is not None
        and step["topology"]["ADVANCED_FACE"] > 0
    )


def _quality_record(
    licence_record: Mapping[str, Any],
    step_member: str | None,
    obj_member: str | None,
    step: Mapping[str, Any] | None,
    mesh: Mapping[str, Any] | None,
    obj_scale_to_m: float,
) -> dict[str, Any]:
    """Combine a model's licence, STEP and mesh results into one record."""
    record: dict[str, Any] = {
        "index": licence_record["index"],
        "document_id": licence_record["document_id"],
        "licence": {
            "status": licence_record["status"],
            "rule": licence_record["rule"],
        },
        "attribution": licence_record["attribution"],
        "step": step_member,
        "obj": obj_member,
        "obj_available": obj_member is not None,
    }
    if step_member is None:
        return {**record, "quality": mesh_quality.REJECTED, "reason": "no_step"}
    if step is None or "error" in step:
        reason = "step_failed" if step else "step_not_read"
        return {**record, "quality": mesh_quality.REJECTED, "reason": reason}
    record.update(
        step_units=step["units"],
        step_scale_to_m=step["scale_to_m"],
        step_sha256=step["sha256"],
        topology=step["topology"],
        surfaces=step["surfaces"],
    )
    if step["scale_to_m"] is None:
        return {
            **record,
            "quality": mesh_quality.REJECTED,
            "reason": "units_unknown",
        }
    if not step["topology"]["ADVANCED_FACE"]:
        return {
            **record,
            "quality": mesh_quality.REJECTED,
            "reason": "step_no_faces",
        }
    if obj_member is None:
        return {**record, "quality": UNCHECKED, "reason": None}
    if mesh is None:
        return {
            **record,
            "quality": mesh_quality.REJECTED,
            "reason": "obj_not_read",
        }
    if "error" in mesh:
        return {
            **record,
            "quality": mesh_quality.REJECTED,
            "reason": f"check_failed: {mesh['error']}",
        }
    measurements = {key: value for key, value in mesh.items() if key != "index"}
    return {**record, "obj_scale_to_m": obj_scale_to_m, **measurements}
