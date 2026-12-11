"""Clean, measure and check the obj mesh of an ABC model.

All measurements are in metres. ABC obj files are in millimetres whatever unit
the model's STEP file declares, so the caller passes the obj scale.
"""

import dataclasses
import io
from typing import Any

import numpy as np
import trimesh

PASSED = "passed"
REJECTED = "rejected"


@dataclasses.dataclass(frozen=True)
class MeshLimits:
    """Thresholds that reject a mesh.

    Attributes:
        min_faces: Fewest triangles after cleaning.
        max_faces: Most face lines in the obj file, counted before loading.
        max_bodies: Most connected bodies.
        flat_ratio: Smallest allowed ratio of the shortest to the longest
            principal extent; a flatter mesh is rejected as flat.
    """

    min_faces: int = 4
    max_faces: int = 500_000
    max_bodies: int = 5
    flat_ratio: float = 0.01


def check_mesh(
    data: bytes, scale_to_m: float, limits: MeshLimits
) -> dict[str, Any]:
    """Load an obj mesh, clean it, measure it and decide whether it passes.

    Cleaning merges duplicate vertices and removes degenerate and duplicate
    triangles and unused vertices.

    Args:
        data: Content of the obj file.
        scale_to_m: Size of one obj unit in metres.
        limits: Rejection thresholds.

    Returns:
        A record with ``quality`` (``passed`` or ``rejected``), ``reason``
        (``None`` if passed) and the measurements: ``faces``, ``vertices``,
        ``bodies``, ``watertight``, ``size_m`` (principal extents, largest
        first), ``area_m2``, and if watertight ``volume_m3`` and
        ``inertia`` (principal moments at unit density, smallest first);
        otherwise those two are ``None``.
    """
    file_faces = data.count(b"\nf ") + data.startswith(b"f ")
    if file_faces > limits.max_faces:
        # Checked before loading: huge meshes are slow and memory hungry.
        return {**_rejected("too_many_faces"), "file_faces": file_faces}
    try:
        mesh = trimesh.load(
            file_obj=io.BytesIO(data),
            file_type="obj",
            force="mesh",
            process=False,
        )
    except Exception as error:  # noqa: BLE001 - any loader failure rejects.
        return _rejected(f"load_failed: {type(error).__name__}: {error}")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        return _rejected("empty")

    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        return _rejected("empty")
    mesh.apply_scale(scale_to_m)

    watertight = bool(mesh.is_watertight)
    record: dict[str, Any] = {
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "bodies": int(mesh.body_count),
        "watertight": watertight,
        "size_m": principal_extents(mesh.vertices),
        "area_m2": float(mesh.area),
        "volume_m3": abs(float(mesh.volume)) if watertight else None,
        "inertia": (
            sorted(
                float(value)
                for value in np.abs(mesh.principal_inertia_components)
            )
            if watertight
            else None
        ),
    }
    size = record["size_m"]
    if record["faces"] < limits.min_faces:
        reason = "too_few_faces"
    elif record["bodies"] > limits.max_bodies:
        reason = "too_many_bodies"
    elif size[0] <= 0 or size[2] / size[0] < limits.flat_ratio:
        reason = "flat"
    else:
        reason = None
    record["quality"] = PASSED if reason is None else REJECTED
    record["reason"] = reason
    return record


def principal_extents(vertices: np.ndarray) -> list[float]:
    """Return the extents of points along their principal axes.

    The extents do not change when the points are moved or rotated.

    Args:
        vertices: Points, shape ``(n, 3)``.

    Returns:
        The three extents, largest first.
    """
    centred = vertices - vertices.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(centred.T))
    projected = centred @ axes
    extents = projected.max(axis=0) - projected.min(axis=0)
    return sorted((float(value) for value in extents), reverse=True)


def _rejected(reason: str) -> dict[str, Any]:
    return {"quality": REJECTED, "reason": reason}
