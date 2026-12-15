# The bpy imports must follow isolate_user_extensions(); see blender_env.py.
# ruff: noqa: E402
"""Normalize downloaded models for data generation.

Each model must hold exactly one mesh object. It is centered on the XY origin
with its bottom at z = 0, optionally scaled to a target size, and written as a
GLB file. This gives every prepared model the same frame; models in arbitrary
units can be scaled to a known size. Models with several
mesh objects are skipped, since the data generation does not support them.
"""

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from telekinesis.illusion.utils.blender_env import isolate_user_extensions

# Must run before bpy is imported. See blender_env.py for why.
isolate_user_extensions()

# pylint: disable=wrong-import-order
import bpy
from mathutils import Matrix

from telekinesis.illusion.blender import initialization
from telekinesis.illusion.blender.loaders.object_loader import load_obj

# Models whose largest dimension is below this many file units are degenerate.
_MIN_EXTENT = 1e-9


@dataclasses.dataclass(frozen=True)
class PreparedModel:
    """A normalized model file.

    Attributes:
        path: The written GLB file.
        face_count: Number of faces of the mesh.
        dimensions: Size of the axis-aligned bounding box along X, Y and Z
            in meters.
    """

    path: Path
    face_count: int
    dimensions: tuple[float, float, float]


def prepare_model(
    model_path: str | Path,
    output_path: str | Path,
    target_size: float | None,
    import_options: Mapping[str, Any] | None = None,
) -> PreparedModel | None:
    """Normalize a model file and write it as a GLB file.

    The Blender scene is reset before the model is imported. Animations,
    armatures, empties and other non-mesh objects are dropped; materials are
    kept.

    Args:
        model_path: The model file, in any format supported by ``load_obj``.
        output_path: The GLB file to write. Missing parent directories are
            created.
        target_size: Largest bounding box dimension of the result in meters.
            ``None`` keeps the size of the file, read as meters.
        import_options: Keyword arguments of the Blender importer of the
            file format, e.g. ``{"forward_axis": "Y", "up_axis": "Z"}`` for
            an OBJ file whose up axis is Z. ``None`` uses the importer
            defaults.

    Returns:
        The prepared model, or ``None`` if the file holds no mesh, several
        mesh objects or only a degenerate mesh.

    Raises:
        ValueError: If target_size is not positive.
    """
    if target_size is not None and target_size <= 0:
        raise ValueError(f"target_size: must be positive, got {target_size}.")
    initialization.clean_up()
    imported = [
        mesh.blender_obj
        for mesh in load_obj(str(model_path), **(import_options or {}))
    ]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        logger.warning(f"Skipping '{model_path}': it holds no mesh.")
        return None
    if len(meshes) > 1:
        logger.warning(
            f"Skipping '{model_path}': it holds {len(meshes)} mesh objects, "
            "and only single-mesh models are supported."
        )
        return None

    model = meshes[0]
    bpy.context.view_layer.update()
    _bake_world_transform(model)
    for obj in imported:
        if obj is not model:
            bpy.data.objects.remove(obj, do_unlink=True)

    mesh = model.data
    vertices = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", vertices)
    vertices = vertices.reshape(-1, 3)
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    extent = float((upper - lower).max()) if len(vertices) else 0.0
    if extent < _MIN_EXTENT:
        logger.warning(f"Skipping '{model_path}': its mesh is degenerate.")
        return None

    scale = 1.0 if target_size is None else target_size / extent
    center = (lower + upper) / 2
    offset = (-center[0] * scale, -center[1] * scale, -lower[2] * scale)
    mesh.transform(Matrix.Translation(offset) @ Matrix.Scale(scale, 4))
    mesh.update()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _export_glb(model, output_path)
    return PreparedModel(
        path=output_path,
        face_count=len(mesh.polygons),
        dimensions=tuple(float(value) for value in (upper - lower) * scale),
    )


def _bake_world_transform(obj: bpy.types.Object) -> None:
    """Move an object's world transform into its mesh data.

    The object ends up without parent at the identity transform, and keeps
    its world-space shape. Mesh data shared with other objects is copied
    first, so the other objects are unaffected.
    """
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    obj.data.transform(obj.matrix_world, shape_keys=True)
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)


def _export_glb(obj: bpy.types.Object, output_path: Path) -> None:
    """Export a single object without animations as a GLB file."""
    # Refresh the view layer, which still lists the removed objects.
    bpy.context.view_layer.update()
    for other in bpy.context.scene.objects:
        other.select_set(other == obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(output_path),
        export_format="GLB",
        use_selection=True,
        export_animations=False,
    )
