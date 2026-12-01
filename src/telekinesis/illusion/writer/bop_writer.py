"""Low-level helpers for writing render results in the BOP dataset format.

The BOP format stores per-chunk directories with RGB images, 16-bit depth
PNGs, binary instance masks, ground-truth pose annotations
(``scene_gt.json``), and camera parameters (``scene_camera.json``).

See https://bop.felk.cvut.cz/datasets/ for the format specification.
"""

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Union

import cv2
import numpy as np
from scipy import spatial

# Maps annotation_unit names to the scale factor applied to metres.
ANNOTATION_SCALES: Dict[str, float] = {
    "m": 1.0,
    "dm": 10.0,
    "cm": 100.0,
    "mm": 1000.0,
}


# ------------------------------------------------------------------
# Coordinate conversion
# ------------------------------------------------------------------

def _blender_cam_to_opencv(cam_matrix_world: np.ndarray) -> np.ndarray:
    """Convert a Blender camera-to-world matrix to the OpenCV convention.

    Blender cameras look down their local **-Z** with **+Y** up.
    OpenCV / BOP cameras look down **+Z** with **+Y** down.
    The conversion negates the camera-local Y and Z axes::

        H_c2w_opencv = H_c2w_blender @ diag(1, -1, -1, 1)

    The world-frame axes are unchanged, so object ``matrix_world`` values
    can be used directly when computing ``cam_H_m2c``.
    """
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.asarray(cam_matrix_world, dtype=np.float64) @ flip


# ------------------------------------------------------------------
# Per-frame annotation builders
# ------------------------------------------------------------------

def compute_scene_gt_entry(
    cam_matrix_world: np.ndarray,
    obj_matrix_world: np.ndarray,
    category_id: int,
    annotation_scale: float,
) -> Dict[str, Any]:
    """Build one ``scene_gt.json`` entry for a single object.

    Returns a dict with ``cam_R_m2c`` (9 floats, row-major 3x3),
    ``cam_t_m2c`` (3 floats) and ``obj_id``.
    """
    H_c2w = _blender_cam_to_opencv(cam_matrix_world)
    H_m2w = np.asarray(obj_matrix_world, dtype=np.float64)

    H_m2c = np.linalg.inv(H_c2w) @ H_m2w

    R_m2c = H_m2c[:3, :3]
    t_m2c = H_m2c[:3, 3] * annotation_scale

    return {
        "cam_R_m2c": R_m2c.flatten().tolist(),
        "cam_t_m2c": t_m2c.tolist(),
        "obj_id": int(category_id),
    }


def compute_scene_gt_info_entry(
    mask: np.ndarray,
    mask_visib: np.ndarray,
    depth: np.ndarray,
) -> Dict[str, Any]:
    """Build one ``scene_gt_info.json`` entry from full and visible masks.

    Args:
        mask: Binary mask of the full object silhouette.
        mask_visib: Binary mask of the visible part of the object.
        depth: Depth image of the frame; pixels with depth greater than 0
            have a valid depth.

    Returns:
        A dict with ``bbox_obj`` and ``bbox_visib`` (``[x, y, w, h]`` of the
        full and visible mask, ``[0, 0, 0, 0]`` for an empty mask),
        ``px_count_all`` (full-mask pixels), ``px_count_valid`` (full-mask
        pixels with valid depth), ``px_count_visib`` (visible pixels) and
        ``visib_fract`` (``px_count_visib / px_count_all``, 0 for an empty
        mask).
    """
    px_all = int(mask.sum())
    px_visib = int(mask_visib.sum())
    visib_fract = float(px_visib / px_all) if px_all > 0 else 0.0

    bboxes = []
    for binary_mask in (mask, mask_visib):
        ys, xs = np.where(binary_mask)
        if len(xs) > 0:
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            bboxes.append([x_min, y_min, x_max - x_min + 1, y_max - y_min + 1])
        else:
            bboxes.append([0, 0, 0, 0])

    return {
        "bbox_obj": bboxes[0],
        "bbox_visib": bboxes[1],
        "px_count_all": px_all,
        "px_count_valid": int(np.logical_and(mask, depth > 0).sum()),
        "px_count_visib": px_visib,
        "visib_fract": visib_fract,
    }


def compute_scene_camera_entry(
    camera_K: np.ndarray,
    cam_matrix_world: np.ndarray,
    depth_scale: float,
    annotation_scale: float,
    save_world2cam: bool,
) -> Dict[str, Any]:
    """Build one ``scene_camera.json`` entry for a frame."""
    K = np.asarray(camera_K, dtype=np.float64)
    entry: Dict[str, Any] = {
        "cam_K": K.flatten().tolist(),
        "depth_scale": depth_scale,
    }
    if save_world2cam:
        H_c2w = _blender_cam_to_opencv(cam_matrix_world)
        H_w2c = np.linalg.inv(H_c2w)
        entry["cam_R_w2c"] = H_w2c[:3, :3].flatten().tolist()
        entry["cam_t_w2c"] = (H_w2c[:3, 3] * annotation_scale).tolist()
    return entry


# ------------------------------------------------------------------
# Image / mask I/O
# ------------------------------------------------------------------

def save_depth_uint16(path: str, depth_metres: np.ndarray, depth_scale: float) -> None:
    """Save a depth image as a 16-bit PNG.

    ``depth_metres`` is the per-pixel depth in **metres** produced by
    Blender.  The image is converted to millimetres, divided by
    ``depth_scale`` and stored as ``uint16``.
    """
    depth_mm = 1000.0 * np.asarray(depth_metres, dtype=np.float64)
    depth_scaled = depth_mm / float(depth_scale)
    depth_scaled = np.clip(depth_scaled, 0, 65535)
    depth_uint16 = np.round(depth_scaled).astype(np.uint16)
    cv2.imwrite(path, depth_uint16)


def save_mask(path: str, binary_mask: np.ndarray) -> None:
    """Save a binary mask as a grayscale 8-bit PNG (0 or 255)."""
    cv2.imwrite(path, (binary_mask.astype(np.uint8) * 255))


def save_rgb(
    path: str,
    color_rgb: np.ndarray,
    color_file_format: str,
    jpg_quality: int,
) -> None:
    """Save an RGB image as PNG or JPEG (OpenCV expects BGR)."""
    color_bgr = color_rgb[..., :3][..., ::-1].copy()
    if color_file_format == "JPEG":
        cv2.imwrite(path, color_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality])
    else:
        cv2.imwrite(path, color_bgr)


# ------------------------------------------------------------------
# JSON I/O (BOP convention: integer keys, sorted, 2-space indent)
# ------------------------------------------------------------------

def save_bop_json(path: str, content: Any) -> None:
    """Write a JSON file in the BOP toolkit style.

    Dict entries are written one per line with integer keys in ascending
    order, so that frame-indexed files (``scene_gt.json``,
    ``scene_camera.json``) are human-readable. List elements, such as test
    targets, are also written one per line.
    """
    with open(path, "w", encoding="utf-8") as fh:
        if isinstance(content, dict):
            fh.write("{\n")
            items = sorted(
                content.items(),
                key=lambda kv: (isinstance(kv[0], str), kv[0]),
            )
            for idx, (key, value) in enumerate(items):
                trailing = "," if idx < len(items) - 1 else ""
                fh.write(
                    f'  "{key}": {json.dumps(value, sort_keys=True)}{trailing}\n'
                )
            fh.write("}\n")
        elif isinstance(content, list):
            fh.write("[\n")
            for idx, value in enumerate(content):
                trailing = "," if idx < len(content) - 1 else ""
                fh.write(f"  {json.dumps(value, sort_keys=True)}{trailing}\n")
            fh.write("]\n")
        else:
            json.dump(content, fh, sort_keys=True, indent=2)
            fh.write("\n")


def load_bop_json(
    path: str, keys_to_int: bool = False
) -> Union[Dict, List]:
    """Load a BOP JSON file, optionally converting string keys to ints."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if keys_to_int and isinstance(data, dict):
        data = {int(k): v for k, v in data.items()}
    return data


def write_camera_json(
    path: str,
    camera_K: np.ndarray,
    depth_scale: float,
    width: int,
    height: int,
) -> None:
    """Write the top-level ``camera.json`` with global intrinsics."""
    K = np.asarray(camera_K, dtype=np.float64)
    camera = {
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "depth_scale": depth_scale,
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "height": height,
        "width": width,
    }
    save_bop_json(path, camera)


# ------------------------------------------------------------------
# Object models
# ------------------------------------------------------------------

def write_models(
    models_dir: str | os.PathLike,
    meshes: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[int, Dict[str, float]]:
    """Write BOP object models and ``models_info.json`` to ``models_dir``.

    Each model is written as ``obj_{obj_id:06d}.ply`` in ASCII PLY format
    with vertex normals and triangle faces, as read by the BOP toolkit.
    ``models_info.json`` holds the 3D bounding box (``min_x``, ``min_y``,
    ``min_z``, ``size_x``, ``size_y``, ``size_z``) and the ``diameter``,
    the largest distance between any two vertices, of every model. All
    values are in the unit of the given vertices.

    Args:
        models_dir: Directory the models are written to. It is created if
            it does not exist; existing files with the same names are
            replaced.
        meshes: Vertices (N x 3), vertex normals (N x 3) and triangle
            vertex indices (M x 3) of each model, keyed by object ID. The
            vertices are in the model frame that the poses in
            ``scene_gt.json`` refer to.

    Returns:
        The written ``models_info.json`` content, keyed by object ID.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    models_info: Dict[int, Dict[str, float]] = {}
    for obj_id, (vertices, normals, faces) in sorted(meshes.items()):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        with open(
            models_dir / f"obj_{obj_id:06d}.ply", "w", encoding="utf-8"
        ) as fh:
            fh.write(
                "ply\nformat ascii 1.0\n"
                f"element vertex {len(vertices)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float nx\nproperty float ny\nproperty float nz\n"
                f"element face {len(faces)}\n"
                "property list uchar int vertex_indices\n"
                "end_header\n"
            )
            np.savetxt(fh, np.hstack([vertices, normals]), fmt="%.6f")
            np.savetxt(
                fh,
                np.hstack([np.full((len(faces), 1), 3), faces]),
                fmt="%d",
            )

        # The farthest pair of vertices lies on the convex hull, which has
        # far fewer vertices than the mesh. A flat mesh has no hull, so all
        # of its vertices are compared.
        try:
            candidates = vertices[spatial.ConvexHull(vertices).vertices]
        except spatial.QhullError:
            candidates = vertices
        diameter = max(
            spatial.distance.cdist(chunk, candidates).max()
            for chunk in np.array_split(
                candidates, math.ceil(len(candidates) / 1000)
            )
        )
        bb_min = vertices.min(axis=0)
        bb_size = vertices.max(axis=0) - bb_min
        models_info[obj_id] = {
            "diameter": float(diameter),
            "min_x": float(bb_min[0]),
            "min_y": float(bb_min[1]),
            "min_z": float(bb_min[2]),
            "size_x": float(bb_size[0]),
            "size_y": float(bb_size[1]),
            "size_z": float(bb_size[2]),
        }
    save_bop_json(str(models_dir / "models_info.json"), models_info)
    return models_info
