"""
Defines the Writer class that is responsible for writing scenes into the desired
annotation format.
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, List, Any, Optional
from datetime import datetime

import numpy as np
from uuid import uuid4
from loguru import logger

from telekinesis.illusion.blender.labels import LabelIdMapping

from telekinesis.illusion.writer.coco_writer import write_coco_annotations
from telekinesis.illusion.writer.bop_writer import (
    ANNOTATION_SCALES,
    compute_scene_camera_entry,
    compute_scene_gt_entry,
    compute_scene_gt_info_entry,
    load_bop_json,
    save_bop_json,
    save_depth_uint16,
    save_mask,
    save_rgb,
    write_camera_json,
)
from telekinesis.illusion.types.render_result import RenderResult


class Writer(ABC):
    """
    Abstract class for writers.
    """

    def __init__(
        self,
        create_output_dir_on_init: bool = True,
        output_dir: str = None,
    ) -> None:
        self._create_output_dir_on_init = create_output_dir_on_init
        self._output_dir = self._validate_or_create_output_dir(output_dir)

        # Track whether anything is written into the output directory
        self._has_written_output = False
        # atexit.register(self._cleanup_if_empty)

    def _validate_or_create_output_dir(
        self,
        output_dir: str = None,
    ) -> Path:
        """
        Validates the provided output directory or creates if none is provided.

        Args:
            output_dir: str
                Output directory for writing generated images and annotations.
                If none is provided, the output is written in the directory
                Path.cwd() / "output" / f"synthetic_data_{timestamp}_{uuid4().hex[:8]}".
        Returns:
            Returns the output directory as a pathlib.Path() object.

        Raises:
            FileNotFoundError:
                - If output_dir does not exists.
            NotADirectoryError:
                - If provided output_directory is not a directory.
        """
        if output_dir is None:
            if self._create_output_dir_on_init:
                # Create default output diretory below the current working
                # directory. Where output is written is deliberately unrelated
                # to where assets are read from.
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = (
                    Path.cwd()
                    / "output"
                    / f"synthetic_data_{timestamp}_{uuid4().hex[:8]}"
                )

                if path.exists():
                    logger.info(f"Using existing output directory {path}.")
                else:
                    path.mkdir(parents=True, exist_ok=True)
                    logger.info(f"Created output directory {path}.")

                return path
            return None

        path = Path(output_dir)

        if path.exists():
            if path.is_dir():
                logger.info(
                    f"Set output directory to the exisiting path {path}"
                )
                return path
            raise NotADirectoryError(
                f"Provided path {path} is not a directory."
            )
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created output directory at {path}")
        return path

    def _cleanup_if_empty(self) -> str:
        """
        Clean up function called automatically at exit, if nothing was wirtten
        to the output directory.
        """
        path = self._output_dir

        if not self._has_written_output:
            if path.exists() and path.is_dir() and not any(path.iterdir()):
                path.rmdir()
                logger.info(f"Removed empty output directory '{path}'.")
            else:
                logger.info(f"Output directory not removed '{path}'.")

    def set_output_dir(self, output_dir: str | Path) -> None:
        """
        Set (or switch) the output directory for subsequent writes.

        Creates the directory if it does not already exist.
        """
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self._output_dir = path
        self._has_written_output = False
        logger.info(f"Writer output directory set to {path}.")

    def get_output_dir(self) -> str:
        """
        Get the output directory of the writer.
        """
        return str(self._output_dir)

    def get_segmentation_output_config(self) -> Dict[str, Any]:
        """Describe the Blender segmentation pass required by the writer."""
        return {
            "map_by": ["category_id", "instance", "name"],
            "default_values": {"category_id": 0},
        }

    @abstractmethod
    def write(
        self,
        result: RenderResult,
    ) -> int:
        pass


class CocoWriter(Writer):
    """
    Class for writing into the COCO format
    """

    def __init__(
        self,
        create_output_dir_on_init: bool = True,
        output_dir: str = None,
        info: Optional[Dict] = None,
        licenses: Optional[List] = None,
        supercategory_map: Optional[Dict] = None,
        compose_parent_masks: bool = False,
        include_camera_metadata: bool = False,
        color_file_format: str = "JPEG",
        jpg_quality: int = 90,
        color_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        metadata_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        """Add info, licenses and supercategory info from the config if present
        
        ``color_transform`` maps each rendered RGB image to the image that is
        written, such as a camera sensor simulation. It must not move pixels,
        because the annotations come from the unchanged instance maps.
        ``metadata_provider`` is called once per write; its result is stored
        on every image of that batch (e.g. sampled scene parameters).
        """
        super().__init__(create_output_dir_on_init, output_dir)
        if not isinstance(color_file_format, str):
            raise TypeError(
                "color_file_format must be 'PNG', 'JPG', or 'JPEG'."
            )
        color_file_format = color_file_format.upper()
        if color_file_format == "JPG":
            color_file_format = "JPEG"
        if color_file_format not in ("PNG", "JPEG"):
            raise ValueError(
                "color_file_format must be 'PNG', 'JPG', or 'JPEG'."
            )
        if isinstance(jpg_quality, bool) or not isinstance(jpg_quality, int):
            raise TypeError("jpg_quality must be an integer from 0 to 100.")
        if not 0 <= jpg_quality <= 100:
            raise ValueError("jpg_quality must be an integer from 0 to 100.")
        self._color_file_format = color_file_format
        self._jpg_quality = jpg_quality
        self._color_transform = color_transform
        self._metadata_provider = metadata_provider
        if info:
            self._info = info
        else:
            self._info = {
                "description": "Synthetic instance-segmentation dataset created with Illusion.",
                "url": "https://github.com/telekinesis-ai",
                "version": "1.0.0",
                "year": 2026,
                "contributor": "Telekinesis AI",
            }

        if licenses:
            self._licenses = licenses
        else:
            self._licenses = [
                {
                    "id": 1,
                    "name": "Attribution-NonCommercial-ShareAlike 4.0 International",
                    "url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                }
            ]

        if supercategory_map:
            self._supercategory_map = supercategory_map
        else:
            self._supercategory_map = {}
        self._compose_parent_masks = compose_parent_masks
        self._include_camera_metadata = include_camera_metadata
        self._next_image_metadata: Dict[str, Any] = {}

    def set_image_metadata(self, metadata: Dict[str, Any]) -> None:
        """Set metadata copied onto each image in the next write call."""
        self._next_image_metadata = dict(metadata)

    def get_segmentation_output_config(self) -> Dict[str, Any]:
        config = super().get_segmentation_output_config()
        if self._compose_parent_masks:
            config["map_by"].append("annotation_parent")
            config["default_values"]["annotation_parent"] = ""
        return config

    def write(
        self,
        result: RenderResult,
    ) -> int:
        data = result.data
        categories = LabelIdMapping.from_dict(
            {name: cid for cid, name in result.categories.items()}
        )
        required_keys = {
            "instance_segmaps",
            "instance_attribute_maps",
            "colors",
        }

        missing = required_keys - data.keys()
        if missing:
            raise KeyError(f"Missing required data keys: {missing}")

        if any(len(data[key]) != len(result) for key in required_keys):
            raise ValueError(
                "Render passes and capture metadata must have equal lengths."
            )
        provided = self._metadata_provider() if self._metadata_provider else {}
        image_metadata = []
        for capture in result.captures:
            metadata = {**self._next_image_metadata, **provided}
            if self._include_camera_metadata:
                metadata.update(capture)
            image_metadata.append(metadata)

        colors = data["colors"]
        if self._color_transform is not None:
            colors = []
            for index, color in enumerate(data["colors"]):
                colors.append(self._color_transform(color))
                sampled = getattr(self._color_transform, "last", None)
                if sampled is not None:
                    image_metadata[index].setdefault("illusion", {})
                    image_metadata[index]["illusion"] = {
                        **image_metadata[index]["illusion"], "sensor": sampled
                    }

        write_coco_annotations(
            output_dir=str(self._output_dir),
            instance_segmaps=data["instance_segmaps"],
            instance_attribute_maps=data["instance_attribute_maps"],
            colors=colors,
            color_file_format=self._color_file_format,
            mask_encoding_format="rle",
            supercategory=None,
            supercategory_map=self._supercategory_map,
            info=self._info,
            licenses=self._licenses,
            append_to_existing_output=True,
            jpg_quality=self._jpg_quality,
            label_mapping=categories,
            file_prefix="",
            indent=None,
            compose_parent_masks=self._compose_parent_masks,
            image_metadata=image_metadata,
        )
        self._next_image_metadata = {}

        self._has_written_output = True
        return len(data["colors"])


class BopWriter(Writer):
    """Write render results in the BOP (Benchmark for 6D Object Pose) format.

    Produces the standard BOP directory layout::

        output_dir/
        ├── camera.json
        └── {chunk_id:06d}/
            ├── rgb/{frame_id:06d}.{png|jpg}
            ├── depth/{frame_id:06d}.png          (16-bit uint16)
            ├── mask/{frame_id:06d}_{gt_id:06d}.png
            ├── mask_visib/{frame_id:06d}_{gt_id:06d}.png
            ├── scene_gt.json
            ├── scene_gt_info.json
            └── scene_camera.json

    Object poses (``cam_R_m2c``, ``cam_t_m2c``) are derived from camera and
    object world matrices captured during rendering.  Masks are derived from
    the instance segmentation maps — the full mask equals the visible mask
    because occluded-region re-rendering is not performed.

    ``color_transform`` maps each rendered RGB image to the image that is
    written, such as a camera sensor simulation.  It must not move pixels,
    because the annotations come from the unchanged instance maps.
    """

    def __init__(
        self,
        create_output_dir_on_init: bool = True,
        output_dir: str = None,
        depth_scale: float = 1.0,
        annotation_unit: str = "mm",
        frames_per_chunk: int = 1000,
        save_world2cam: bool = True,
        ignore_dist_thres: float = 100.0,
        color_file_format: str = "PNG",
        jpg_quality: int = 95,
        color_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        super().__init__(create_output_dir_on_init, output_dir)

        if not isinstance(color_file_format, str):
            raise TypeError(
                "color_file_format must be 'PNG', 'JPG', or 'JPEG'."
            )
        color_file_format = color_file_format.upper()
        if color_file_format == "JPG":
            color_file_format = "JPEG"
        if color_file_format not in ("PNG", "JPEG"):
            raise ValueError(
                "color_file_format must be 'PNG', 'JPG', or 'JPEG'."
            )
        if isinstance(jpg_quality, bool) or not isinstance(jpg_quality, int):
            raise TypeError("jpg_quality must be an integer from 0 to 100.")
        if not 0 <= jpg_quality <= 100:
            raise ValueError("jpg_quality must be an integer from 0 to 100.")
        if annotation_unit not in ANNOTATION_SCALES:
            raise ValueError(
                f"annotation_unit must be one of {sorted(ANNOTATION_SCALES)}, "
                f"got {annotation_unit!r}."
            )

        self._depth_scale = float(depth_scale)
        self._annotation_unit = annotation_unit
        self._annotation_scale = ANNOTATION_SCALES[annotation_unit]
        self._frames_per_chunk = frames_per_chunk
        self._save_world2cam = save_world2cam
        self._ignore_dist_thres = float(ignore_dist_thres)
        self._color_file_format = color_file_format
        self._jpg_quality = jpg_quality
        self._color_transform = color_transform

        # Chunk state — reset by set_output_dir / _discover_existing_state.
        self._current_chunk_id: int = 0
        self._current_frame_in_chunk: int = 0
        self._chunk_gt: Dict[int, list] = {}
        self._chunk_gt_info: Dict[int, list] = {}
        self._chunk_camera: Dict[int, dict] = {}
        self._camera_json_written: bool = False

    # ------------------------------------------------------------------
    # Output directory management
    # ------------------------------------------------------------------

    def set_output_dir(self, output_dir: str | Path) -> None:
        """Reset chunk state when switching output directories."""
        super().set_output_dir(output_dir)
        self._discover_existing_state()

    def _discover_existing_state(self) -> None:
        """Scan the output dir for existing BOP chunks to support appending."""
        self._chunk_gt = {}
        self._chunk_gt_info = {}
        self._chunk_camera = {}
        self._current_chunk_id = 0
        self._current_frame_in_chunk = 0
        self._camera_json_written = (
            self._output_dir / "camera.json"
        ).exists()

        if self._output_dir is None:
            return

        # Find existing chunk directories (six-digit names).
        chunk_dirs = sorted(
            d
            for d in self._output_dir.iterdir()
            if d.is_dir() and d.name.isdigit() and len(d.name) == 6
        )
        if not chunk_dirs:
            return

        last_chunk_dir = chunk_dirs[-1]
        last_chunk_id = int(last_chunk_dir.name)
        gt_path = last_chunk_dir / "scene_gt.json"
        if not gt_path.exists():
            self._current_chunk_id = last_chunk_id
            return

        chunk_gt = load_bop_json(str(gt_path), keys_to_int=True)
        last_frame_id = max(chunk_gt.keys())
        next_frame = last_frame_id + 1

        if next_frame % self._frames_per_chunk == 0:
            # Last chunk is full — start a new one.
            self._current_chunk_id = last_chunk_id + 1
            self._current_frame_in_chunk = 0
        else:
            # Append to the last chunk.
            self._current_chunk_id = last_chunk_id
            self._current_frame_in_chunk = next_frame
            self._chunk_gt = chunk_gt
            gt_info_path = last_chunk_dir / "scene_gt_info.json"
            if gt_info_path.exists():
                self._chunk_gt_info = load_bop_json(
                    str(gt_info_path), keys_to_int=True
                )
            cam_path = last_chunk_dir / "scene_camera.json"
            if cam_path.exists():
                self._chunk_camera = load_bop_json(
                    str(cam_path), keys_to_int=True
                )

    # ------------------------------------------------------------------
    # Writer interface
    # ------------------------------------------------------------------

    def write(self, result: RenderResult) -> int:
        """Write one batch of rendered frames in BOP format.

        Requires ``"depth"`` in ``result.data`` in addition to the standard
        segmentation passes.  Each capture in ``result.captures`` must
        contain ``"object_poses"`` with per-object world matrices.
        """
        data = result.data
        required_keys = {
            "instance_segmaps",
            "instance_attribute_maps",
            "colors",
            "depth",
        }
        missing = required_keys - data.keys()
        if missing:
            raise KeyError(
                f"BopWriter requires depth data.  Missing keys: {missing}"
            )

        colors = data["colors"]
        if self._color_transform is not None:
            colors = [self._color_transform(c) for c in colors]

        depths = data["depth"]
        segmaps = data["instance_segmaps"]
        attr_maps = data["instance_attribute_maps"]

        rgb_ext = ".png" if self._color_file_format == "PNG" else ".jpg"
        frames_written = 0

        for color, depth, segmap, attr_map, capture in zip(
            colors, depths, segmaps, attr_maps, result.captures
        ):
            # Write camera.json once (global intrinsics from the first frame).
            if not self._camera_json_written:
                K = np.asarray(capture["camera_K"])
                h, w = segmap.shape[:2]
                write_camera_json(
                    str(self._output_dir / "camera.json"),
                    K, self._depth_scale, w, h,
                )
                self._camera_json_written = True

            # Ensure chunk subdirectories exist.
            chunk_dir = self._output_dir / f"{self._current_chunk_id:06d}"
            for subdir in ("rgb", "depth", "mask", "mask_visib"):
                (chunk_dir / subdir).mkdir(parents=True, exist_ok=True)

            fid = self._current_frame_in_chunk

            # Save RGB image.
            save_rgb(
                str(chunk_dir / "rgb" / f"{fid:06d}{rgb_ext}"),
                color,
                self._color_file_format,
                self._jpg_quality,
            )

            # Save 16-bit depth.
            save_depth_uint16(
                str(chunk_dir / "depth" / f"{fid:06d}.png"),
                depth,
                self._depth_scale,
            )

            # Build a name→idx lookup from the instance attribute map.
            name_to_idx: Dict[str, int] = {}
            for entry in attr_map:
                name = entry.get("name")
                if name is not None:
                    name_to_idx[name] = int(entry["idx"])

            # Compute GT annotations from object poses in the capture.
            cam_mw = np.asarray(capture["camera_matrix_world"])
            object_poses = capture.get("object_poses", {})

            frame_gt: list = []
            frame_gt_info: list = []
            gt_index = 0
            for obj_name, obj_info in object_poses.items():
                obj_mw = np.asarray(obj_info["matrix_world"])
                # Distance check in world space (rotation-invariant).
                dist = np.linalg.norm(cam_mw[:3, 3] - obj_mw[:3, 3])
                if dist > self._ignore_dist_thres:
                    continue

                gt_entry = compute_scene_gt_entry(
                    cam_mw,
                    obj_mw,
                    obj_info["category_id"],
                    self._annotation_scale,
                )
                frame_gt.append(gt_entry)

                # Save masks from instance segmap.
                inst_idx = name_to_idx.get(obj_name)
                if inst_idx is not None:
                    mask = (segmap == inst_idx).astype(np.uint8)
                    mask_name = f"{fid:06d}_{gt_index:06d}.png"
                    save_mask(str(chunk_dir / "mask" / mask_name), mask)
                    save_mask(str(chunk_dir / "mask_visib" / mask_name), mask)
                    frame_gt_info.append(
                        compute_scene_gt_info_entry(mask, mask, depth)
                    )
                else:
                    frame_gt_info.append(compute_scene_gt_info_entry(
                        np.zeros_like(segmap, dtype=np.uint8),
                        np.zeros_like(segmap, dtype=np.uint8),
                        depth,
                    ))

                gt_index += 1

            self._chunk_gt[fid] = frame_gt
            self._chunk_gt_info[fid] = frame_gt_info
            self._chunk_camera[fid] = compute_scene_camera_entry(
                capture["camera_K"],
                cam_mw,
                self._depth_scale,
                self._annotation_scale,
                self._save_world2cam,
            )

            frames_written += 1

            # Flush chunk when full and start a fresh one.
            if (fid + 1) % self._frames_per_chunk == 0:
                self._flush_chunk(chunk_dir)
                self._current_chunk_id += 1
                self._current_frame_in_chunk = 0
                self._chunk_gt = {}
                self._chunk_gt_info = {}
                self._chunk_camera = {}
            else:
                self._current_frame_in_chunk += 1

        # Flush the (possibly partial) current chunk so the JSON files
        # are always up-to-date on disk after each write() call.
        if self._chunk_gt and self._current_frame_in_chunk != 0:
            chunk_dir = (
                self._output_dir / f"{self._current_chunk_id:06d}"
            )
            self._flush_chunk(chunk_dir)

        self._has_written_output = True
        return frames_written

    def _flush_chunk(self, chunk_dir: Path) -> None:
        """Write ``scene_gt.json``, ``scene_gt_info.json`` and ``scene_camera.json``."""
        save_bop_json(str(chunk_dir / "scene_gt.json"), self._chunk_gt)
        save_bop_json(str(chunk_dir / "scene_gt_info.json"), self._chunk_gt_info)
        save_bop_json(
            str(chunk_dir / "scene_camera.json"), self._chunk_camera
        )