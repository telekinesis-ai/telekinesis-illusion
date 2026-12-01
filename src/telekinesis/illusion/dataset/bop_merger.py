"""Merge BOP-format shards into one BOP dataset split into train/val/test.

Each shard produced by :class:`~telekinesis.illusion.writer.writer.BopWriter`
holds its own ``camera.json`` and chunk directories.  This merger assigns
every frame of all shards to the train, val or test split and writes each
split as a BOP split directory, renumbering scene (chunk) and image IDs so
they are contiguous within the split.  It completes the dataset with the
files of the BOP format that are derived from all frames: the object models,
``scene_gt_coco.json`` of every scene, the test targets and
``dataset_info.json``.

Output layout::

    merged/
    ├── camera.json
    ├── dataset_info.json
    ├── test_targets_bop19.json
    ├── test_targets_bop24.json
    ├── models/
    │   ├── models_info.json
    │   └── obj_000001.ply …
    ├── train/
    │   └── 000000/
    │       ├── rgb/000000.png …
    │       ├── depth/…
    │       ├── mask/…
    │       ├── mask_visib/…
    │       ├── scene_camera.json
    │       ├── scene_gt.json
    │       ├── scene_gt_info.json
    │       └── scene_gt_coco.json
    ├── val/…
    └── test/…

Usage::

    merger = BopShardMerger("output/my_dataset/shards", "output/my_dataset/merged")
    merger.merge()          # writes to output/my_dataset/merged/
    merger.preview()        # opens the BOP viewer
"""

from __future__ import annotations

import math
import shutil
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger
from pycocotools import mask as mask_utils

from telekinesis.illusion.dataset import converter
from telekinesis.illusion.writer import bop_writer

# Instances less visible than this are marked "ignore" in scene_gt_coco.json
# and are not counted in test_targets_bop19.json, as in the BOP toolkit.
MIN_VISIB_FRACT = 0.1


class BopShardMerger:
    """Merge BOP shards into one BOP dataset split into train, val and test.

    The merged dataset follows the BOP dataset format. It holds
    ``camera.json`` of the first shard, one split directory per non-empty
    split (``train``, ``val``, ``test``) and the dataset-level files:

    - ``models/``: the object models, copied from the ``models`` directory
      in ``shards_directory``. Without it, a warning is logged and the
      dataset has no models.
    - ``test_targets_bop19.json``: one entry per object ID in every test
      image, with the number of its instances that are at least 10 %
      visible (``im_id``, ``inst_count``, ``obj_id``, ``scene_id``).
    - ``test_targets_bop24.json``: one entry per test image (``im_id``,
      ``scene_id``).
    - ``dataset_info.json``: the entries of ``dataset_info``, the sorted
      object IDs (``obj_ids``) and the number of images and scenes of each
      split (``splits``).

    Within a split, frames keep the order of the shards and their chunks and
    are renumbered from 0 into scenes of ``frames_per_chunk`` images. RGB,
    depth and mask images, ``scene_gt.json``, ``scene_camera.json`` and, when
    the shards contain it, ``scene_gt_info.json`` are carried over. Every
    scene also gets ``scene_gt_coco.json``: COCO annotations of its images
    with one category per object ID, RLE segmentations of the visible masks,
    boxes of the full masks and ``ignore`` set for instances less than 10 %
    visible.

    Parameters
    ----------
    shards_directory
        Parent directory containing one or more shard sub-directories.
        Each shard must contain a ``camera.json`` and at least one
        six-digit chunk directory with ``scene_gt.json``.
    output_dir
        Directory the merged dataset is written to. It is created if it
        does not exist. Use an empty or non-existent directory, since files
        of an earlier merge are not removed. Defaults to
        ``<shards_directory>/merged``, which is then not treated as a shard.
    frames_per_chunk
        Number of images per scene in the merged output.  Defaults to
        1000.
    ratios
        Train, val and test fractions of the frames, each greater than 0
        and summing to 1.  Defaults to ``(0.7, 0.2, 0.1)``.
    stratify
        Whether every split keeps the distribution of each frame's most
        frequent object ID.  Falls back to a random split, with a warning,
        when the frames cannot be stratified.  Defaults to ``True``.
    seed
        Seed of the split.  The same shards and settings always give the
        same split.  Defaults to 42.
    dataset_info
        Entries written to ``dataset_info.json`` in addition to ``obj_ids``
        and ``splits``, such as the dataset name and units. Its ``"name"``
        entry also names the dataset in ``scene_gt_coco.json``; it defaults
        to the name of ``output_dir``.

    Example:
        merger = BopShardMerger("output/my_dataset/6D_pose/shards",
                                "output/my_dataset/6D_pose/dataset_bop")
        merger.merge()
    """

    def __init__(
        self,
        shards_directory: str | Path,
        output_dir: str | Path | None = None,
        frames_per_chunk: int = 1000,
        ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
        stratify: bool = True,
        seed: int = 42,
        dataset_info: Mapping[str, Any] | None = None,
    ) -> None:
        self._shards_dir = Path(shards_directory)
        if not self._shards_dir.is_dir():
            raise NotADirectoryError(
                f"Shards directory does not exist: {self._shards_dir}"
            )
        self._merge_dir = (
            Path(output_dir) if output_dir is not None
            else self._shards_dir / "merged"
        )
        self._frames_per_chunk = frames_per_chunk
        if (
            len(ratios) != 3
            or abs(sum(ratios) - 1.0) > 1e-6
            or any(r < 0 for r in ratios)
        ):
            raise ValueError(
                f"ratios must be three non-negative values summing to 1.0, got {ratios}"
            )
        self._ratios = ratios
        self._stratify = stratify
        self._seed = seed
        self._dataset_info = dict(dataset_info or {})
        self._output_dir: Path | None = None

    @property
    def output_dir(self) -> Path:
        """Directory of the merged dataset, available after :meth:`merge`."""
        if self._output_dir is None:
            raise RuntimeError("Call merge() first.")
        return self._output_dir

    def merge(self) -> Path:
        """Merge and split all shards and return the merged directory.

        Raises:
            FileNotFoundError: If the shards directory contains no shard.
            ValueError: If the shards contain no frames, or there are too
                few frames to fill every split.
        """
        shard_dirs = self._discover_shards()
        if not shard_dirs:
            raise FileNotFoundError(
                f"No BOP shards found in {self._shards_dir} "
                "(looked for sub-folders containing camera.json)"
            )

        output_dir = self._merge_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir = output_dir

        logger.info(
            "Merging {} BOP shard(s) into {}.", len(shard_dirs), output_dir
        )

        # Copy camera.json from the first shard.
        first_camera = shard_dirs[0] / "camera.json"
        camera = {}
        if first_camera.exists():
            shutil.copy2(first_camera, output_dir / "camera.json")
            camera = bop_writer.load_bop_json(str(first_camera))

        models_dir = self._shards_dir / "models"
        if models_dir.is_dir():
            shutil.copytree(models_dir, output_dir / "models", dirs_exist_ok=True)
        else:
            logger.warning(
                "No models directory in {}; the merged dataset has no object "
                "models.",
                self._shards_dir,
            )

        # Each frame is (source chunk, source frame ID, scene_gt entry,
        # scene_gt_info entry, scene_camera entry); missing entries are None.
        frames: list[tuple[Path, int, list, list | None, dict | None]] = []
        for shard_dir in shard_dirs:
            chunks = self._discover_chunks(shard_dir)
            if not chunks:
                logger.warning("Shard '{}' has no chunks, skipping.", shard_dir.name)
                continue

            shard_frames = 0
            for chunk_dir in chunks:
                gt = bop_writer.load_bop_json(
                    str(chunk_dir / "scene_gt.json"), keys_to_int=True
                )
                gt_info = {}
                gt_info_path = chunk_dir / "scene_gt_info.json"
                if gt_info_path.exists():
                    gt_info = bop_writer.load_bop_json(
                        str(gt_info_path), keys_to_int=True
                    )
                cam = {}
                cam_path = chunk_dir / "scene_camera.json"
                if cam_path.exists():
                    cam = bop_writer.load_bop_json(str(cam_path), keys_to_int=True)

                for fid in sorted(gt):
                    frames.append(
                        (chunk_dir, fid, gt[fid], gt_info.get(fid), cam.get(fid))
                    )
                shard_frames += len(gt)

            logger.info(
                "Read shard '{}': {} frames.", shard_dir.name, shard_frames
            )

        if not frames:
            raise ValueError(f"The BOP shards in {self._shards_dir} contain no frames.")

        obj_ids = sorted({entry["obj_id"] for _, _, gt, _, _ in frames for entry in gt})
        strata = None
        if self._stratify:
            strata = [
                Counter(entry["obj_id"] for entry in gt).most_common(1)[0][0]
                if gt
                else converter.NO_ANNOTATION_STRATUM
                for _, _, gt, _, _ in frames
            ]
        assignments = converter.assign_splits(
            list(range(len(frames))), strata, self._ratios, self._seed
        )

        dataset_name = self._dataset_info.get("name", output_dir.name)
        coco_categories = [
            {"id": obj_id, "name": str(obj_id), "supercategory": dataset_name}
            for obj_id in obj_ids
        ]
        image_size = (camera.get("width"), camera.get("height"))
        targets_bop19: list[dict[str, int]] = []
        targets_bop24: list[dict[str, int]] = []
        splits_info: dict[str, dict[str, int]] = {}
        for split_name in converter.SPLIT_NAMES:
            # BOP names the validation split "val".
            split_dir = output_dir / ("val" if split_name == "valid" else split_name)
            split_frames = [
                frame
                for index, frame in enumerate(frames)
                if assignments[index] == split_name
            ]
            if not split_frames:
                continue
            self._write_split(
                split_dir, split_frames, coco_categories, image_size, dataset_name
            )
            splits_info[split_dir.name] = {
                "num_images": len(split_frames),
                "num_scenes": math.ceil(len(split_frames) / self._frames_per_chunk),
            }
            if split_name != "test":
                continue
            for index, (_, _, gt, gt_info, _) in enumerate(split_frames):
                scene_id, im_id = divmod(index, self._frames_per_chunk)
                targets_bop24.append({"im_id": im_id, "scene_id": scene_id})
                inst_counts = Counter(
                    entry["obj_id"]
                    for gt_idx, entry in enumerate(gt)
                    if gt_info is None
                    or gt_info[gt_idx]["visib_fract"] >= MIN_VISIB_FRACT
                )
                targets_bop19.extend(
                    {
                        "im_id": im_id,
                        "inst_count": inst_count,
                        "obj_id": obj_id,
                        "scene_id": scene_id,
                    }
                    for obj_id, inst_count in sorted(inst_counts.items())
                )

        bop_writer.save_bop_json(
            str(output_dir / "test_targets_bop19.json"), targets_bop19
        )
        bop_writer.save_bop_json(
            str(output_dir / "test_targets_bop24.json"), targets_bop24
        )
        bop_writer.save_bop_json(
            str(output_dir / "dataset_info.json"),
            {**self._dataset_info, "obj_ids": obj_ids, "splits": splits_info},
        )

        logger.info(
            "BOP merge complete: {} total frames in {}.", len(frames), output_dir
        )
        return output_dir

    def preview(self, title: str | None = None) -> None:
        """Open the merged BOP dataset, with all splits, in the viewer.

        Args:
            title: Title of the viewer window. Defaults to
                ``"Merged BOP Dataset - <output directory name>"``.
        """
        from telekinesis.illusion.viewer.bop_viewer import view_bop

        view_bop(
            self.output_dir,
            title=title or f"Merged BOP Dataset - {self.output_dir.name}",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _write_split(
        self,
        split_dir: Path,
        frames: list[tuple[Path, int, list, list | None, dict | None]],
        coco_categories: list[dict[str, Any]],
        image_size: tuple[int | None, int | None],
        dataset_name: str,
    ) -> None:
        """Write the frames of one split as scene directories in split_dir.

        Frames are renumbered from 0 in the given order and grouped into
        scenes of ``frames_per_chunk`` images. Each scene gets its images,
        masks, ``scene_gt.json``, ``scene_camera.json``,
        ``scene_gt_info.json`` (when the source frames have it) and
        ``scene_gt_coco.json``.

        Args:
            split_dir: Split directory the scenes are written to.
            frames: Frames as collected by :meth:`merge`.
            coco_categories: Categories of ``scene_gt_coco.json``.
            image_size: Width and height of the images, from
                ``camera.json``; ``None`` entries are read from the masks.
            dataset_name: Dataset name used in the ``scene_gt_coco.json``
                description.
        """
        now = datetime.now(timezone.utc)
        annotations_by_chunk: dict[Path, dict[str, Any]] = {}
        for index, (chunk_dir, old_fid, gt, gt_info, cam) in enumerate(frames):
            out_chunk_id, out_frame_id = divmod(index, self._frames_per_chunk)
            out_chunk_dir = split_dir / f"{out_chunk_id:06d}"

            for subdir in ("rgb", "depth", "mask", "mask_visib"):
                (out_chunk_dir / subdir).mkdir(parents=True, exist_ok=True)

            rgb_path = self._copy_frame_image(
                chunk_dir / "rgb", old_fid,
                out_chunk_dir / "rgb", out_frame_id,
            )
            self._copy_frame_image(
                chunk_dir / "depth", old_fid,
                out_chunk_dir / "depth", out_frame_id,
                fixed_ext=".png",
            )
            self._copy_frame_masks(
                chunk_dir / "mask", old_fid,
                out_chunk_dir / "mask", out_frame_id,
            )
            self._copy_frame_masks(
                chunk_dir / "mask_visib", old_fid,
                out_chunk_dir / "mask_visib", out_frame_id,
            )

            annotations = annotations_by_chunk.setdefault(
                out_chunk_dir,
                {
                    "scene_gt.json": {},
                    "scene_camera.json": {},
                    "scene_gt_info.json": {},
                    "scene_gt_coco.json": {
                        "info": {
                            "description": f"{dataset_name}_{split_dir.name}",
                            "year": now.year,
                            "date_created": now.isoformat(" "),
                        },
                        "licenses": [],
                        "categories": coco_categories,
                        "images": [],
                        "annotations": [],
                    },
                },
            )
            annotations["scene_gt.json"][out_frame_id] = gt
            if cam is not None:
                annotations["scene_camera.json"][out_frame_id] = cam
            if gt_info is not None:
                annotations["scene_gt_info.json"][out_frame_id] = gt_info

            coco = annotations["scene_gt_coco.json"]
            width, height = image_size
            for gt_idx, entry in enumerate(gt):
                mask_name = f"{out_frame_id:06d}_{gt_idx:06d}.png"
                mask_visib_path = out_chunk_dir / "mask_visib" / mask_name
                if not mask_visib_path.exists():
                    continue
                mask_visib = cv2.imread(str(mask_visib_path), cv2.IMREAD_GRAYSCALE) > 127
                height, width = mask_visib.shape
                if not mask_visib.any():
                    continue
                mask_path = out_chunk_dir / "mask" / mask_name
                mask = (
                    cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127
                    if mask_path.exists()
                    else mask_visib
                )
                ys, xs = np.nonzero(mask)
                rle = mask_utils.encode(np.asfortranarray(mask_visib.astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1,
                    "image_id": out_frame_id,
                    "category_id": entry["obj_id"],
                    "iscrowd": 0,
                    "area": int(mask_visib.sum()),
                    "bbox": [
                        int(xs.min()),
                        int(ys.min()),
                        int(xs.max() - xs.min() + 1),
                        int(ys.max() - ys.min() + 1),
                    ],
                    "segmentation": rle,
                    "ignore": bool(
                        gt_info is not None
                        and gt_info[gt_idx]["visib_fract"] < MIN_VISIB_FRACT
                    ),
                })
            if rgb_path is not None:
                coco["images"].append({
                    "id": out_frame_id,
                    "file_name": f"rgb/{rgb_path.name}",
                    "width": width,
                    "height": height,
                })

        for out_chunk_dir, annotations in annotations_by_chunk.items():
            for filename, content in annotations.items():
                # Shards written by earlier versions have no scene_gt_info.json.
                if content or filename != "scene_gt_info.json":
                    bop_writer.save_bop_json(str(out_chunk_dir / filename), content)

        logger.info(
            "Wrote BOP split '{}': {} frames in {} scene(s) -> {}",
            split_dir.name,
            len(frames),
            len(annotations_by_chunk),
            split_dir,
        )

    def _discover_shards(self) -> list[Path]:
        """Return sorted shard directories that contain camera.json."""
        shards = []
        for d in sorted(self._shards_dir.iterdir()):
            if not d.is_dir() or d.resolve() == self._merge_dir.resolve():
                continue
            # A shard has camera.json or at least one chunk with scene_gt.json.
            if (d / "camera.json").exists():
                shards.append(d)
            else:
                chunks = self._discover_chunks(d)
                if chunks:
                    shards.append(d)
        return shards

    def _discover_chunks(self, shard_dir: Path) -> list[Path]:
        """Return sorted chunk directories within a shard."""
        return sorted(
            d
            for d in shard_dir.iterdir()
            if d.is_dir()
            and d.name.isdigit()
            and len(d.name) == 6
            and (d / "scene_gt.json").exists()
        )

    def _copy_frame_image(
        self,
        src_dir: Path,
        old_fid: int,
        dst_dir: Path,
        new_fid: int,
        fixed_ext: str | None = None,
    ) -> Path | None:
        """Copy a single frame's image file, renumbering the filename.

        Returns:
            The copied file, or None if the frame has no image in src_dir.
        """
        if not src_dir.is_dir():
            return None
        for ext in (fixed_ext,) if fixed_ext else (".png", ".jpg", ".jpeg"):
            src = src_dir / f"{old_fid:06d}{ext}"
            if src.exists():
                dst = dst_dir / f"{new_fid:06d}{ext}"
                shutil.copy2(src, dst)
                return dst
        return None

    def _copy_frame_masks(
        self,
        src_dir: Path,
        old_fid: int,
        dst_dir: Path,
        new_fid: int,
    ) -> None:
        """Copy all mask files for a frame, renumbering the frame prefix."""
        if not src_dir.is_dir():
            return
        prefix = f"{old_fid:06d}_"
        for src in src_dir.iterdir():
            if src.name.startswith(prefix) and src.suffix == ".png":
                gt_suffix = src.name[len(prefix):]  # e.g. "000003.png"
                dst = dst_dir / f"{new_fid:06d}_{gt_suffix}"
                shutil.copy2(src, dst)
