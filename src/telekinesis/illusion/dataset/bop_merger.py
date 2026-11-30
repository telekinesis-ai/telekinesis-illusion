"""Merge BOP-format shards into a single unified BOP dataset.

Each shard produced by :class:`~telekinesis.illusion.writer.writer.BopWriter`
is a self-contained BOP dataset with its own ``camera.json`` and chunk
directories.  This merger concatenates the chunks from all shards into one
output directory, renumbering chunk and frame IDs so they form a single
contiguous BOP dataset.

Output layout::

    merged/
    ├── camera.json
    └── 000000/
        ├── rgb/000000.png … 000099.png
        ├── depth/…
        ├── mask/…
        ├── mask_visib/…
        ├── scene_gt.json
        ├── scene_gt_info.json
        └── scene_camera.json

Usage::

    merger = BopShardMerger("output/my_dataset")
    merger.merge()          # writes to output/my_dataset/merged/
    merger.preview()        # opens the BOP viewer
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from loguru import logger


def _load_json(path: Path, keys_to_int: bool = False) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if keys_to_int and isinstance(data, dict):
        data = {int(k): v for k, v in data.items()}
    return data


def _save_bop_json(path: Path, content: Any) -> None:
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
        else:
            json.dump(content, fh, sort_keys=True, indent=2)
            fh.write("\n")


class BopShardMerger:
    """Merge BOP shards into a single BOP dataset.

    Parameters
    ----------
    shards_directory
        Parent directory containing one or more shard sub-directories.
        Each shard must contain a ``camera.json`` and at least one
        six-digit chunk directory with ``scene_gt.json``.
    output_name
        Name of the merged output directory created inside
        *shards_directory*.  Defaults to ``"merged"``.
    frames_per_chunk
        Number of frames per chunk in the merged output.  Defaults to
        1000.
    """

    def __init__(
        self,
        shards_directory: str | Path,
        output_name: str = "merged",
        frames_per_chunk: int = 1000,
    ) -> None:
        self._shards_dir = Path(shards_directory)
        if not self._shards_dir.is_dir():
            raise NotADirectoryError(
                f"Shards directory does not exist: {self._shards_dir}"
            )
        self._output_name = output_name
        self._frames_per_chunk = frames_per_chunk
        self._output_dir: Path | None = None

    @property
    def output_dir(self) -> Path:
        if self._output_dir is None:
            raise RuntimeError("Call merge() first.")
        return self._output_dir

    def merge(self) -> Path:
        """Merge all shards and return the path to the merged directory."""
        shard_dirs = self._discover_shards()
        if not shard_dirs:
            raise FileNotFoundError(
                f"No BOP shards found in {self._shards_dir} "
                "(looked for sub-folders containing camera.json)"
            )

        output_dir = self._shards_dir / self._output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir = output_dir

        logger.info(
            "Merging {} BOP shard(s) into {}.", len(shard_dirs), output_dir
        )

        # Copy camera.json from the first shard.
        first_camera = shard_dirs[0] / "camera.json"
        if first_camera.exists():
            shutil.copy2(first_camera, output_dir / "camera.json")

        # Walk all shard chunks in order, assigning global frame IDs.
        global_frame = 0
        total_frames = 0

        for shard_dir in shard_dirs:
            chunks = self._discover_chunks(shard_dir)
            if not chunks:
                logger.warning("Shard '{}' has no chunks, skipping.", shard_dir.name)
                continue

            for chunk_dir in chunks:
                gt = _load_json(chunk_dir / "scene_gt.json", keys_to_int=True)
                gt_info = {}
                gt_info_path = chunk_dir / "scene_gt_info.json"
                if gt_info_path.exists():
                    gt_info = _load_json(gt_info_path, keys_to_int=True)
                cam = {}
                cam_path = chunk_dir / "scene_camera.json"
                if cam_path.exists():
                    cam = _load_json(cam_path, keys_to_int=True)

                frame_ids = sorted(gt.keys())
                shard_frames = 0

                for old_fid in frame_ids:
                    # Determine output chunk and frame.
                    out_chunk_id = global_frame // self._frames_per_chunk
                    out_frame_id = global_frame % self._frames_per_chunk

                    out_chunk_dir = output_dir / f"{out_chunk_id:06d}"

                    # Ensure output directories exist.
                    for subdir in ("rgb", "depth", "mask", "mask_visib"):
                        (out_chunk_dir / subdir).mkdir(
                            parents=True, exist_ok=True
                        )

                    # Copy image files (rgb, depth).
                    self._copy_frame_image(
                        chunk_dir / "rgb", old_fid,
                        out_chunk_dir / "rgb", out_frame_id,
                    )
                    self._copy_frame_image(
                        chunk_dir / "depth", old_fid,
                        out_chunk_dir / "depth", out_frame_id,
                        fixed_ext=".png",
                    )

                    # Copy mask files (mask/FFFFFF_GGGGGG.png).
                    self._copy_frame_masks(
                        chunk_dir / "mask", old_fid,
                        out_chunk_dir / "mask", out_frame_id,
                    )
                    self._copy_frame_masks(
                        chunk_dir / "mask_visib", old_fid,
                        out_chunk_dir / "mask_visib", out_frame_id,
                    )

                    # Accumulate GT and camera JSON for the output chunk.
                    gt_json_path = out_chunk_dir / "scene_gt.json"
                    cam_json_path = out_chunk_dir / "scene_camera.json"

                    out_gt = {}
                    out_cam = {}
                    if gt_json_path.exists():
                        out_gt = _load_json(gt_json_path, keys_to_int=True)
                    if cam_json_path.exists():
                        out_cam = _load_json(cam_json_path, keys_to_int=True)

                    out_gt[out_frame_id] = gt[old_fid]
                    if old_fid in cam:
                        out_cam[out_frame_id] = cam[old_fid]

                    _save_bop_json(gt_json_path, out_gt)
                    _save_bop_json(cam_json_path, out_cam)

                    if old_fid in gt_info:
                        gt_info_json_path = out_chunk_dir / "scene_gt_info.json"
                        out_gt_info = {}
                        if gt_info_json_path.exists():
                            out_gt_info = _load_json(gt_info_json_path, keys_to_int=True)
                        out_gt_info[out_frame_id] = gt_info[old_fid]
                        _save_bop_json(gt_info_json_path, out_gt_info)

                    global_frame += 1
                    shard_frames += 1

                total_frames += shard_frames

            logger.info(
                "Merged shard '{}': {} frames.", shard_dir.name, shard_frames
            )

        logger.info(
            "BOP merge complete: {} total frames across {} chunk(s) in {}.",
            total_frames,
            (global_frame - 1) // self._frames_per_chunk + 1
            if global_frame > 0
            else 0,
            output_dir,
        )
        return output_dir

    def preview(self) -> None:
        """Open the merged BOP dataset in the viewer."""
        from telekinesis.illusion.viewer.bop_viewer import view_bop

        view_bop(
            self.output_dir,
            title=f"Merged BOP Dataset - {self.output_dir.name}",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _discover_shards(self) -> list[Path]:
        """Return sorted shard directories that contain camera.json."""
        shards = []
        for d in sorted(self._shards_dir.iterdir()):
            if not d.is_dir() or d.name == self._output_name:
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
    ) -> None:
        """Copy a single frame's image file, renumbering the filename."""
        if not src_dir.is_dir():
            return
        if fixed_ext:
            src = src_dir / f"{old_fid:06d}{fixed_ext}"
            if src.exists():
                shutil.copy2(src, dst_dir / f"{new_fid:06d}{fixed_ext}")
        else:
            for ext in (".png", ".jpg", ".jpeg"):
                src = src_dir / f"{old_fid:06d}{ext}"
                if src.exists():
                    shutil.copy2(src, dst_dir / f"{new_fid:06d}{ext}")
                    return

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
