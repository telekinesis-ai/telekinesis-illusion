"""Deterministic tests for BopWriter and BopShardMerger.

These tests create synthetic render results (no Blender needed) and verify
that the written BOP dataset contains all required files and metadata,
including ``scene_gt_info.json``.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from telekinesis.illusion.dataset.bop_merger import BopShardMerger
from telekinesis.illusion.types.render_result import RenderResult
from telekinesis.illusion.writer.bop_writer import load_bop_json
from telekinesis.illusion.writer.writer import BopWriter


def _make_render_result(
    num_frames: int = 2,
    height: int = 64,
    width: int = 64,
    objects_per_frame: int = 2,
    seed: int = 0,
) -> RenderResult:
    """Build a synthetic RenderResult with deterministic masks."""
    rng = np.random.RandomState(seed)

    colors = []
    depths = []
    segmaps = []
    attr_maps = []
    captures = []
    categories = {}

    for frame_idx in range(num_frames):
        color = rng.randint(0, 255, (height, width, 3), dtype=np.uint8)
        depth = rng.uniform(0.3, 1.0, (height, width)).astype(np.float32)
        segmap = np.zeros((height, width), dtype=np.int32)
        attr_map = []
        object_poses = {}

        for obj_idx in range(objects_per_frame):
            cat_id = obj_idx + 1
            categories[cat_id] = f"obj_{cat_id:06d}"
            inst_idx = obj_idx + 1
            obj_name = f"object_{frame_idx}_{obj_idx}"

            # Place a deterministic rectangular region for each object.
            y0 = obj_idx * (height // objects_per_frame)
            y1 = y0 + (height // objects_per_frame)
            x0 = 8
            x1 = width - 8
            segmap[y0:y1, x0:x1] = inst_idx

            attr_map.append({"idx": inst_idx, "name": obj_name, "category_id": cat_id})

            # Identity-ish pose at ~0.5m distance.
            obj_mw = np.eye(4)
            obj_mw[2, 3] = 0.5
            obj_mw[0, 3] = 0.01 * obj_idx
            object_poses[obj_name] = {
                "matrix_world": obj_mw.tolist(),
                "category_id": cat_id,
            }

        cam_mw = np.eye(4)
        cam_K = np.array([[500, 0, width / 2], [0, 500, height / 2], [0, 0, 1]])

        captures.append({
            "camera_matrix_world": cam_mw.tolist(),
            "camera_K": cam_K.tolist(),
            "object_poses": object_poses,
        })

        colors.append(color)
        depths.append(depth)
        segmaps.append(segmap)
        attr_maps.append(attr_map)

    data = {
        "colors": colors,
        "depth": depths,
        "instance_segmaps": segmaps,
        "instance_attribute_maps": attr_maps,
    }
    return RenderResult(data=data, categories=categories, captures=tuple(captures))


def _validate_bop_scene(scene_dir: Path, num_frames: int, objects_per_frame: int) -> None:
    """Assert a single BOP scene directory is complete and self-consistent."""
    gt = load_bop_json(str(scene_dir / "scene_gt.json"), keys_to_int=True)
    gt_info = load_bop_json(str(scene_dir / "scene_gt_info.json"), keys_to_int=True)
    cam = load_bop_json(str(scene_dir / "scene_camera.json"), keys_to_int=True)

    assert sorted(gt.keys()) == list(range(num_frames))
    assert sorted(gt_info.keys()) == list(range(num_frames))
    assert sorted(cam.keys()) == list(range(num_frames))

    for fid in range(num_frames):
        # GT and gt_info must have matching lengths per frame.
        assert len(gt[fid]) == objects_per_frame
        assert len(gt_info[fid]) == objects_per_frame

        # Camera entry has intrinsics.
        assert "cam_K" in cam[fid]
        assert len(cam[fid]["cam_K"]) == 9

        for gi, entry in enumerate(gt[fid]):
            assert "cam_R_m2c" in entry
            assert "cam_t_m2c" in entry
            assert "obj_id" in entry

        for gi, info in enumerate(gt_info[fid]):
            assert set(info) == {
                "bbox_obj",
                "bbox_visib",
                "px_count_all",
                "px_count_valid",
                "px_count_visib",
                "visib_fract",
            }
            assert len(info["bbox_obj"]) == 4
            assert info["px_count_visib"] <= info["px_count_all"]
            assert info["px_count_valid"] <= info["px_count_all"]

            bbox = info["bbox_visib"]
            assert len(bbox) == 4
            assert all(isinstance(v, int) for v in bbox)

            # Masks have content, so pixel count must be positive.
            assert info["px_count_visib"] > 0
            assert 0.0 < info["visib_fract"] <= 1.0

            # Verify bbox matches the actual mask_visib file.
            mask_path = scene_dir / "mask_visib" / f"{fid:06d}_{gi:06d}.png"
            assert mask_path.exists(), f"Missing mask: {mask_path}"
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            assert mask is not None
            px_count = int((mask > 0).sum())
            assert px_count == info["px_count_visib"]

            ys, xs = np.where(mask > 0)
            expected_bbox = [
                int(xs.min()), int(ys.min()),
                int(xs.max()) - int(xs.min()) + 1,
                int(ys.max()) - int(ys.min()) + 1,
            ]
            assert bbox == expected_bbox

        # RGB and depth images exist.
        rgb_matches = list(scene_dir.glob(f"rgb/{fid:06d}.*"))
        assert len(rgb_matches) == 1
        assert (scene_dir / "depth" / f"{fid:06d}.png").exists()


class TestBopWriter:
    """Tests for BopWriter producing complete BOP datasets."""

    def test_write_creates_scene_gt_info(self, tmp_path):
        """BopWriter writes scene_gt_info.json with correct bbox and pixel counts."""
        result = _make_render_result(num_frames=3, objects_per_frame=2, seed=42)
        writer = BopWriter(
            output_dir=str(tmp_path / "shard"),
            frames_per_chunk=1000,
        )
        written = writer.write(result)
        assert written == 3

        shard_dir = tmp_path / "shard"
        assert (shard_dir / "camera.json").exists()

        chunk_dir = shard_dir / "000000"
        assert chunk_dir.is_dir()
        assert (chunk_dir / "scene_gt_info.json").exists()

        _validate_bop_scene(chunk_dir, num_frames=3, objects_per_frame=2)

    def test_chunk_boundary_flushes_gt_info(self, tmp_path):
        """scene_gt_info.json is flushed correctly when a chunk fills up."""
        frames_per_chunk = 2
        result = _make_render_result(num_frames=3, objects_per_frame=1, seed=7)
        writer = BopWriter(
            output_dir=str(tmp_path / "shard"),
            frames_per_chunk=frames_per_chunk,
        )
        writer.write(result)

        # First chunk has 2 frames, second chunk has 1 frame.
        chunk_0 = tmp_path / "shard" / "000000"
        chunk_1 = tmp_path / "shard" / "000001"
        _validate_bop_scene(chunk_0, num_frames=2, objects_per_frame=1)
        _validate_bop_scene(chunk_1, num_frames=1, objects_per_frame=1)

    def test_gt_info_entries_match_gt_entries(self, tmp_path):
        """Each frame has equal-length gt and gt_info lists."""
        result = _make_render_result(num_frames=2, objects_per_frame=3, seed=99)
        writer = BopWriter(output_dir=str(tmp_path / "shard"))
        writer.write(result)

        chunk_dir = tmp_path / "shard" / "000000"
        gt = load_bop_json(str(chunk_dir / "scene_gt.json"), keys_to_int=True)
        gt_info = load_bop_json(str(chunk_dir / "scene_gt_info.json"), keys_to_int=True)

        assert gt.keys() == gt_info.keys()
        for fid in gt:
            assert len(gt[fid]) == len(gt_info[fid])


def _merged_split_chunks(merged_dir: Path) -> dict[str, list[Path]]:
    """Return the sorted chunk directories of each split of a merged dataset."""
    return {
        split: sorted(d for d in (merged_dir / split).iterdir() if d.is_dir())
        for split in ("train", "val", "test")
    }


class TestBopShardMerger:
    """Tests for BopShardMerger splitting shards into train/val/test."""

    def test_merge_preserves_gt_info(self, tmp_path):
        """Every split chunk contains scene_gt_info.json with correct content."""
        dataset_dir = tmp_path / "dataset"
        objects_per_frame = 2

        # Write two shards.
        for shard_idx in range(2):
            result = _make_render_result(
                num_frames=2, objects_per_frame=objects_per_frame, seed=shard_idx,
            )
            writer = BopWriter(
                output_dir=str(dataset_dir / f"shard_{shard_idx:02d}"),
                frames_per_chunk=1000,
            )
            writer.write(result)

        merger = BopShardMerger(str(dataset_dir), frames_per_chunk=1000)
        merged_dir = merger.merge()

        assert (merged_dir / "camera.json").exists()
        assert not (merged_dir / "000000").exists()

        total_frames = 0
        for split, chunks in _merged_split_chunks(merged_dir).items():
            assert [c.name for c in chunks] == ["000000"], split
            num_frames = len(
                load_bop_json(str(chunks[0] / "scene_gt.json"), keys_to_int=True)
            )
            assert num_frames > 0
            _validate_bop_scene(
                chunks[0], num_frames=num_frames, objects_per_frame=objects_per_frame,
            )
            total_frames += num_frames
        # 2 shards × 2 frames = 4 total frames.
        assert total_frames == 4

    def test_merge_renumbers_frames_across_chunks(self, tmp_path):
        """Frames are renumbered contiguously into chunks within each split."""
        dataset_dir = tmp_path / "dataset"
        frames_per_chunk = 2

        for shard_idx in range(2):
            result = _make_render_result(
                num_frames=3, objects_per_frame=1, seed=shard_idx + 10,
            )
            writer = BopWriter(
                output_dir=str(dataset_dir / f"shard_{shard_idx:02d}"),
                frames_per_chunk=1000,
            )
            writer.write(result)

        merger = BopShardMerger(str(dataset_dir), frames_per_chunk=frames_per_chunk)
        merged_dir = merger.merge()

        total_frames = 0
        for split, chunks in _merged_split_chunks(merged_dir).items():
            split_frames = 0
            for chunk_idx, chunk_dir in enumerate(chunks):
                assert chunk_dir.name == f"{chunk_idx:06d}", split
                num_frames = len(
                    load_bop_json(str(chunk_dir / "scene_gt.json"), keys_to_int=True)
                )
                # Only the last chunk of a split may be partially filled.
                if chunk_idx < len(chunks) - 1:
                    assert num_frames == frames_per_chunk, split
                else:
                    assert 0 < num_frames <= frames_per_chunk, split
                _validate_bop_scene(chunk_dir, num_frames=num_frames, objects_per_frame=1)
                assert len(list((chunk_dir / "rgb").iterdir())) == num_frames
                split_frames += num_frames
            total_frames += split_frames
        # 2 shards × 3 frames = 6 frames.
        assert total_frames == 6

    def test_merge_split_is_deterministic(self, tmp_path):
        """The same shards and seed give the same split."""
        dataset_dir = tmp_path / "dataset"
        result = _make_render_result(num_frames=10, objects_per_frame=1, seed=3)
        BopWriter(output_dir=str(dataset_dir / "shard_00"), frames_per_chunk=1000).write(result)

        # Frame images are random, so equal bytes mean equal assignments.
        split_images = []
        for run in range(2):
            merged_dir = BopShardMerger(
                str(dataset_dir), tmp_path / f"merged_{run}", seed=7,
            ).merge()
            split_images.append({
                split: [
                    image.read_bytes()
                    for chunk in chunks
                    for image in sorted((chunk / "rgb").iterdir())
                ]
                for split, chunks in _merged_split_chunks(merged_dir).items()
            })
        assert split_images[0] == split_images[1]

    def test_merge_without_gt_info_still_works(self, tmp_path):
        """Merger gracefully handles shards that lack scene_gt_info.json."""
        dataset_dir = tmp_path / "dataset"
        result = _make_render_result(num_frames=4, objects_per_frame=1, seed=0)
        writer = BopWriter(
            output_dir=str(dataset_dir / "shard_00"),
            frames_per_chunk=1000,
        )
        writer.write(result)

        # Manually delete scene_gt_info.json to simulate old shards.
        gt_info_path = dataset_dir / "shard_00" / "000000" / "scene_gt_info.json"
        gt_info_path.unlink()

        merger = BopShardMerger(str(dataset_dir), frames_per_chunk=1000)
        merged_dir = merger.merge()

        # Merge succeeds; scene_gt_info.json is absent from merged output.
        for chunks in _merged_split_chunks(merged_dir).values():
            for chunk_dir in chunks:
                assert (chunk_dir / "scene_gt.json").exists()
                assert not (chunk_dir / "scene_gt_info.json").exists()
