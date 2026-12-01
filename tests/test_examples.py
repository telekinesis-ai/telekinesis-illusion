"""Run the generation examples without previews using real CPU rendering."""

import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import yaml
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "src" / "telekinesis" / "illusion" / "examples"


def run_example(name, args, log_path):
    """Run an example module without a viewer and retain its output on failure."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf8") as log:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                f"telekinesis.illusion.examples.{name}",
                *map(str, args),
                "--no-preview",
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
    assert result.returncode == 0, log_path.read_text(encoding="utf8")[-12000:]


def validate_dataset(path, count, resolution):
    """Check rendered images and their COCO masks, then return the records."""
    coco = json.loads(path.read_text(encoding="utf8"))
    assert len(coco["images"]) == count
    ids = {image["id"] for image in coco["images"]}
    assert len(ids) == count
    assert len({image["file_name"] for image in coco["images"]}) == count
    categories = {entry["id"]: entry["name"] for entry in coco["categories"]}
    assert categories
    for image in coco["images"]:
        assert (image["height"], image["width"]) == (resolution, resolution)
        pixels = cv2.imread(str(path.parent / image["file_name"]))
        assert pixels is not None
        assert pixels.shape == (resolution, resolution, 3)
        assert pixels.std() > 1
    assert coco["annotations"], "Rendered objects must produce real annotations"
    for annotation in coco["annotations"]:
        assert annotation["image_id"] in ids
        assert annotation["category_id"] in categories
        mask = mask_utils.decode(annotation["segmentation"])
        assert mask.shape == (resolution, resolution)
        assert mask.sum() > 0
        assert annotation["area"] == int(mask.sum())
        assert np.isfinite(annotation["bbox"]).all()
    return coco


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "dataset_name", "export"),
    [
        ("quickstart_object_based_data_generation", "simple_object_based_quickstart", "yolo"),
        ("quickstart_parts_in_bin", "simple_bin_picking_quickstart", "coco"),
    ],
)
def test_quickstarts_render_multiple_samples(tmp_path, name, dataset_name, export):
    """Quickstarts render a shard with camera metadata and export its splits."""
    output = tmp_path / "output"
    run_example(
        name,
        [
            "--num-images",
            3,
            "--resolution",
            64,
            "--samples",
            2,
            "--device",
            "CPU",
            "--seed",
            17,
            "--output-dir",
            output,
        ],
        tmp_path / "run.log",
    )
    dataset_dir = output / dataset_name
    (shard_annotations,) = (dataset_dir / "shards").glob("*/coco_annotations.json")
    data = validate_dataset(shard_annotations, 3, 64)
    assert all("camera_matrix_world" in image for image in data["images"])

    export_dir = dataset_dir / f"dataset_{export}"
    if export == "yolo":
        assert (export_dir / "data.yaml").is_file()
        images = [
            image
            for split in ("train", "val", "test")
            for image in (export_dir / "images" / split).iterdir()
        ]
    else:
        images = [
            image
            for split in ("train", "valid", "test")
            for image in json.loads(
                (export_dir / split / "_annotations.coco.json").read_text(encoding="utf8")
            )["images"]
        ]
    assert len(images) == 3


@pytest.mark.integration
def test_worker_renders_and_exports_coco_shards(tmp_path):
    """The YAML example renders shards, merges them, and exports COCO splits."""
    config = yaml.safe_load(
        (EXAMPLES / "configs/connector_bin_picking_0.4.0_v2.yaml").read_text(encoding="utf8")
    )
    config["dataset"].update(
        name="test_bins",
        num_images=3,
        output_directory=str(tmp_path),
    )
    config["dataset"]["shard"]["size"] = 2
    config["dataset"]["writer"]["dataset_format"] = "coco"
    # The calibrated intrinsics are in pixels of the full-size image.
    config["camera"].pop("intrinsics")
    config["camera"].update(image_width=64, image_height=64)
    config["renderer"].update(samples=2, device="CPU")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf8")
    run_example(
        "generate_synthetic_data_with_bin_picking_worker",
        ["--config-file", config_path],
        tmp_path / "run.log",
    )
    task = tmp_path / "test_bins" / "instance_segmentation"
    dataset = task / "shards"
    shards = list(dataset.glob("shard_*/coco_annotations.json"))
    assert len(shards) == 2
    shard_counts = [
        len(json.loads(path.read_text(encoding="utf8"))["images"])
        for path in shards
    ]
    assert sorted(shard_counts) == [1, 2]
    for path, count in zip(shards, shard_counts):
        validate_dataset(path, count, 64)
    merged = validate_dataset(dataset / "merged_coco_annotations.json", 3, 64)
    assert {entry["supercategory"] for entry in merged["categories"]} <= {
        "part",
        "distractor",
    }
    assert (task / "dataset_coco" / "config.yaml").is_file()
    exported = list((task / "dataset_coco").glob("*/_annotations.coco.json"))
    assert len(exported) == 3
    records = [json.loads(path.read_text(encoding="utf8")) for path in exported]
    assert sum(len(data["images"]) for data in records) == 3
    for path, data in zip(exported, records):
        assert all(
            (path.parent / image["file_name"]).is_file()
            for image in data["images"]
        )


@pytest.mark.integration
def test_worker_renders_and_exports_bop_dataset(tmp_path):
    """The YAML example renders BOP shards and exports a complete BOP dataset."""
    config = yaml.safe_load(
        (EXAMPLES / "configs/connector_bin_picking_0.4.0_v2.yaml").read_text(encoding="utf8")
    )
    config["dataset"].update(
        name="test_bins_bop",
        num_images=3,
        output_directory=str(tmp_path),
    )
    config["dataset"]["shard"]["size"] = 2
    assert config["dataset"]["writer"]["dataset_format"] == "bop"
    # The calibrated intrinsics are in pixels of the full-size image.
    config["camera"].pop("intrinsics")
    config["camera"].update(image_width=64, image_height=64)
    config["renderer"].update(samples=2, device="CPU")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf8")
    run_example(
        "generate_synthetic_data_with_bin_picking_worker",
        ["--config-file", config_path],
        tmp_path / "run.log",
    )
    task = tmp_path / "test_bins_bop" / "6D_pose"

    # Shards and the models shared by all of them.
    shards_dir = task / "shards"
    assert len(list(shards_dir.glob("shard_*/camera.json"))) == 2
    models_info = json.loads(
        (shards_dir / "models" / "models_info.json").read_text(encoding="utf8")
    )
    model_files = {f"obj_{int(obj_id):06d}.ply" for obj_id in models_info}
    assert {p.name for p in (shards_dir / "models").glob("*.ply")} == model_files

    # Dataset-level files of the export.
    dataset = task / "dataset_bop"
    camera = json.loads((dataset / "camera.json").read_text(encoding="utf8"))
    assert (camera["width"], camera["height"]) == (64, 64)
    assert (dataset / "config.yaml").is_file()
    info = json.loads((dataset / "dataset_info.json").read_text(encoding="utf8"))
    assert info["name"] == "test_bins_bop"
    assert info["pose_unit"] == info["model_unit"] == "mm"
    assert set(info["splits"]) == {"train", "val", "test"}
    assert sum(split["num_images"] for split in info["splits"].values()) == 3
    targets_bop24 = json.loads(
        (dataset / "test_targets_bop24.json").read_text(encoding="utf8")
    )
    assert len(targets_bop24) == info["splits"]["test"]["num_images"]
    targets_bop19 = json.loads(
        (dataset / "test_targets_bop19.json").read_text(encoding="utf8")
    )
    assert all(
        set(target) == {"im_id", "inst_count", "obj_id", "scene_id"}
        for target in targets_bop19
    )
    assert {p.name for p in (dataset / "models").glob("*.ply")} == model_files

    # Model vertices in mm, keyed by object ID, for the projection check.
    vertices = {}
    for obj_id in models_info:
        ply_path = dataset / "models" / f"obj_{int(obj_id):06d}.ply"
        header = ply_path.read_text(encoding="utf8").split("end_header")[0]
        assert "format ascii 1.0" in header
        num_vertices = int(header.split("element vertex ")[1].split()[0])
        vertices[int(obj_id)] = np.loadtxt(
            ply_path,
            skiprows=header.count("\n") + 1,
            max_rows=num_vertices,
            usecols=(0, 1, 2),
            ndmin=2,
        )

    gt_info_keys = {
        "bbox_obj",
        "bbox_visib",
        "px_count_all",
        "px_count_valid",
        "px_count_visib",
        "visib_fract",
    }
    checked_instances = 0
    for split in ("train", "val", "test"):
        scenes = sorted((dataset / split).iterdir())
        assert scenes, split
        for scene in scenes:
            for name in ("rgb", "depth", "mask", "mask_visib"):
                assert (scene / name).is_dir(), (scene, name)
            scene_gt, scene_camera, scene_gt_info, coco = (
                json.loads((scene / name).read_text(encoding="utf8"))
                for name in (
                    "scene_gt.json",
                    "scene_camera.json",
                    "scene_gt_info.json",
                    "scene_gt_coco.json",
                )
            )
            assert scene_gt.keys() == scene_camera.keys() == scene_gt_info.keys()
            assert len(list((scene / "rgb").iterdir())) == len(scene_gt)
            assert {image["id"] for image in coco["images"]} == {
                int(im_id) for im_id in scene_gt
            }
            assert {
                annotation["category_id"] for annotation in coco["annotations"]
            } <= set(vertices)
            for im_id, instances in scene_gt.items():
                assert scene_camera[im_id]["depth_scale"] == 0.1
                cam_k = np.reshape(scene_camera[im_id]["cam_K"], (3, 3))
                for gt_id, instance in enumerate(instances):
                    assert set(scene_gt_info[im_id][gt_id]) == gt_info_keys
                    assert instance["obj_id"] in vertices
                    mask_path = (
                        scene / "mask_visib" / f"{int(im_id):06d}_{gt_id:06d}.png"
                    )
                    if not mask_path.exists():
                        continue
                    ys, xs = np.nonzero(cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE))
                    if len(xs) < 10:
                        continue
                    # The visible mask must lie where the posed model
                    # projects; a wrong model frame or unit moves it away.
                    points = (
                        vertices[instance["obj_id"]]
                        @ np.reshape(instance["cam_R_m2c"], (3, 3)).T
                        + instance["cam_t_m2c"]
                    )
                    pixels = points @ cam_k.T
                    pixels = pixels[:, :2] / pixels[:, 2:]
                    (u_min, v_min), (u_max, v_max) = pixels.min(0), pixels.max(0)
                    assert u_min - 1 <= xs.mean() <= u_max + 1
                    assert v_min - 1 <= ys.mean() <= v_max + 1
                    checked_instances += 1
    assert checked_instances > 0
