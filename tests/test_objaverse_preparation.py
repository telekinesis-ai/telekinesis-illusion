"""End-to-end test of the Objaverse preparation with network access and bpy."""

import numpy as np
import pytest
import trimesh

from telekinesis.illusion.asset_preparation import objaverse_source

# A small CC0 seashell of the LVIS category 'seashell'.
_CC0_UID = "0068a53f561d4dccbaef45841107a42d"


@pytest.mark.integration
def test_download_and_prepare_cc0_object(tmp_path):
    # Imports bpy, so only integration runs pay for it.
    from telekinesis.illusion.asset_preparation.manifest import write_manifest
    from telekinesis.illusion.asset_preparation.prepare import prepare_model

    selection = objaverse_source.ObjaverseSelection(uids=[_CC0_UID])
    lvis = objaverse_source.load_lvis_annotations()
    annotations = objaverse_source.load_selection_annotations(selection, lvis)
    assets = objaverse_source.select_assets(selection, lvis, annotations)
    assert [(asset.uid, asset.category, asset.license) for asset in assets] == [
        (_CC0_UID, "seashell", "CC0-1.0")
    ]

    downloaded = objaverse_source.download_assets(assets, workers=1)
    prepared = prepare_model(
        downloaded[_CC0_UID], tmp_path / "models" / f"{_CC0_UID}.glb", 0.1
    )
    write_manifest(tmp_path, [(assets[0], prepared.path)])

    assert max(prepared.dimensions) == pytest.approx(0.1)
    # glTF is Y-up, so the Blender Z axis is the glTF Y axis.
    bounds = trimesh.load(prepared.path, force="scene").bounds
    assert np.max(bounds[1] - bounds[0]) == pytest.approx(0.1, rel=1e-4)
    assert bounds[0][1] == pytest.approx(0.0, abs=1e-6)
    assert (tmp_path / "models.yaml").is_file()
    assert (tmp_path / "ATTRIBUTION.json").is_file()


@pytest.mark.integration
def test_prepare_model_skips_multi_mesh_files(tmp_path):
    # Imports bpy, so only integration runs pay for it.
    from telekinesis.illusion.asset_preparation.prepare import prepare_model

    single = trimesh.Scene()
    single.add_geometry(trimesh.creation.box(extents=(1.0, 2.0, 4.0)))
    single.export(tmp_path / "single.glb")
    multi = trimesh.Scene()
    multi.add_geometry(trimesh.creation.box(extents=(1.0, 1.0, 1.0)))
    multi.add_geometry(
        trimesh.creation.box(extents=(1.0, 1.0, 1.0)),
        transform=trimesh.transformations.translation_matrix((3.0, 0.0, 0.0)),
    )
    multi.export(tmp_path / "multi.glb")

    prepared = prepare_model(
        tmp_path / "single.glb", tmp_path / "out" / "single.glb", 0.1
    )
    skipped = prepare_model(
        tmp_path / "multi.glb", tmp_path / "out" / "multi.glb", 0.1
    )

    assert max(prepared.dimensions) == pytest.approx(0.1)
    assert skipped is None
    assert not (tmp_path / "out" / "multi.glb").exists()
