"""Tests of the Objaverse selection and manifest, without network or bpy."""

import json

import pytest
import yaml

from telekinesis.illusion.asset_preparation import objaverse_source
from telekinesis.illusion.asset_preparation.manifest import write_manifest
from telekinesis.illusion.asset_preparation.objaverse_source import (
    ObjaverseSelection,
    select_assets,
)


def _metadata(
    name: str = "object",
    license_slug: str = "by",
    tags: tuple[str, ...] = (),
    face_count: int = 100,
    animation_count: int = 0,
    age_restricted: bool = False,
) -> dict:
    """Return Objaverse metadata with the fields the selection reads."""
    return {
        "name": name,
        "license": license_slug,
        "tags": [{"name": tag, "slug": tag} for tag in tags],
        "faceCount": face_count,
        "animationCount": animation_count,
        "isAgeRestricted": age_restricted,
        "user": {
            "displayName": "Author",
            "username": "author",
            "profileUrl": "https://sketchfab.com/author",
        },
        "viewerUrl": f"https://sketchfab.com/3d-models/{name}",
    }


_ANNOTATIONS = {
    "cc0": _metadata("Red Mug", "cc0"),
    "by": _metadata("Blue mug", "by", tags=("kitchen",)),
    "nc": _metadata("Mug NC", "by-nc"),
    "sa": _metadata("Mug SA", "by-sa"),
    "noai": _metadata("Mug noai", "by", tags=("noai",)),
    "adult": _metadata("Mug adult", "by", age_restricted=True),
    "animated": _metadata("Mug animated", "cc0", animation_count=2),
    "heavy": _metadata("Mug heavy", "by", face_count=10_000),
    "bottle": _metadata("Glass bottle", "cc0", tags=("kitchen",)),
    "mugshot": _metadata("Mugshot", "cc0"),
}
_LVIS = {
    "mug": ["by", "cc0", "nc", "sa", "noai", "adult", "animated", "heavy"],
    "bottle": ["bottle"],
}


def _uids(assets) -> list[str]:
    return [asset.uid for asset in assets]


def test_lvis_query_keeps_only_commercially_usable_objects():
    selection = ObjaverseSelection(lvis_categories=["mug"])

    assets = select_assets(selection, _LVIS, _ANNOTATIONS)

    assert _uids(assets) == ["by", "cc0", "heavy"]
    assert {asset.category for asset in assets} == {"mug"}
    assert {asset.license for asset in assets} == {"CC0-1.0", "CC-BY-4.0"}


def test_limits_exclude_heavy_and_include_animated_objects():
    selection = ObjaverseSelection(
        lvis_categories=["mug"], max_face_count=1000, allow_animated=True
    )

    assets = select_assets(selection, _LVIS, _ANNOTATIONS)

    assert _uids(assets) == ["animated", "by", "cc0"]


def test_keyword_matches_tags_and_whole_words_of_names():
    assert _uids(
        select_assets(ObjaverseSelection(keywords=["MUG"]), _LVIS, _ANNOTATIONS)
    ) == ["by", "cc0", "heavy"]
    kitchen = select_assets(
        ObjaverseSelection(keywords=["kitchen"]), _LVIS, _ANNOTATIONS
    )
    assert _uids(kitchen) == ["bottle", "by"]
    assert {asset.category for asset in kitchen} == {"kitchen"}


def test_explicit_uids_use_lvis_category_and_skip_unusable():
    selection = ObjaverseSelection(uids=["bottle", "mugshot", "nc", "missing"])

    assets = select_assets(selection, _LVIS, _ANNOTATIONS)

    assert [(asset.uid, asset.category) for asset in assets] == [
        ("bottle", "bottle"),
        ("mugshot", objaverse_source.UNCATEGORIZED),
    ]


def test_object_matched_twice_keeps_first_category():
    selection = ObjaverseSelection(
        lvis_categories=["mug"], keywords=["kitchen"]
    )

    assets = select_assets(selection, _LVIS, _ANNOTATIONS)

    categories = {asset.uid: asset.category for asset in assets}
    assert categories["by"] == "mug"
    assert categories["bottle"] == "kitchen"


def test_sampling_is_reproducible_for_a_seed():
    annotations = {f"uid{i:02d}": _metadata(f"mug {i}") for i in range(30)}
    lvis = {"mug": sorted(annotations)}

    def sample(seed: int) -> list[str]:
        selection = ObjaverseSelection(
            lvis_categories=["mug"], max_per_query=5, seed=seed
        )
        return _uids(select_assets(selection, lvis, annotations))

    assert sample(0) == sample(0)
    assert len(sample(0)) == 5
    assert sample(0) != sample(1)


def test_unknown_lvis_category_is_rejected():
    with pytest.raises(ValueError, match="Unknown LVIS category"):
        select_assets(
            ObjaverseSelection(lvis_categories=["Mug"]), _LVIS, _ANNOTATIONS
        )


def test_selection_requires_a_query():
    with pytest.raises(ValueError, match="At least one"):
        ObjaverseSelection()


def test_count_licenses_counts_slugs_of_known_objects():
    counts = objaverse_source.count_licenses(
        [*_LVIS["mug"], "missing"], _ANNOTATIONS
    )

    assert counts == {"by": 4, "cc0": 2, "by-nc": 1, "by-sa": 1}


def test_write_manifest_writes_model_configs_and_attribution(tmp_path):
    assets = select_assets(
        ObjaverseSelection(lvis_categories=["mug", "bottle"]),
        _LVIS,
        _ANNOTATIONS,
    )
    prepared = [
        (asset, tmp_path / "models" / f"{asset.uid}.glb") for asset in assets
    ]

    write_manifest(tmp_path, prepared)

    models = yaml.safe_load((tmp_path / "models.yaml").read_text())["models"]
    assert models[0] == {
        "model_path": "models/by.glb",
        "model_name": "mug_by",
        "category_name": "mug",
        "category_id": 1,
        "material_preprocessing": "preserve",
    }
    assert [model["category_id"] for model in models] == [1, 1, 1, 2]
    attribution = json.loads((tmp_path / "ATTRIBUTION.json").read_text())
    assert attribution["dataset"]["license"] == "ODC-By-1.0"
    assert attribution["assets"][0]["author"] == "Author"
    assert attribution["assets"][0]["license"] == "CC-BY-4.0"
