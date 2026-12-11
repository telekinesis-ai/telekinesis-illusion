"""Write the model list and attribution of prepared Objaverse assets."""

import json
from collections.abc import Sequence
from pathlib import Path

import yaml

from telekinesis.illusion import config
from telekinesis.illusion.asset_preparation.objaverse_source import (
    ObjaverseAsset,
)

MODELS_FILE = "models.yaml"
ATTRIBUTION_FILE = "ATTRIBUTION.json"

_DATASET_ATTRIBUTION = {
    "name": "Objaverse 1.0",
    "url": "https://objaverse.allenai.org/",
    "license": "ODC-By-1.0",
    "citation": (
        "Deitke et al., Objaverse: A Universe of Annotated 3D Objects, "
        "CVPR 2023."
    ),
    "notice": (
        "The models were obtained from Objaverse 1.0, which is licensed "
        "under ODC-By v1.0. Each model is licensed by its author under the "
        "license listed with it."
    ),
}


def write_manifest(
    output_dir: str | Path,
    prepared: Sequence[tuple[ObjaverseAsset, Path]],
) -> None:
    """Write the model configs and the attribution of prepared assets.

    ``models.yaml`` holds a ``models`` list of model configs whose paths are
    relative to ``output_dir``, so ``output_dir`` can serve as a config's
    asset directory. Categories get IDs from 1 in order of first appearance.
    ``ATTRIBUTION.json`` lists the author, source and license of each model,
    as CC-BY requires.

    Args:
        output_dir: Directory the files are written to.
        prepared: Each asset with its prepared model file inside output_dir.

    Raises:
        ValueError: If a model file is not inside output_dir.
    """
    output_dir = Path(output_dir)
    category_ids = {}
    models = []
    attributions = []
    for asset, path in prepared:
        relative_path = Path(path).relative_to(output_dir).as_posix()
        category_id = category_ids.setdefault(
            asset.category, len(category_ids) + 1
        )
        entry = {
            "model_path": relative_path,
            "model_name": f"{asset.category}_{asset.uid}",
            "category_name": asset.category,
            "category_id": category_id,
            "material_preprocessing": "preserve",
        }
        # Validates the entry the way a config file is validated.
        config.ModelConfig.from_dict(entry)
        models.append(entry)
        attributions.append(
            {
                "file": relative_path,
                "uid": asset.uid,
                "name": asset.name,
                "author": asset.author,
                "author_url": asset.author_url,
                "source_url": asset.source_url,
                "license": asset.license,
            }
        )

    with (output_dir / MODELS_FILE).open("w", encoding="utf-8") as file:
        yaml.safe_dump({"models": models}, file, sort_keys=False)
    with (output_dir / ATTRIBUTION_FILE).open("w", encoding="utf-8") as file:
        json.dump(
            {"dataset": _DATASET_ATTRIBUTION, "assets": attributions},
            file,
            indent=2,
            ensure_ascii=False,
        )
