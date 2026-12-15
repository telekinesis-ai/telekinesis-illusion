"""Sample a floor-drop worker config from prepared ABC and GSO models.

Picks random processed models of ABC and Google Scanned Objects from the
asset index and adds them to a template config as parts, each labeled with
its model ID from the index as 'category_id'. The worker drops instances of
them onto a floor. Google Scanned Objects keep their scanned materials; ABC
models get procedural metal from the template's 'cad_metal' randomizer.

The sampled models are referenced by absolute path under the asset root. The
floor, HDRIs and textures come from the config's 'dataset.asset_directory'.

Run the written config with a worker, for example:
    python -m telekinesis.illusion.examples.generate_synthetic_data_with_bin_picking_worker \\
        --config-file floor_drop.yaml

Example:
    python -m telekinesis.illusion.scripts.sample_floor_drop_config \\
        --root E:/assets --output floor_drop.yaml --seed 1
"""

import argparse
from pathlib import Path
import random

from loguru import logger
import yaml

from telekinesis.illusion.asset_preparation import index


def main():
    """Sample the models and write the worker config."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Asset root that holds index.jsonl and the prepared models.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Config file to write."
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=(
            Path(__file__).resolve().parent.parent
            / "examples"
            / "configs"
            / "floor_drop_bop_template.yaml"
        ),
        help="Config the sampled models are added to (default: %(default)s).",
    )
    parser.add_argument("--num-abc", type=int, default=5)
    parser.add_argument("--num-gso", type=int, default=5)
    parser.add_argument(
        "--instances",
        type=int,
        nargs=2,
        default=[15, 30],
        metavar=("MIN", "MAX"),
        help="Range of instances of each model per scene (default: 15 30).",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed of the model sampling."
    )
    args = parser.parse_args()

    asset_index = index.AssetIndex(args.root / "index.jsonl")
    rng = random.Random(args.seed)
    with open(args.template, encoding="utf-8") as file:
        worker_config = yaml.safe_load(file)
    part_counts = worker_config["randomizers"]["instance"]["part"]["counts"]

    for source, count in (("abc", args.num_abc), ("gso", args.num_gso)):
        records = asset_index.records(source=source, status=index.PROCESSED)
        if len(records) < count:
            raise ValueError(
                f"{count} {source} models requested, but the index "
                f"'{asset_index.path}' has only {len(records)} processed."
            )
        for record in rng.sample(records, count):
            model_name = f"{source}_{record['asset_id']}"
            model_config = {
                "model_name": model_name,
                "model_path": (args.root / record["processed_path"])
                .resolve()
                .as_posix(),
                "groups": ["part", source],
                "category_name": model_name,
                "category_id": record["category_id"],
                "active_in_simulation": True,
                "collision_shape": "CONVEX_HULL",
            }
            if source == "gso":
                # Preprocessing replaces a single UV layer with a projection,
                # which scrambles the scanned texture, so the scans are used
                # as prepared: own UVs, textures and normals.
                model_config["preprocess_model"] = False
            else:
                # Placeholder materials, replaced by the metal randomizer.
                model_config["shading"] = "AUTO_SMOOTH"
                model_config["material_preprocessing"] = "replace"
            worker_config["models"].append(model_config)
            part_counts[model_name] = list(args.instances)
            logger.info(
                f"{model_name}: category_id {record['category_id']}, "
                f"{record['processed_path']}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as file:
        yaml.safe_dump(worker_config, file, sort_keys=False)
    logger.info(f"Wrote {args.output}.")


if __name__ == "__main__":
    main()
