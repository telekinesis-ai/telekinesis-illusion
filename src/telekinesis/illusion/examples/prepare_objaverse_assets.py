"""Download commercially usable Objaverse models and prepare them.

Selects CC0 and CC-BY objects of Objaverse 1.0 by LVIS category, keyword or
UID, downloads them, normalizes each to a target size, and writes the ones
that hold exactly one mesh object (models with several mesh objects are not
supported and are skipped):

    <output>/models/<uid>.glb   normalized models
    <output>/models.yaml        'models' entries for a config, with paths
                                relative to <output>
    <output>/ATTRIBUTION.json   author, source and license of each model

Use <output> as the config's 'dataset.asset_directory' to load the models.
With --stats, only the license counts of the queries are printed.

Example:
    python -m telekinesis.illusion.examples.prepare_objaverse_assets \
        --lvis mug bottle --max-per-query 5 --target-size 0.1
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.illusion.asset_preparation import objaverse_source
from telekinesis.illusion.asset_preparation.manifest import write_manifest
from telekinesis.illusion.asset_preparation.prepare import prepare_model


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--lvis", nargs="+", default=[], metavar="CATEGORY")
    parser.add_argument("--keywords", nargs="+", default=[], metavar="WORD")
    parser.add_argument("--uids", nargs="+", default=[], metavar="UID")
    parser.add_argument(
        "--max-per-query",
        type=int,
        default=None,
        help="Largest number of objects per LVIS category or keyword.",
    )
    parser.add_argument("--max-face-count", type=int, default=None)
    parser.add_argument("--allow-animated", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-size",
        type=float,
        default=0.1,
        help="Largest dimension of each prepared model in meters.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("assets/objaverse"))
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print the license counts of each query and exit.",
    )
    args = parser.parse_args()

    selection = objaverse_source.ObjaverseSelection(
        lvis_categories=args.lvis,
        keywords=args.keywords,
        uids=args.uids,
        max_per_query=args.max_per_query,
        seed=args.seed,
        max_face_count=args.max_face_count,
        allow_animated=args.allow_animated,
    )
    lvis = objaverse_source.load_lvis_annotations()
    annotations = objaverse_source.load_selection_annotations(selection, lvis)

    if args.stats:
        candidates = objaverse_source.query_candidates(
            selection, lvis, annotations
        )
        for query, uids in candidates.items():
            counts = objaverse_source.count_licenses(uids, annotations)
            allowed = sum(
                counts[slug] for slug in objaverse_source.ALLOWED_LICENSES
            )
            print(
                f"{query}: {allowed} of {len(uids)} objects have an allowed "
                f"license, {dict(counts)}"
            )
        return

    assets = objaverse_source.select_assets(selection, lvis, annotations)
    logger.info(f"Selected {len(assets)} Objaverse objects.")
    downloaded = objaverse_source.download_assets(assets, args.workers)

    prepared = []
    for asset in assets:
        if asset.uid not in downloaded:
            continue
        result = prepare_model(
            downloaded[asset.uid],
            args.output / "models" / f"{asset.uid}.glb",
            args.target_size,
        )
        if result is not None:
            prepared.append((asset, result.path))
    args.output.mkdir(parents=True, exist_ok=True)
    write_manifest(args.output, prepared)
    logger.info(
        f"Prepared {len(prepared)} of {len(assets)} models in '{args.output}'."
    )


if __name__ == "__main__":
    main()
