"""Download Google Scanned Objects and prepare them.

Downloads the CC-BY 4.0 models of Google Scanned Objects from Gazebo Fuel, all
of them or one page of the listing, converts each to a GLB file that keeps its real size, and records every model
in the asset index with its model ID:

    <root>/raw/gso/<name>.zip           downloaded Fuel archives
    <root>/processed/gso/<name>.glb     prepared models
    <root>/processed/gso/ATTRIBUTION.json
    <root>/index.jsonl                  status of every asset of all sources
    <root>/model_ids.jsonl              model ID of every raw file

Reference the prepared models in a worker config's 'models' section, by path
relative to 'dataset.asset_directory' or by absolute path, with the model's
'category_id' from the index. Models that are already prepared are skipped.
To use the model IDs of a shared ID list, copy its model_ids.jsonl into the
root before the first run.

Examples:
    All models:
        python -m telekinesis.illusion.scripts.prepare_gso_assets \
            --root E:/assets
    A small chunk:
        python -m telekinesis.illusion.scripts.prepare_gso_assets \
            --root E:/assets --page 1 --page-size 5
"""

import argparse
from pathlib import Path

from telekinesis.illusion.asset_preparation import gso_source


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--page",
        type=int,
        default=None,
        help="Page of the listing, from 1; all pages if omitted.",
    )
    parser.add_argument(
        "--page-size", type=int, default=100, help="Models per page, <= 100."
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    gso_source.GsoSource(args.page, args.page_size).run(args.root, args.workers)


if __name__ == "__main__":
    main()
