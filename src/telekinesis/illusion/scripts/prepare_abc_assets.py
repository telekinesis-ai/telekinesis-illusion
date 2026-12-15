"""Download one chunk of the ABC CAD dataset and prepare its usable models.

ABC is published in 100 chunks of about 10,000 CAD models each. 'download'
downloads and verifies the meta, step and obj archives of a chunk (several
GB). 'prepare' requires these archives. It decides each model's licence
status, reads the units and topology of each STEP file and checks each obj
mesh, then converts the models that pass to GLB files that keep their real
size, and records every converted model in the asset index with its model ID:

    <root>/raw/abc/archives/            downloaded and verified archives
    <root>/raw/abc/lists/               download lists and checksums
    <root>/raw/abc/chunks/<chunk>/      reports and state of the chunk
    <root>/raw/abc/logs/                one log file per run
    <root>/raw/abc/<index>.obj          raw file of each converted model
    <root>/processed/abc/<index>.glb    prepared models
    <root>/processed/abc/ATTRIBUTION.json
    <root>/index.jsonl                  status of every asset of all sources
    <root>/model_ids.jsonl              model ID of every raw file

Reference the prepared models in a worker config's 'models' section, by path
relative to 'dataset.asset_directory' or by absolute path, with the model's
'category_id' from the index. Models that are already prepared are skipped,
and the quality checks resume where they stopped. To use the model IDs of a
shared ID list, copy its model_ids.jsonl into the root before the first run.
ABC models are not cleared for commercial use.

Examples:
    Download a chunk:
        python -m telekinesis.illusion.scripts.prepare_abc_assets download \
            --chunk 14 --root E:/assets
    Prepare 20 models of it:
        python -m telekinesis.illusion.scripts.prepare_abc_assets prepare \
            --chunk 14 --root E:/assets --max-models 20
"""

import argparse
import datetime
import sys
from pathlib import Path

import httpx
from loguru import logger

from telekinesis.illusion.asset_preparation import abc_source
from telekinesis.illusion.asset_preparation.abc import (
    download,
    pipeline,
    quality,
)


def main() -> int:
    """Run the requested command and return the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    download_parser = commands.add_parser(
        "download", help="Download and verify the archives of a chunk."
    )
    prepare_parser = commands.add_parser(
        "prepare",
        help="Select the usable models of a downloaded chunk and convert them.",
    )
    for command in (download_parser, prepare_parser):
        command.add_argument(
            "--chunk", type=int, required=True, help="ABC chunk, 0 to 99."
        )
        command.add_argument("--root", type=Path, required=True)
        command.add_argument(
            "--config",
            type=Path,
            default=pipeline.DEFAULT_CONFIG,
            help="Pipeline settings YAML file.",
        )
    download_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only log the archives to download; downloads only the lists.",
    )
    prepare_parser.add_argument(
        "--policy",
        type=Path,
        default=pipeline.DEFAULT_POLICY,
        help="Licence policy YAML file.",
    )
    prepare_parser.add_argument(
        "--max-models",
        type=int,
        default=None,
        help="Convert only the first passed models; all if omitted.",
    )
    prepare_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes of the quality checks; default from the config.",
    )
    args = parser.parse_args()

    paths = pipeline.ChunkPaths(
        root=args.root / "raw" / abc_source.AbcSource.name, chunk=args.chunk
    )
    log_dir = paths.root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.add(log_dir / f"{stamp}_{args.command}.log", level="DEBUG")

    config = pipeline.PipelineConfig.load(args.config)
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        try:
            if args.command == "download":
                pipeline.download_chunk(
                    paths, config, client, dry_run=args.dry_run
                )
            else:
                pipeline.run_meta_step(paths, config, args.policy, client)
                quality.run_quality_step(
                    paths, config, client, workers=args.workers
                )
                abc_source.AbcSource(paths, config, args.max_models).run(
                    args.root
                )
        except (
            FileNotFoundError,
            download.DownloadError,
            download.InsufficientDiskSpaceError,
        ) as error:
            logger.error(str(error))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
