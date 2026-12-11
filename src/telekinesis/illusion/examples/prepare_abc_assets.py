"""Select usable models of one chunk of the ABC CAD dataset.

Steps (run in order, each reads the previous step's state):

    meta     Download the chunk's metadata (< 1 MB), summarise every field and
             decide each model's licence status from a YAML policy. Writes
             <root>/chunks/<chunk>/report_meta.md and state/licence.jsonl.
    quality  Download the chunk's step and obj archives (several GB), read the
             units and topology of each STEP file and check each obj mesh.
             Writes report_quality.md and state/quality.jsonl.

Files go to <root>, by default ~/.cache/telekinesis/telekinesis-illusion/abc.
Logs are written to <root>/logs.

Example:
    python -m telekinesis.illusion.examples.prepare_abc_assets meta --chunk 14
"""

import argparse
import datetime
import sys
from pathlib import Path

import httpx
from loguru import logger

from telekinesis.illusion.asset_preparation.abc import (
    download,
    pipeline,
    quality,
)


def main() -> int:
    """Run the requested step and return the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    meta_parser = commands.add_parser(
        "meta", help="Inspect metadata and apply the licence policy."
    )
    quality_parser = commands.add_parser(
        "quality", help="Read STEP features and check the obj meshes."
    )
    for command in (meta_parser, quality_parser):
        command.add_argument("--chunk", type=int, required=True)
        command.add_argument("--root", type=Path, default=pipeline.DEFAULT_ROOT)
        command.add_argument(
            "--config", type=Path, default=pipeline.DEFAULT_CONFIG
        )
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="Only log the planned actions; downloads only the list files.",
        )
    meta_parser.add_argument(
        "--policy", type=Path, default=pipeline.DEFAULT_POLICY
    )
    quality_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes; default from the config.",
    )
    args = parser.parse_args()

    log_dir = args.root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.add(log_dir / f"{stamp}_{args.command}.log", level="DEBUG")

    config = pipeline.PipelineConfig.load(args.config)
    paths = pipeline.ChunkPaths(root=args.root, chunk=args.chunk)
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        try:
            if args.command == "meta":
                pipeline.run_meta_step(
                    paths, config, args.policy, client, dry_run=args.dry_run
                )
            else:
                quality.run_quality_step(
                    paths,
                    config,
                    client,
                    workers=args.workers,
                    dry_run=args.dry_run,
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
