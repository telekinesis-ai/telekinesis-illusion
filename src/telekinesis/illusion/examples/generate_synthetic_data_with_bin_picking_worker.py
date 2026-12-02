"""Generate a bin-picking dataset using a YAML configuration."""

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys


def main(argv: Sequence[str] = ()) -> None:
    """Generate and merge a dataset using the selected YAML configuration.

    Args:
        argv: CLI arguments. Defaults to the example YAML with preview disabled.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-file",
        "--config_file",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "configs"
            / "connector_bin_picking_0.4.0_v2.yaml"
        ),
        help="Path to the bin-picking YAML configuration (default: %(default)s).",
    )
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Open the generated dataset in the interactive viewer.",
    )
    parser.add_argument(
        "--save-blender-scene",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Save the first rendered scene as scene_<uuid>.blend in the "
            "first shard's directory."
        ),
    )
    args = parser.parse_args(argv)

    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

    from telekinesis.illusion.workers.bin_picking_worker import BinPickingWorker

    worker = BinPickingWorker(args.config_file)
    worker.generate(save_blender_scene=args.save_blender_scene)
    worker.merge_shards(preview=args.preview)


if __name__ == "__main__":
    main(sys.argv[1:])
