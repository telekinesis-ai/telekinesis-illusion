"""Open a generated COCO, YOLO or BOP dataset in the interactive viewer."""

import argparse
from pathlib import Path


def main() -> None:
    """Detect the dataset layout of the given directory and open its viewer.

    Accepted directories, for every format:

    - BOP: the exported dataset (dataset_bop), one of its train, val or test
      splits, the shards directory or a single shard. BOP data is recognized
      by scene directories containing scene_gt.json.
    - COCO: the exported dataset (dataset_coco), one of its train, valid or
      test splits, the shards directory or a single shard.
    - YOLO: the exported dataset (dataset_yolo, with data.yaml) or one of
      its splits (images/<split> or labels/<split>).

    The viewer opens with all images of the directory. When it holds several
    splits or shards, a selector restricts the view to one of them.

    Raises:
        FileNotFoundError: If the directory holds no recognizable dataset.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help=(
            "Dataset, split or shard directory, for example "
            "output/<name>/instance_segmentation/dataset_yolo, "
            "output/<name>/instance_segmentation/dataset_coco/train, "
            "output/<name>/instance_segmentation/shards or "
            "output/<name>/6D_pose/dataset_bop."
        ),
    )
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_dir}"
        )

    # Deferred: the viewers need tkinter, which not every Python install has.
    from telekinesis.illusion.viewer import bop_viewer, shard_viewer

    if bop_viewer.find_bop_chunks(dataset_dir):
        bop_viewer.view_bop(
            dataset_dir, title=f"BOP Dataset - {dataset_dir.name}"
        )
        return

    shard_viewer.view_coco(dataset_dir, title=f"Dataset - {dataset_dir.name}")


if __name__ == "__main__":
    main()
