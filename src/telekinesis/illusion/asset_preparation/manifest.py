"""Write the attribution of the processed assets of a source."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ATTRIBUTION_FILE = "ATTRIBUTION.json"


def write_attribution(
    output_dir: str | Path,
    root: str | Path,
    records: Sequence[Mapping[str, Any]],
    dataset_attribution: Mapping[str, Any],
) -> None:
    """Write ``ATTRIBUTION.json`` for processed assets.

    The file lists the dataset attribution and the author, source and license
    of each model, as CC-BY requires. Model file paths are relative to
    ``output_dir``.

    Args:
        output_dir: Directory the file is written to; it is created if
            missing.
        root: Asset root that the ``processed_path`` of each record is
            relative to.
        records: Index records of processed assets, as written by
            ``AssetIndex``.
        dataset_attribution: Name, URL, license, citation and notice of the
            dataset the assets come from.

    Raises:
        ValueError: If a processed model is not inside output_dir.
    """
    output_dir = Path(output_dir)
    attributions = [
        {
            "file": (Path(root) / record["processed_path"])
            .relative_to(output_dir)
            .as_posix(),
            "uid": record["asset_id"],
            "name": record["name"],
            "author": record["author"],
            "author_url": record["author_url"],
            "source_url": record["source_url"],
            "license": record["license"],
        }
        for record in records
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ATTRIBUTION_FILE).open("w", encoding="utf-8") as file:
        json.dump(
            {"dataset": dict(dataset_attribution), "assets": attributions},
            file,
            indent=2,
            ensure_ascii=False,
        )
