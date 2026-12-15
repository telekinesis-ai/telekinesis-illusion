"""Central index of the raw and processed assets of all sources.

The index is a JSON Lines file with one record per asset of a source. It
tells which raw assets are available and whether they are processed, without
opening any model file. Each record holds these fields:

- ``source``, ``asset_id``: the source name and the asset ID within it.
- ``category_id``: model ID of the asset's raw file, from the ID list
  ``model_ids.jsonl`` of the asset root. Use it as the ``category_id`` of the
  model in the worker config.
- ``name``, ``source_category``, ``license``, ``author``, ``author_url``,
  ``source_url``: what the asset is and its attribution. ``source_category``
  is the category given by the source. ``license`` is an SPDX identifier.
- ``source_version``: version of the asset in its source.
- ``raw_path``, ``raw_bytes``, ``raw_sha256``: the downloaded raw file,
  relative to the asset root, its size and its SHA-256 checksum.
- ``status``: ``"raw"`` if the asset is downloaded but not processed,
  ``"processed"`` if its processed model exists, or ``"rejected"`` if it
  failed validation or conversion.
- ``reason``: why the asset was rejected; ``None`` otherwise.
- ``processing_version``: version of the processing that produced
  ``status``.
- ``processed_path``, ``processed_sha256``, ``face_count``,
  ``dimensions_m``: the processed GLB file relative to the asset root, its
  SHA-256 checksum, its face count and its bounding box size along X, Y and
  Z in meters; ``None`` unless processed.
- ``updated_at``: UTC time of the last change, in ISO 8601 format.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from telekinesis.illusion.asset_preparation.abc import state

RAW = "raw"
PROCESSED = "processed"
REJECTED = "rejected"


class AssetIndex:
    """The asset records of an index file, held in memory.

    Changes are written to the file only by ``save``.

    Example:
        index = AssetIndex(Path("E:/assets/index.jsonl"))
        model_paths = {
            record["category_id"]: record["processed_path"]
            for record in index.records(status="processed")
        }
    """

    def __init__(self, path: Path) -> None:
        """Read the index file.

        Args:
            path: The index file. A missing file is an empty index.
        """
        self.path = path
        self._records = {}
        if path.exists():
            for record in state.read_jsonl(path):
                self._records[(record["source"], record["asset_id"])] = record

    def get(self, source: str, asset_id: str) -> dict[str, Any] | None:
        """Return the record of an asset, or ``None`` if it is not indexed."""
        return self._records.get((source, asset_id))

    def records(
        self, source: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        """Return the records that match the given source and status.

        Args:
            source: Only records of this source; ``None`` matches all.
            status: Only records with this status; ``None`` matches all.

        Returns:
            The matching records, sorted by source and asset ID.
        """
        return [
            record
            for _, record in sorted(self._records.items())
            if (source is None or record["source"] == source)
            and (status is None or record["status"] == status)
        ]

    def update(self, record: Mapping[str, Any]) -> None:
        """Add the record of an asset, replacing its previous record.

        Args:
            record: The record; it must hold ``source`` and ``asset_id``.
        """
        self._records[(record["source"], record["asset_id"])] = dict(record)

    def save(self) -> None:
        """Write all records to the index file atomically."""
        state.write_jsonl(self.path, self.records())
