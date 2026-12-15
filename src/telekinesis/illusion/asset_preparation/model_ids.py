"""The model IDs of all raw assets, shared by everyone who uses the assets.

The ID list is a JSON Lines file that gives every distinct raw file a model
ID. Each entry holds these fields:

- ``category_id``: the model ID, unique within the list. IDs count up from
  1; 0 is the background. Use it as the ``category_id`` of the model in the
  worker config, which the BOP export writes as ``obj_id``.
- ``raw_sha256``: SHA-256 checksum of the raw file the ID belongs to, unique
  within the list.
- ``source``, ``asset_id``: the source name and the asset ID within it,
  where the raw file was first found.
- ``added_at``: UTC time the entry was added, in ISO 8601 format.

Entries are only added, never changed or removed. A raw file gets the ID of
the entry with its checksum, so users who share the same list label the same
model with the same ID. A changed raw file, for example a new version of an
asset, is a different model and gets a new ID.
"""

import datetime
from pathlib import Path

from telekinesis.illusion.asset_preparation.abc import state


class ModelIdList:
    """The entries of an ID list file, held in memory.

    New entries are written to the file only by ``save``.

    Example:
        model_ids = ModelIdList(Path("E:/assets/model_ids.jsonl"))
        category_id = model_ids.category_id(raw_sha256, "gso", "Bowl")
        model_ids.save()
    """

    def __init__(self, path: Path) -> None:
        """Read the ID list file.

        Args:
            path: The ID list file. A missing file is an empty list.

        Raises:
            ValueError: If the file holds a ``category_id`` or a
                ``raw_sha256`` more than once.
        """
        self.path = path
        entries = state.read_jsonl(path) if path.exists() else []
        self._entries = {entry["raw_sha256"]: entry for entry in entries}
        category_ids = {entry["category_id"] for entry in entries}
        if not len(entries) == len(self._entries) == len(category_ids):
            raise ValueError(
                f"ID list '{path}' holds a category_id or raw_sha256 more "
                "than once."
            )
        self._next_category_id = max(category_ids, default=0) + 1

    def category_id(self, raw_sha256: str, source: str, asset_id: str) -> int:
        """Return the model ID of a raw file, adding an entry if it is new.

        Args:
            raw_sha256: SHA-256 checksum of the raw file.
            source: Name of the source of the raw file.
            asset_id: ID of the asset within its source.

        Returns:
            The ID of the entry with this checksum, or the next unused ID if
            there is none.
        """
        entry = self._entries.get(raw_sha256)
        if entry is None:
            entry = {
                "category_id": self._next_category_id,
                "raw_sha256": raw_sha256,
                "source": source,
                "asset_id": asset_id,
                "added_at": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(timespec="seconds"),
            }
            self._entries[raw_sha256] = entry
            self._next_category_id += 1
        return entry["category_id"]

    def save(self) -> None:
        """Write all entries to the ID list file atomically, sorted by ID."""
        state.write_jsonl(
            self.path,
            sorted(self._entries.values(), key=lambda e: e["category_id"]),
        )
