"""Download, validate, convert and index the assets of one source.

An asset source, such as Google Scanned Objects or ABC, selects a chunk
of its assets, downloads them, and converts each into a normalized GLB file.
All sources share one asset root:

    <root>/index.jsonl                      the index of all sources
    <root>/model_ids.jsonl                  the model ID of each raw file
    <root>/raw/<source>/<raw file>          downloaded raw files
    <root>/processed/<source>/<id>.glb      processed models
    <root>/processed/<source>/ATTRIBUTION.json
"""

import abc
import collections
import dataclasses
import datetime
import hashlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from concurrent import futures
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from loguru import logger
from tqdm import tqdm

from telekinesis.illusion.asset_preparation import index as asset_index
from telekinesis.illusion.asset_preparation import manifest, model_ids

if TYPE_CHECKING:
    # prepare imports bpy, which only the conversion needs.
    from telekinesis.illusion.asset_preparation import prepare

INDEX_FILE = "index.jsonl"
MODEL_IDS_FILE = "model_ids.jsonl"

# Category of assets whose source gives no category.
UNCATEGORIZED = "uncategorized"


class InvalidAssetError(Exception):
    """A raw asset that cannot be converted, with the reason as message."""


@dataclasses.dataclass(frozen=True)
class AssetEntry:
    """An asset selected from a source, with its attribution.

    Attributes:
        asset_id: ID of the asset within its source. It names the raw and
            processed files, so it must be a valid file name.
        name: Name of the asset given by its source.
        source_category: Category of the asset given by its source.
        license: SPDX license identifier, e.g. ``"CC-BY-4.0"``.
        author: Display name of the author.
        author_url: Profile URL of the author; empty if unknown.
        source_url: Web page of the asset.
        source_version: Version of the asset in its source. A changed version
            downloads and processes the asset again.
    """

    asset_id: str
    name: str
    source_category: str
    license: str
    author: str
    author_url: str
    source_url: str
    source_version: str


class AssetSource(abc.ABC):
    """A source of assets, prepared in a fixed order of steps.

    ``run`` selects the assets, downloads the missing raw files, converts
    each new or changed asset into a GLB file, records every asset in the
    index with the model ID of its raw file, and writes the attribution of
    the processed models.

    An asset is converted again only if its raw file, its source version or
    the ``processing_version`` of the source changed. Assets that failed
    before are not retried until one of these changes.

    Implementations set the class attributes and implement the abstract
    methods.

    Attributes:
        name: Name of the source and of its raw and processed folders.
        processing_version: Version of the conversion. Increase it when the
            conversion changes, so that processed assets are converted again.
        dataset_attribution: Name, URL, license, citation and notice of the
            dataset, written to ``ATTRIBUTION.json``.
    """

    name: str
    processing_version: int
    dataset_attribution: Mapping[str, Any]

    @abc.abstractmethod
    def list_assets(self, client: httpx.Client) -> list[AssetEntry]:
        """Select the assets of this run with their metadata.

        Called once, first. Only assets whose license allows the intended
        use may be returned.

        Args:
            client: HTTP client for metadata requests.

        Returns:
            The selected assets, each asset once.
        """

    @abc.abstractmethod
    def raw_file_name(self, entry: AssetEntry) -> str:
        """Return the file name of an asset's raw file, e.g. ``"<id>.zip"``.

        The name must be unique within the source.
        """

    @abc.abstractmethod
    def download_asset(
        self, entry: AssetEntry, path: Path, client: httpx.Client
    ) -> None:
        """Download the raw file of an asset.

        Called from several threads at once, for every asset whose raw file
        is missing or whose source version changed. The file at ``path`` is
        moved into the raw folder only after this method returns, so a
        failed download leaves no partial raw file.

        Args:
            entry: The asset.
            path: File to write the raw file to. Its directory exists.
            client: HTTP client, shared by the threads.

        Raises:
            httpx.HTTPError: If the download fails. The asset is skipped.
        """

    @abc.abstractmethod
    def convert_asset(
        self, raw_path: Path, output_path: Path
    ) -> "prepare.PreparedModel | None":
        """Validate a raw file and convert it into a normalized GLB file.

        Called once per asset to convert, one asset at a time, usually by
        passing the model file to ``prepare.prepare_model``.

        Args:
            raw_path: The downloaded raw file.
            output_path: The GLB file to write.

        Returns:
            The prepared model, or ``None`` if the model holds no mesh,
            several mesh objects or only a degenerate mesh.

        Raises:
            InvalidAssetError: If the raw file fails a check of the source,
                with the reason as message.
        """

    def run(self, root: Path, workers: int = 4) -> dict[str, int]:
        """Prepare the selected assets and update the index.

        Newly downloaded or changed assets are first indexed as ``"raw"``.
        A raw file that is not yet in the ID list gets the next unused model
        ID. The ID list and the index are saved after the downloads, and the
        index again after the conversions, also if the run is interrupted,
        so finished assets are not converted again.

        Args:
            root: Asset root; missing folders are created.
            workers: Number of parallel downloads.

        Returns:
            The number of selected assets per index status. Assets whose
            download failed and that have no earlier raw file are counted
            as ``"missing"``.

        Raises:
            httpx.HTTPError: If the assets cannot be listed.
            ValueError: If the ID list holds a model ID or raw file checksum
                more than once.
        """
        root = Path(root)
        raw_dir = root / "raw" / self.name
        processed_dir = root / "processed" / self.name
        raw_dir.mkdir(parents=True, exist_ok=True)
        index = asset_index.AssetIndex(root / INDEX_FILE)
        ids = model_ids.ModelIdList(root / MODEL_IDS_FILE)
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            entries = self.list_assets(client)
            logger.info(f"Selected {len(entries)} {self.name} assets.")
            to_download = []
            for entry in entries:
                previous = index.get(self.name, entry.asset_id)
                if not (raw_dir / self.raw_file_name(entry)).is_file() or (
                    previous is not None
                    and previous["source_version"] != entry.source_version
                ):
                    to_download.append(entry)
            self._download_all(to_download, raw_dir, client, workers)

        counts = collections.Counter()
        to_convert = []
        for entry in entries:
            raw_path = raw_dir / self.raw_file_name(entry)
            if not raw_path.is_file():
                counts["missing"] += 1
                continue
            record = self._index_raw_asset(
                entry, raw_path, processed_dir, root, index, ids
            )
            if record["status"] == asset_index.RAW:
                to_convert.append((entry, raw_path))
            else:
                counts[record["status"]] += 1
        # Saved first, so that the index never holds an unsaved model ID.
        ids.save()
        index.save()

        try:
            for entry, raw_path in tqdm(
                to_convert, desc=f"Converting {self.name}"
            ):
                record = self._convert_and_index(
                    entry, raw_path, processed_dir, root, index
                )
                counts[record["status"]] += 1
        finally:
            index.save()
        manifest.write_attribution(
            processed_dir,
            root,
            index.records(source=self.name, status=asset_index.PROCESSED),
            self.dataset_attribution,
        )
        logger.info(
            f"{self.name}: {dict(sorted(counts.items()))}; index "
            f"'{index.path}'."
        )
        return dict(counts)

    def _download_all(
        self,
        entries: Sequence[AssetEntry],
        raw_dir: Path,
        client: httpx.Client,
        workers: int,
    ) -> None:
        """Download the raw files of the given assets in parallel.

        Each file is written to a temporary file in ``raw_dir`` and moved
        into place when complete. Failed downloads are logged.
        """

        def download(entry: AssetEntry) -> None:
            destination = raw_dir / self.raw_file_name(entry)
            with tempfile.TemporaryDirectory(dir=raw_dir) as temp_dir:
                download_path = Path(temp_dir) / destination.name
                self.download_asset(entry, download_path, client)
                os.replace(download_path, destination)

        with futures.ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = {
                executor.submit(download, entry): entry for entry in entries
            }
            for job in tqdm(
                futures.as_completed(jobs),
                total=len(jobs),
                desc=f"Downloading {self.name}",
            ):
                try:
                    job.result()
                except httpx.HTTPError as error:
                    logger.warning(
                        f"Failed to download '{jobs[job].asset_id}': {error}"
                    )

    def _index_raw_asset(
        self,
        entry: AssetEntry,
        raw_path: Path,
        processed_dir: Path,
        root: Path,
        index: asset_index.AssetIndex,
        ids: model_ids.ModelIdList,
    ) -> dict[str, Any]:
        """Index an asset as ``"raw"`` unless its processing is up to date.

        The processing is up to date if the asset was processed or rejected
        from the same raw file, source version and processing version, and
        its processed model, if any, still exists. The record always holds
        the model ID that ``ids`` gives the raw file, also if the record was
        indexed with another ID list.

        Returns:
            The index record of the asset.
        """
        raw_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        category_id = ids.category_id(raw_sha256, self.name, entry.asset_id)
        previous = index.get(self.name, entry.asset_id)
        if (
            previous is not None
            and previous["raw_sha256"] == raw_sha256
            and previous["source_version"] == entry.source_version
            and previous["processing_version"] == self.processing_version
            and (
                previous["status"] == asset_index.REJECTED
                or (
                    previous["status"] == asset_index.PROCESSED
                    and (root / previous["processed_path"]).is_file()
                )
            )
        ):
            if previous["category_id"] != category_id:
                previous = {
                    **previous,
                    "category_id": category_id,
                    "updated_at": _utc_now(),
                }
                index.update(previous)
            return previous
        record = {
            "source": self.name,
            "category_id": category_id,
            **dataclasses.asdict(entry),
            "raw_path": raw_path.relative_to(root).as_posix(),
            "raw_bytes": raw_path.stat().st_size,
            "raw_sha256": raw_sha256,
            "status": asset_index.RAW,
            "reason": None,
            "processing_version": None,
            "processed_path": None,
            "processed_sha256": None,
            "face_count": None,
            "dimensions_m": None,
            "updated_at": _utc_now(),
        }
        # A processed model of an older raw file or processing is outdated.
        (processed_dir / f"{entry.asset_id}.glb").unlink(missing_ok=True)
        index.update(record)
        return record

    def _convert_and_index(
        self,
        entry: AssetEntry,
        raw_path: Path,
        processed_dir: Path,
        root: Path,
        index: asset_index.AssetIndex,
    ) -> dict[str, Any]:
        """Convert a raw asset and record the result in its index record.

        Returns:
            The updated index record of the asset.
        """
        record = dict(index.get(self.name, entry.asset_id))
        reason = None
        try:
            prepared = self.convert_asset(
                raw_path, processed_dir / f"{entry.asset_id}.glb"
            )
        except InvalidAssetError as error:
            prepared = None
            reason = str(error)
        if prepared is None:
            reason = reason or (
                "holds no mesh, several mesh objects or only a degenerate mesh"
            )
            logger.warning(f"Rejected '{entry.asset_id}': {reason}.")
            record.update(status=asset_index.REJECTED, reason=reason)
        else:
            record.update(
                status=asset_index.PROCESSED,
                processed_path=prepared.path.relative_to(root).as_posix(),
                processed_sha256=hashlib.sha256(
                    prepared.path.read_bytes()
                ).hexdigest(),
                face_count=prepared.face_count,
                dimensions_m=list(prepared.dimensions),
            )
        record.update(
            processing_version=self.processing_version, updated_at=_utc_now()
        )
        index.update(record)
        return record


def _utc_now() -> str:
    """Return the current UTC time in ISO 8601 format, to the second."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )
