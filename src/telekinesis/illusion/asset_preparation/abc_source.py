"""Prepare the models of one ABC chunk that passed the quality step.

The ABC dataset (https://deep-geometry.github.io/abc-dataset/) is a set of
about one million CAD models from public Onshape documents, published in 100
chunks. Each chunk is a solid 7z archive per file format; the obj archive
holds one triangulated mesh per model, in millimetres with Z up.

The models are taken from the ``quality`` step of the ABC pipeline, see
``asset_preparation/abc``. ABC models are not cleared for commercial use.
"""

import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from telekinesis.illusion.asset_preparation import source
from telekinesis.illusion.asset_preparation.abc import (
    extract,
    mesh_quality,
    pipeline,
    sources,
    state,
)

if TYPE_CHECKING:
    from telekinesis.illusion.asset_preparation import prepare


class AbcSource(source.AssetSource):
    """The models of one ABC chunk whose obj mesh passed the quality step.

    Models are selected in index order from the chunk's quality results, so
    the ``meta`` and ``quality`` steps must have run for the chunk. Their
    licence status is not checked again: every model that the quality step
    processed is selected. ABC has no categories, so every model is
    ``"uncategorized"``. The prepared models keep their real size in meters
    and are placed with their bottom at z = 0, centered on the XY origin.

    The raw file of a model is its obj file, extracted from the chunk's
    downloaded obj archive.

    Example:
        paths = pipeline.ChunkPaths(root=Path("E:/assets/raw/abc"), chunk=14)
        config = pipeline.PipelineConfig.load(pipeline.DEFAULT_CONFIG)
        AbcSource(paths, config, max_models=20).run(Path("E:/assets"))
    """

    name = "abc"
    processing_version = 1
    dataset_attribution = {
        "name": "ABC: A Big CAD Model Dataset",
        "url": "https://deep-geometry.github.io/abc-dataset/",
        "license": "Onshape Terms of Use",
        "citation": (
            "Koch et al., ABC: A Big CAD Model Dataset For Geometric Deep "
            "Learning, CVPR 2019."
        ),
        "notice": (
            "The models were obtained from the ABC dataset, which collects "
            "public Onshape documents. Each model is covered by the Onshape "
            "Terms of Use and is not cleared for commercial use. The models "
            "were converted to GLB, scaled from millimetres to meters and "
            "moved so that their bottom is at z = 0."
        ),
    }

    def __init__(
        self,
        paths: pipeline.ChunkPaths,
        config: pipeline.PipelineConfig,
        max_models: int | None = None,
    ) -> None:
        """Select the passed models of a chunk.

        Args:
            paths: Directories of the chunk in the ABC pipeline.
            config: Settings of the ABC pipeline; ``obj_scale_to_m`` gives
                the size of one obj unit.
            max_models: Largest number of models, the first in index order.
                ``None`` selects every passed model.

        Raises:
            ValueError: If max_models is not positive.
        """
        if max_models is not None and max_models < 1:
            raise ValueError(
                f"max_models: must be positive, got {max_models}."
            )
        self.paths = paths
        self.config = config
        self.max_models = max_models
        # The obj archive member of each selected model, by ABC index.
        self.obj_members: dict[str, str] = {}
        self.extraction_lock = threading.Lock()
        self.extracted = False

    def list_assets(self, client: httpx.Client) -> list[source.AssetEntry]:
        """Select the models whose obj mesh passed the quality step.

        Raises:
            FileNotFoundError: If the quality step has not run for the chunk.
        """
        if not self.paths.quality_state.exists():
            raise FileNotFoundError(
                f"'{self.paths.quality_state}' is missing; run the 'quality' "
                "step first."
            )
        records = [
            record
            for record in state.read_jsonl(self.paths.quality_state)
            if record["quality"] == mesh_quality.PASSED
        ]
        records = sorted(records, key=lambda record: record["index"])
        records = records[: self.max_models]
        self.obj_members = {record["index"]: record["obj"] for record in records}
        return [
            source.AssetEntry(
                asset_id=record["index"],
                name=str(record["attribution"].get("name") or record["index"]),
                source_category=source.UNCATEGORIZED,
                license="LicenseRef-Onshape-Terms-of-Use",
                author=str(record["attribution"].get("owner.name") or ""),
                author_url="",
                source_url=(
                    "https://cad.onshape.com/documents/"
                    f"{record['document_id']}"
                ),
                source_version=sources.VERSION,
            )
            for record in records
        ]

    def raw_file_name(self, entry: source.AssetEntry) -> str:
        """Return ``<index>.obj``."""
        return f"{entry.asset_id}.obj"

    def download_asset(
        self, entry: source.AssetEntry, path: Path, client: httpx.Client
    ) -> None:
        """Copy the model's obj file out of the chunk's obj archive.

        The first call extracts the obj files of all selected models into
        the chunk's ``extracted/obj`` directory, in one pass over the solid
        archive; extracting single members would decompress the archive
        once per model.

        Raises:
            FileNotFoundError: If the chunk's obj archive is not downloaded
                and verified in the chunk's archives directory.
        """
        extracted_dir = self.paths.extracted_dir / "obj"
        with self.extraction_lock:
            if not self.extracted:
                (archive,) = sources.load_archives(
                    "obj", [self.paths.chunk], self.paths.lists_dir, client
                )
                archive_path = self.paths.verified_archive_path(archive)
                # Files of an interrupted extraction may be incomplete.
                shutil.rmtree(extracted_dir, ignore_errors=True)
                extract.extract_members(
                    archive_path,
                    list(self.obj_members.values()),
                    extracted_dir,
                )
                self.extracted = True
        shutil.copy(extracted_dir / self.obj_members[entry.asset_id], path)

    def convert_asset(
        self, raw_path: Path, output_path: Path
    ) -> "prepare.PreparedModel | None":
        """Convert the obj mesh, scaled to meters, keeping Z up."""
        # prepare imports bpy, which only the conversion needs.
        from telekinesis.illusion.asset_preparation import prepare

        return prepare.prepare_model(
            raw_path,
            output_path,
            target_size=None,
            import_options={
                "global_scale": self.config.obj_scale_to_m,
                "forward_axis": "Y",
                "up_axis": "Z",
            },
        )
