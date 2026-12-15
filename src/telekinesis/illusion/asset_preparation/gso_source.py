"""Download and prepare Google Scanned Objects from Gazebo Fuel.

Google Scanned Objects (GSO) is a set of about 1,030 3D-scanned household
items by Google Research, licensed under CC-BY 4.0 and published on Gazebo
Fuel (https://app.gazebosim.org/GoogleResearch/fuel/models). Each model is a
zip archive holding a textured OBJ mesh in meters with Z up.
"""

import math
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from telekinesis.illusion.asset_preparation import source

if TYPE_CHECKING:
    from telekinesis.illusion.asset_preparation import prepare

_API_URL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"
_LICENSE_NAME = "Creative Commons Attribution 4.0 International"
_MESH_MEMBER = "meshes/model.obj"
_MESH_MEMBERS = (_MESH_MEMBER, "meshes/model.mtl")
_TEXTURE_MEMBER = "materials/textures/texture.png"


class GsoSource(source.AssetSource):
    """All Google Scanned Objects listed on Gazebo Fuel, or one page of them.

    Models are selected in the order of the Fuel listing. Only models
    licensed CC-BY 4.0 are selected. A model's source category is its first
    Fuel category, or ``"uncategorized"``. The prepared models keep their real
    size in meters and are placed with their bottom at z = 0, centered on the
    XY origin.

    Example:
        GsoSource().run(Path("E:/assets"))
    """

    name = "gso"
    processing_version = 1
    dataset_attribution = {
        "name": "Google Scanned Objects",
        "url": "https://app.gazebosim.org/GoogleResearch/fuel/collections/"
        "Scanned%20Objects%20by%20Google%20Research",
        "license": "CC-BY-4.0",
        "citation": (
            "Downs et al., Google Scanned Objects: A High-Quality Dataset of "
            "3D Scanned Household Items, ICRA 2022."
        ),
        "notice": (
            "The models were obtained from Google Scanned Objects, "
            "Copyright 2020 Google LLC, which is licensed under CC-BY 4.0. "
            "The models were converted to GLB and moved so that their bottom "
            "is at z = 0."
        ),
    }

    def __init__(self, page: int | None = None, page_size: int = 100) -> None:
        """Select all models or one page of the Fuel listing.

        Args:
            page: The page, counted from 1; ``None`` selects every page.
            page_size: Number of models per page of the listing, at most 100.

        Raises:
            ValueError: If page is below 1 or page_size is not in 1 to 100.
        """
        if page is not None and page < 1:
            raise ValueError(f"page: must be at least 1, got {page}.")
        if not 1 <= page_size <= 100:
            raise ValueError(
                f"page_size: must be in 1 to 100, got {page_size}."
            )
        self.page = page
        self.page_size = page_size

    def list_assets(self, client: httpx.Client) -> list[source.AssetEntry]:
        """Select the CC-BY 4.0 models of the selected pages with versions."""
        page = self.page or 1
        last_page = page
        entries = []
        while page <= last_page:
            response = client.get(
                _API_URL, params={"page": page, "per_page": self.page_size}
            )
            response.raise_for_status()
            if self.page is None:
                last_page = math.ceil(
                    int(response.headers["X-Total-Count"]) / self.page_size
                )
            for model in response.json():
                if model.get("license_name") != _LICENSE_NAME:
                    continue
                name = model["name"]
                details = client.get(f"{_API_URL}/{name}")
                details.raise_for_status()
                entries.append(_to_entry(model, details.json()["version"]))
            page += 1
        return entries

    def raw_file_name(self, entry: source.AssetEntry) -> str:
        """Return ``<name>.zip``."""
        return f"{entry.asset_id}.zip"

    def download_asset(
        self, entry: source.AssetEntry, path: Path, client: httpx.Client
    ) -> None:
        """Download the Fuel zip archive of the model's version."""
        url = (
            f"{_API_URL}/{entry.asset_id}/{entry.source_version}/"
            f"{entry.asset_id}.zip"
        )
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with path.open("wb") as file:
                for chunk in response.iter_bytes():
                    file.write(chunk)

    def convert_asset(
        self, raw_path: Path, output_path: Path
    ) -> "prepare.PreparedModel | None":
        """Convert the textured OBJ mesh of a Fuel archive.

        Raises:
            InvalidAssetError: If the archive is unreadable or lacks the
                OBJ or MTL file.
        """
        # prepare imports bpy, which only the conversion needs.
        from telekinesis.illusion.asset_preparation import prepare

        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                with zipfile.ZipFile(raw_path) as archive:
                    members = set(archive.namelist())
                    missing = [m for m in _MESH_MEMBERS if m not in members]
                    if missing:
                        raise source.InvalidAssetError(
                            f"the archive lacks {', '.join(missing)}"
                        )
                    for member in (*_MESH_MEMBERS, _TEXTURE_MEMBER):
                        if member in members:
                            archive.extract(member, temp_dir)
            except zipfile.BadZipFile as error:
                raise source.InvalidAssetError(
                    f"unreadable archive: {error}"
                ) from error
            texture = Path(temp_dir) / _TEXTURE_MEMBER
            mesh = Path(temp_dir) / _MESH_MEMBER
            # The MTL file names the texture without its folder.
            if texture.is_file():
                shutil.copy(texture, mesh.parent / texture.name)
            return prepare.prepare_model(
                mesh,
                output_path,
                target_size=None,
                import_options={"forward_axis": "Y", "up_axis": "Z"},
            )


def _to_entry(model: dict[str, Any], version: int) -> source.AssetEntry:
    """Build the entry of a Fuel model from its listing and version."""
    name = model["name"]
    categories = model.get("categories") or [source.UNCATEGORIZED]
    return source.AssetEntry(
        asset_id=name,
        name=str(model.get("description") or name).splitlines()[0],
        source_category=categories[0],
        license="CC-BY-4.0",
        author="Google",
        author_url="",
        source_url=(
            f"https://app.gazebosim.org/GoogleResearch/fuel/models/{name}"
        ),
        source_version=str(version),
    )
