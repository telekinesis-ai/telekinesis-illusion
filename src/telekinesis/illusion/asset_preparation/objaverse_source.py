"""Select and download commercially usable Objaverse 1.0 assets.

Objaverse 1.0 (https://objaverse.allenai.org/) is a set of about 800K GLB
models from Sketchfab, published on Hugging Face together with per-object
metadata and an LVIS category mapping. Only objects licensed CC0 or CC-BY are
selected; CC-BY objects require attribution, which the selected assets carry.

The download logic is adapted from ``objaverse/__init__.py`` of
https://github.com/allenai/objaverse-xl (Apache License 2.0, see
LICENSE.upstream in this directory). Modified: downloads use httpx and a
thread pool instead of urllib and multiprocessing, files are written
atomically to the Telekinesis cache, and license-aware selection was added.
"""

import collections
import dataclasses
import functools
import gzip
import json
import os
import random
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent import futures
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from tqdm import tqdm

_HF_BASE_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
_CACHE_DIR = Path(
    "~/.cache/telekinesis/telekinesis-illusion/objaverse/hf-objaverse-v1"
).expanduser()
# The metadata is split into chunks named 000-000 to 000-159.
_METADATA_CHUNKS = tuple(f"000-{index:03d}" for index in range(160))

# Sketchfab license slugs that allow commercial use, with their SPDX names.
ALLOWED_LICENSES = {"cc0": "CC0-1.0", "by": "CC-BY-4.0"}

# Category of explicitly requested objects that have no LVIS category.
UNCATEGORIZED = "uncategorized"

# Tags with which Sketchfab authors opt out of AI use.
_NO_AI_TAGS = frozenset({"noai", "no-ai", "no_ai"})


@dataclasses.dataclass(frozen=True)
class ObjaverseSelection:
    """Which Objaverse objects to select.

    Each LVIS category, keyword and the explicit UIDs form one query. Queries
    are resolved in that order, and an object matched by several queries is
    kept once, with the category of the first query.

    Attributes:
        lvis_categories: LVIS category names, e.g. ``"mug"``.
        keywords: Case-insensitive words matched against object tags and
            whole words of object names.
        uids: Explicit object UIDs. Their category is their LVIS category, or
            ``"uncategorized"``.
        max_per_query: Largest number of objects per LVIS or keyword query,
            drawn reproducibly with ``seed``. ``None`` keeps every match.
            Explicit UIDs are never sampled.
        seed: Seed of the sampling.
        max_face_count: Largest face count according to the metadata.
            ``None`` disables the limit.
        allow_animated: Whether objects with animations are kept.
    """

    lvis_categories: Sequence[str] = ()
    keywords: Sequence[str] = ()
    uids: Sequence[str] = ()
    max_per_query: int | None = None
    seed: int = 0
    max_face_count: int | None = None
    allow_animated: bool = False

    def __post_init__(self) -> None:
        """Store the queries as tuples and validate the limits.

        Raises:
            ValueError: If no query is given or a limit is not positive.
        """
        for name in ("lvis_categories", "keywords", "uids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not (self.lvis_categories or self.keywords or self.uids):
            raise ValueError(
                "At least one LVIS category, keyword or UID is required."
            )
        for name in ("max_per_query", "max_face_count"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name}: must be positive, got {value}.")


@dataclasses.dataclass(frozen=True)
class ObjaverseAsset:
    """A selected Objaverse object and its attribution.

    Attributes:
        uid: Objaverse object UID.
        name: Object name given by its author.
        category: Category assigned by the selection.
        license: SPDX license identifier, e.g. ``"CC-BY-4.0"``.
        author: Display name of the author.
        author_url: Profile URL of the author.
        source_url: Sketchfab page of the object.
    """

    uid: str
    name: str
    category: str
    license: str
    author: str
    author_url: str
    source_url: str


def load_lvis_annotations() -> dict[str, list[str]]:
    """Load the LVIS annotations, downloading them once.

    Returns:
        The UIDs of each of the 1,156 LVIS categories.

    Raises:
        httpx.HTTPError: If the download fails.
    """
    return _load_json_gz("lvis-annotations.json.gz")


def load_annotations(
    uids: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load object metadata, downloading the needed chunks once.

    Args:
        uids: Objects whose metadata is loaded. ``None`` loads all objects,
            which downloads about 0.6 GB of metadata on first use. Unknown
            UIDs are ignored.

    Returns:
        The metadata of each object by UID.

    Raises:
        httpx.HTTPError: If a download fails.
    """
    if uids is None:
        chunks = _METADATA_CHUNKS
        wanted = None
    else:
        object_paths = _load_object_paths()
        wanted = {uid for uid in uids if uid in object_paths}
        # Object paths have the form 'glbs/<chunk>/<uid>.glb'.
        chunks = sorted({object_paths[uid].split("/")[1] for uid in wanted})
    annotations = {}
    for chunk in tqdm(
        chunks, desc="Objaverse metadata", disable=len(chunks) < 10
    ):
        data = _load_json_gz(f"metadata/{chunk}.json.gz")
        if wanted is not None:
            data = {uid: data[uid] for uid in wanted.intersection(data)}
        annotations.update(data)
    return annotations


def load_selection_annotations(
    selection: ObjaverseSelection, lvis: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, Any]]:
    """Load the metadata needed to resolve a selection.

    Keyword queries search all objects, so they load all metadata. Otherwise
    only the metadata of the LVIS and explicit candidates is loaded.

    Args:
        selection: The queries.
        lvis: The LVIS annotations.

    Returns:
        The metadata of each candidate object by UID.

    Raises:
        httpx.HTTPError: If a download fails.
    """
    if selection.keywords:
        return load_annotations()
    uids = [
        uid
        for category in selection.lvis_categories
        for uid in lvis.get(category, ())
    ]
    return load_annotations([*uids, *selection.uids])


def query_candidates(
    selection: ObjaverseSelection,
    lvis: Mapping[str, Sequence[str]],
    annotations: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Resolve each query of a selection to its matching UIDs, unfiltered.

    Args:
        selection: The queries.
        lvis: The LVIS annotations.
        annotations: Object metadata. Keyword queries match only objects
            present here.

    Returns:
        The sorted UIDs of each LVIS category and keyword, in selection
        order, and of the explicit UIDs under the key ``"uids"``.

    Raises:
        ValueError: If an LVIS category is unknown.
    """
    candidates = {}
    for category in selection.lvis_categories:
        if category not in lvis:
            raise ValueError(
                f"Unknown LVIS category '{category}'. Category names are "
                "case-sensitive and use underscores, e.g. 'Band_Aid'."
            )
        candidates[category] = sorted(lvis[category])
    for keyword in selection.keywords:
        candidates[keyword] = sorted(
            uid
            for uid, metadata in annotations.items()
            if _matches_keyword(metadata, keyword)
        )
    if selection.uids:
        candidates["uids"] = list(dict.fromkeys(selection.uids))
    return candidates


def select_assets(
    selection: ObjaverseSelection,
    lvis: Mapping[str, Sequence[str]],
    annotations: Mapping[str, Mapping[str, Any]],
) -> list[ObjaverseAsset]:
    """Select the commercially usable objects matching a selection.

    An object is usable if its license is in ``ALLOWED_LICENSES``, it is not
    tagged ``noai`` by its author, it is not age-restricted, and it satisfies
    the face count and animation limits of the selection. The result depends
    only on the arguments.

    Args:
        selection: The queries and limits.
        lvis: The LVIS annotations.
        annotations: Metadata of at least every candidate object. Candidates
            without metadata are skipped.

    Returns:
        The selected assets in query order, each object once.

    Raises:
        ValueError: If an LVIS category is unknown.
    """
    category_of_uid = {
        uid: category for category, uids in lvis.items() for uid in uids
    }
    rng = random.Random(selection.seed)
    assets = {}
    for query, uids in query_candidates(selection, lvis, annotations).items():
        explicit = query == "uids"
        for uid in _usable_uids(uids, annotations, selection, rng, explicit):
            if uid not in assets:
                category = (
                    category_of_uid.get(uid, UNCATEGORIZED)
                    if explicit
                    else query
                )
                assets[uid] = _to_asset(uid, annotations[uid], category)
    return list(assets.values())


def count_licenses(
    uids: Iterable[str], annotations: Mapping[str, Mapping[str, Any]]
) -> collections.Counter[str]:
    """Count the license slugs of the given objects.

    Args:
        uids: The objects to count. Objects without metadata are ignored.
        annotations: Object metadata.

    Returns:
        The number of objects per Sketchfab license slug, e.g. ``"by"``.
    """
    return collections.Counter(
        annotations[uid]["license"] for uid in uids if uid in annotations
    )


def download_assets(
    assets: Sequence[ObjaverseAsset], workers: int = 8
) -> dict[str, Path]:
    """Download the GLB files of the given assets into the cache.

    Files already in the cache are not downloaded again. A failed download
    is logged and its asset omitted from the result.

    Args:
        assets: The assets to download.
        workers: Number of parallel downloads.

    Returns:
        The local GLB path of each downloaded asset by UID.

    Raises:
        httpx.HTTPError: If the object index cannot be downloaded.
    """
    object_paths = _load_object_paths()
    paths = {}
    with (
        httpx.Client(follow_redirects=True, timeout=60.0) as client,
        futures.ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        jobs = {
            executor.submit(_fetch, object_paths[asset.uid], client): asset.uid
            for asset in assets
        }
        for job in tqdm(
            futures.as_completed(jobs), total=len(jobs), desc="Objaverse GLBs"
        ):
            uid = jobs[job]
            try:
                paths[uid] = job.result()
            except httpx.HTTPError as error:
                logger.warning(f"Failed to download '{uid}': {error}")
    return paths


def _usable_uids(
    uids: Sequence[str],
    annotations: Mapping[str, Mapping[str, Any]],
    selection: ObjaverseSelection,
    rng: random.Random,
    explicit: bool,
) -> list[str]:
    """Filter the candidates of one query, then sample a non-explicit one.

    Explicitly requested objects that are filtered out are logged.
    """
    usable = [
        uid
        for uid in uids
        if uid in annotations and _is_usable(annotations[uid], selection)
    ]
    if explicit:
        for uid in sorted(set(uids) - set(usable)):
            logger.warning(
                f"Skipping the Objaverse object '{uid}': unknown, or "
                "excluded by its license, tags or the selection limits."
            )
        return usable
    if (
        selection.max_per_query is not None
        and len(usable) > selection.max_per_query
    ):
        return sorted(rng.sample(usable, selection.max_per_query))
    return usable


def _is_usable(
    metadata: Mapping[str, Any], selection: ObjaverseSelection
) -> bool:
    """Return whether an object passes the license and selection filters."""
    if metadata.get("license") not in ALLOWED_LICENSES:
        return False
    if metadata.get("isAgeRestricted"):
        return False
    if _tag_names(metadata) & _NO_AI_TAGS:
        return False
    if (
        selection.max_face_count is not None
        and (metadata.get("faceCount") or 0) > selection.max_face_count
    ):
        return False
    return selection.allow_animated or not metadata.get("animationCount")


def _matches_keyword(metadata: Mapping[str, Any], keyword: str) -> bool:
    """Return whether a keyword is a tag or a whole word of the name."""
    keyword = keyword.lower()
    if keyword in _tag_names(metadata):
        return True
    pattern = rf"\b{re.escape(keyword)}\b"
    return re.search(pattern, str(metadata.get("name", "")).lower()) is not None


def _tag_names(metadata: Mapping[str, Any]) -> set[str]:
    """Return the lowercase tag names and slugs of an object."""
    names = set()
    for tag in metadata.get("tags") or ():
        names.update(
            str(tag[key]).lower() for key in ("name", "slug") if tag.get(key)
        )
    return names


def _to_asset(
    uid: str, metadata: Mapping[str, Any], category: str
) -> ObjaverseAsset:
    """Build the asset of an object from its metadata."""
    user = metadata.get("user") or {}
    return ObjaverseAsset(
        uid=uid,
        name=str(metadata.get("name", "")),
        category=category,
        license=ALLOWED_LICENSES[metadata["license"]],
        author=str(user.get("displayName") or user.get("username") or ""),
        author_url=str(user.get("profileUrl", "")),
        source_url=str(
            metadata.get("viewerUrl")
            or f"https://sketchfab.com/3d-models/{uid}"
        ),
    )


@functools.cache
def _load_object_paths() -> dict[str, str]:
    """Load the Hugging Face path of each object by UID."""
    return _load_json_gz("object-paths.json.gz")


def _load_json_gz(relative_path: str) -> Any:
    """Load a gzipped JSON file of the dataset, downloading it once."""
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        path = _fetch(relative_path, client)
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _fetch(relative_path: str, client: httpx.Client) -> Path:
    """Return the cached copy of a dataset file, downloading it if missing.

    The file is downloaded next to its cache location and moved into place,
    so an interrupted download never leaves a partial file behind.
    """
    destination = _CACHE_DIR / relative_path
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp_dir:
        download_path = Path(temp_dir) / destination.name
        with client.stream(
            "GET", f"{_HF_BASE_URL}/{relative_path}"
        ) as response:
            response.raise_for_status()
            with download_path.open("wb") as file:
                for chunk in response.iter_bytes():
                    file.write(chunk)
        os.replace(download_path, destination)
    return destination
