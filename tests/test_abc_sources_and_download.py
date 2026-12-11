"""Tests of the ABC archive lists, downloads and extraction."""

import hashlib

import httpx
import pytest

from telekinesis.illusion.asset_preparation.abc import download, sources
from telekinesis.illusion.asset_preparation.abc.sources import ArchiveFile

_CONTENT = b"abc archive bytes" * 100


def _archive(content=_CONTENT, md5=None):
    return ArchiveFile(
        chunk=14,
        fmt="meta",
        url="https://example.org/a",
        filename="abc_0014_meta_v00.7z",
        md5=md5 or hashlib.md5(content).hexdigest(),
        size=len(content),
    )


def _client(responses):
    """A client whose server answers with the given bodies in order."""
    calls = []

    def handler(request):
        calls.append(request)
        body = responses[min(len(calls), len(responses)) - 1]
        if isinstance(body, int):
            return httpx.Response(body)
        return httpx.Response(200, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_parse_download_list():
    text = (
        "https://archive.nyu.edu/rest/bitstreams/88595/retrieve "
        "abc_0000_meta_v00.7z\n\n"
        "https://archive.nyu.edu/rest/bitstreams/88600/retrieve "
        "abc_0001_meta_v00.7z\n"
    )
    assert sources.parse_download_list(text) == {
        "abc_0000_meta_v00.7z": "https://archive.nyu.edu/rest/bitstreams/88595/retrieve",
        "abc_0001_meta_v00.7z": "https://archive.nyu.edu/rest/bitstreams/88600/retrieve",
    }


def test_parse_download_list_rejects_bad_line():
    with pytest.raises(ValueError):
        sources.parse_download_list("https://x/y not_an_archive.zip\n")


def test_parse_mapping_keeps_digit_only_md5_as_text():
    text = (
        "abc_0000_meta_v00.7z: 00012345678901234567890123456789\n"
        "abc_0000_obj_v00.7z: ea309106810d4e4b1acea8f2d805e281\n"
    )
    assert sources.parse_mapping(text) == {
        "abc_0000_meta_v00.7z": "00012345678901234567890123456789",
        "abc_0000_obj_v00.7z": "ea309106810d4e4b1acea8f2d805e281",
    }


def test_load_archives_uses_cached_lists(tmp_path):
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "meta_v00.txt").write_text(
        "https://x/1 abc_0014_meta_v00.7z\n", encoding="utf-8"
    )
    (lists / "md5.yml").write_text(
        "abc_0014_meta_v00.7z: ABCDEF\n", encoding="utf-8"
    )
    (lists / "size.yml").write_text(
        "abc_0014_meta_v00.7z: 648522\n", encoding="utf-8"
    )
    client, calls = _client([500])
    (archive,) = sources.load_archives("meta", [14], lists, client)
    assert archive == ArchiveFile(
        14, "meta", "https://x/1", "abc_0014_meta_v00.7z", "abcdef", 648522
    )
    assert not calls
    with pytest.raises(ValueError):
        sources.load_archives("meta", [15], lists, client)


def test_download_verifies_and_skips_verified(tmp_path):
    client, calls = _client([_CONTENT])
    path = download.download_archive(_archive(), tmp_path, client)
    assert path.read_bytes() == _CONTENT
    assert download.is_verified(path, _archive())
    download.download_archive(_archive(), tmp_path, client)
    assert len(calls) == 1
    assert not list(tmp_path.glob("*.part"))


def test_download_retries_after_checksum_mismatch(tmp_path):
    client, calls = _client([b"x" * len(_CONTENT), _CONTENT])
    path = download.download_archive(
        _archive(), tmp_path, client, retries=2, backoff_seconds=0
    )
    assert path.read_bytes() == _CONTENT
    assert len(calls) == 2


def test_download_retries_after_server_error(tmp_path):
    client, calls = _client([503, _CONTENT])
    download.download_archive(
        _archive(), tmp_path, client, retries=1, backoff_seconds=0
    )
    assert len(calls) == 2


def test_download_gives_up_and_leaves_no_file(tmp_path):
    client, _ = _client([b"wrong"])
    with pytest.raises(download.ChecksumError):
        download.download_archive(
            _archive(), tmp_path, client, retries=1, backoff_seconds=0
        )
    assert not any(tmp_path.iterdir())


def test_existing_file_without_marker_is_verified_not_downloaded(tmp_path):
    (tmp_path / _archive().filename).write_bytes(_CONTENT)
    client, calls = _client([500])
    path = download.download_archive(_archive(), tmp_path, client)
    assert download.is_verified(path, _archive())
    assert not calls


def test_download_archives_reports_every_failure(tmp_path):
    client, _ = _client([404])
    with pytest.raises(download.DownloadError, match="abc_0014_meta_v00.7z"):
        download.download_archives(
            [_archive()], tmp_path, client, retries=0, backoff_seconds=0
        )


def test_disk_space_check(tmp_path):
    download.ensure_disk_space(tmp_path, 1, 0)
    with pytest.raises(download.InsufficientDiskSpaceError):
        download.ensure_disk_space(tmp_path, 10**18, 0)


def test_extract_lists_and_extracts_model_files(tmp_path):
    py7zr = pytest.importorskip("py7zr")
    from telekinesis.illusion.asset_preparation.abc import extract

    members = {
        "00140000/00140000_5aeb2ec4341fe69afb50c283_metadata_003.yml": b"a: 1\n",
        "00140001/00140001_57358941c47be59c7d93cef4_metadata_000.yml": b"b: 2\n",
        "README.txt": b"not a model\n",
    }
    archive_path = tmp_path / "abc_0014_meta_v00.7z"
    with py7zr.SevenZipFile(archive_path, "w") as archive:
        for name, data in members.items():
            archive.writestr(data, name)

    files = extract.list_model_files(archive_path)
    assert files == {
        "00140000": [
            "00140000/00140000_5aeb2ec4341fe69afb50c283_metadata_003.yml"
        ],
        "00140001": [
            "00140001/00140001_57358941c47be59c7d93cef4_metadata_000.yml"
        ],
    }
    extract.extract_members(archive_path, files["00140001"], tmp_path / "out")
    assert (tmp_path / "out" / files["00140001"][0]).read_bytes() == b"b: 2\n"
    assert not (tmp_path / "out" / "00140000").exists()


@pytest.mark.parametrize("member", ["../evil.yml", "/abs.yml", "C:/x.yml"])
def test_extract_rejects_unsafe_paths(tmp_path, member):
    pytest.importorskip("py7zr")
    from telekinesis.illusion.asset_preparation.abc import extract

    with pytest.raises(ValueError):
        extract.extract_members(tmp_path / "a.7z", [member], tmp_path / "out")


@pytest.mark.parametrize(
    ("member", "index"),
    [
        ("00140000/00140000_5aeb_metadata_003.yml", "00140000"),
        ("00140000/00140001_5aeb_metadata_003.yml", None),
        ("00140000", None),
        ("a/b/c.yml", None),
    ],
)
def test_model_index(member, index):
    pytest.importorskip("py7zr")
    from telekinesis.illusion.asset_preparation.abc import extract

    assert extract.model_index(member) == index
