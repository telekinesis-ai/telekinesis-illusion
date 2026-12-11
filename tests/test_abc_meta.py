"""Tests of reading and summarising ABC metadata."""

import datetime

import pytest

from telekinesis.illusion.asset_preparation.abc import meta


def test_parse_meta_name():
    assert meta.parse_meta_name(
        "00140000/00140000_5aeb2ec4341fe69afb50c283_metadata_003.yml"
    ) == ("00140000", "5aeb2ec4341fe69afb50c283")
    with pytest.raises(ValueError):
        meta.parse_meta_name("00140000/00140000_x_step_000.step")


def test_load_meta_flattens_nested_fields(tmp_path):
    path = tmp_path / "m.yml"
    path.write_text(
        "createdAt: 2016-04-26T20:15:29.337+0000\n"
        "owner:\n  name: Ada\n  id: '1'\n"
        "permissionSet:\n- READ\n- COPY\n"
        "thumbnail: {}\n",
        encoding="utf-8",
    )
    assert meta.load_meta(path) == {
        "createdAt": "2016-04-26T20:15:29.337+0000",
        "owner.name": "Ada",
        "owner.id": "1",
        "permissionSet": ["READ", "COPY"],
        "thumbnail": {},
    }


def test_load_meta_rejects_non_mapping(tmp_path):
    path = tmp_path / "m.yml"
    path.write_text("- a\n", encoding="utf-8")
    with pytest.raises(ValueError):
        meta.load_meta(path)


def test_parse_timestamp_requires_time_zone():
    assert meta.parse_timestamp("2016-04-26T20:15:29.337+0000") == (
        datetime.datetime(
            2016, 4, 26, 20, 15, 29, 337000, tzinfo=datetime.timezone.utc
        )
    )
    assert meta.parse_timestamp("2016-04-26T20:15:29") is None
    assert meta.parse_timestamp("soon") is None
    assert meta.parse_timestamp(5) is None


def test_summarize_fields():
    records = [
        {"createdAt": "2016-01-01T00:00:00+0000", "public": True, "x": None},
        {"createdAt": "2018-01-01T00:00:00+0000", "public": False},
        {"createdAt": "2017-01-01T00:00:00+0000", "public": True, "x": ""},
    ]
    stats = {field.name: field for field in meta.summarize_fields(records)}
    created = stats["createdAt"]
    assert (created.present, created.filled, created.distinct) == (3, 3, 3)
    assert created.earliest.year == 2016 and created.latest.year == 2018
    public = stats["public"]
    assert public.types == {"bool": 3}
    assert public.examples == ("True", "False")
    assert public.earliest is None
    assert (stats["x"].present, stats["x"].filled) == (2, 0)
