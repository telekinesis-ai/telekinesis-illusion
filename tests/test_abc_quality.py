"""Tests of the quality step of the ABC pipeline: STEP features and mesh checks."""

import numpy as np
import py7zr
import pytest
import trimesh

from telekinesis.illusion.asset_preparation.abc import (
    extract,
    mesh_quality,
    quality,
    state,
    step_features,
)

_STEP_HEAD = b"ISO-10303-21;\nHEADER;\nFILE_NAME('a;b.step');\nENDSEC;\nDATA;\n"
_STEP_TAIL = b"ENDSEC;\nEND-ISO-10303-21;\n"
_BOX_TOPOLOGY = (
    b"#100 = MANIFOLD_SOLID_BREP( 'semi;colon', #101 );\n"
    b"#101 = CLOSED_SHELL( '', ( #102 ) );\n"
    + b"".join(
        f"#{200 + i} = ADVANCED_FACE( '', ( #9 ), #{300 + i}, .T. );\n".encode()
        for i in range(6)
    )
    + b"".join(f"#{300 + i} = PLANE( '', #9 );\n".encode() for i in range(6))
)


def _step(units: bytes, body: bytes = _BOX_TOPOLOGY) -> bytes:
    return _STEP_HEAD + units + body + _STEP_TAIL


def _context(*units: int) -> bytes:
    references = ", ".join(f"#{unit}" for unit in units).encode()
    return (
        b"#6 =  ( GEOMETRIC_REPRESENTATION_CONTEXT( 3 )"
        b"GLOBAL_UNIT_ASSIGNED_CONTEXT( ( " + references + b" ) )"
        b"REPRESENTATION_CONTEXT( 'NONE', 'WORKSPACE' ) );\n"
    )


ONSHAPE_METRE = _context(25, 26) + (
    b"#25 =  ( CONVERSION_BASED_UNIT( 'METRE', #47 )LENGTH_UNIT(  )"
    b"NAMED_UNIT( #50 ) );\n"
    b"#26 =  ( NAMED_UNIT( #52 )PLANE_ANGLE_UNIT(  )SI_UNIT( $, .RADIAN. ) );\n"
    b"#47 = LENGTH_MEASURE_WITH_UNIT( LENGTH_MEASURE( 1.00000000000000 ), #82 );\n"
    b"#82 =  ( LENGTH_UNIT(  )NAMED_UNIT( #50 )SI_UNIT( $, .METRE. ) );\n"
)
SI_MILLIMETRE = _context(25) + (
    b"#25 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );\n"
)
INCH = _context(25) + (
    b"#25 = ( CONVERSION_BASED_UNIT('INCH', #47) LENGTH_UNIT() "
    b"NAMED_UNIT(#50) );\n"
    b"#47 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #82);\n"
    b"#82 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );\n"
)


@pytest.mark.parametrize(
    ("units", "name", "scale"),
    [
        (ONSHAPE_METRE, "m", 1.0),
        (SI_MILLIMETRE, "mm", 1e-3),
        (INCH, "inch", 0.0254),
        (b"", None, None),
        # Two contexts with different length units are ambiguous.
        (
            SI_MILLIMETRE
            + _context(27).replace(b"#6 ", b"#7 ")
            + b"#27 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) );\n",
            None,
            None,
        ),
    ],
)
def test_read_step_units(units, name, scale):
    features = step_features.read_step(_step(units))
    assert features["units"] == name
    assert features["scale_to_m"] == scale


def test_read_step_counts_topology_and_surfaces():
    data = _step(ONSHAPE_METRE)
    features = step_features.read_step(data)
    assert features["topology"]["MANIFOLD_SOLID_BREP"] == 1
    assert features["topology"]["CLOSED_SHELL"] == 1
    assert features["topology"]["ADVANCED_FACE"] == 6
    assert features["surfaces"] == {"PLANE": 6}
    assert len(features["sha256"]) == 64


def test_complex_instance_type_names():
    names = step_features.instance_type_names(
        b"( LENGTH_UNIT( ) NAMED_UNIT( #5 ) SI_UNIT( .MILLI., .METRE. ) )"
    )
    assert names == ["LENGTH_UNIT", "NAMED_UNIT", "SI_UNIT"]
    nested = step_features.instance_type_names(
        b"( B_SPLINE_SURFACE( 1, 1, ( ( #1, #2 ) ), .UNSPECIFIED. ) "
        b"RATIONAL_B_SPLINE_SURFACE( ( ( 1.0, 'x)' ) ) ) )"
    )
    assert nested == ["B_SPLINE_SURFACE", "RATIONAL_B_SPLINE_SURFACE"]


def _obj(mesh: trimesh.Trimesh) -> bytes:
    return mesh.export(file_type="obj").encode()


LIMITS = mesh_quality.MeshLimits(
    min_faces=4, max_faces=1000, max_bodies=1, flat_ratio=0.01
)


def test_box_passes_and_is_measured_in_metres():
    box = trimesh.creation.box(extents=(40.0, 20.0, 10.0))  # millimetres
    record = mesh_quality.check_mesh(_obj(box), 1e-3, LIMITS)
    assert record["quality"] == "passed"
    assert record["faces"] == 12
    assert record["bodies"] == 1
    assert record["watertight"]
    assert record["size_m"] == pytest.approx([0.04, 0.02, 0.01])
    assert record["volume_m3"] == pytest.approx(8e-6)
    assert record["area_m2"] == pytest.approx(2 * (8e-4 + 4e-4 + 2e-4))
    assert len(record["inertia"]) == 3


def test_measurements_ignore_position_and_rotation():
    box = trimesh.creation.box(extents=(4.0, 2.0, 1.0))
    moved = box.copy()
    moved.apply_transform(
        trimesh.transformations.random_rotation_matrix(
            np.random.default_rng(0).random(3)
        )
    )
    moved.apply_translation((5.0, -3.0, 2.0))
    first = mesh_quality.check_mesh(_obj(box), 1.0, LIMITS)
    second = mesh_quality.check_mesh(_obj(moved), 1.0, LIMITS)
    for key in ("size_m", "inertia"):
        assert second[key] == pytest.approx(first[key], rel=1e-6)
    assert second["volume_m3"] == pytest.approx(first["volume_m3"])


def test_flat_mesh_is_rejected():
    plate = trimesh.creation.box(extents=(10.0, 10.0, 0.01))
    record = mesh_quality.check_mesh(_obj(plate), 1.0, LIMITS)
    assert (record["quality"], record["reason"]) == ("rejected", "flat")


def test_too_many_bodies_is_rejected():
    two = trimesh.util.concatenate(
        [
            trimesh.creation.box(),
            trimesh.creation.box().apply_translation((5.0, 0.0, 0.0)),
        ]
    )
    record = mesh_quality.check_mesh(_obj(two), 1.0, LIMITS)
    assert record["bodies"] == 2
    assert record["reason"] == "too_many_bodies"


def test_too_many_faces_is_rejected_before_loading():
    sphere = trimesh.creation.icosphere(subdivisions=3)  # 1280 faces
    record = mesh_quality.check_mesh(_obj(sphere), 1.0, LIMITS)
    assert record == {
        "quality": "rejected",
        "reason": "too_many_faces",
        "file_faces": 1280,
    }


def test_degenerate_and_duplicate_faces_are_removed():
    box = trimesh.creation.box()
    faces = np.vstack([box.faces, box.faces[:2], [[0, 0, 1]]])
    dirty = trimesh.Trimesh(box.vertices, faces, process=False)
    record = mesh_quality.check_mesh(_obj(dirty), 1.0, LIMITS)
    assert record["faces"] == 12
    assert record["quality"] == "passed"


@pytest.mark.parametrize("data", [b"", b"this is not an obj file\n"])
def test_empty_mesh_is_rejected(data):
    record = mesh_quality.check_mesh(data, 1.0, LIMITS)
    assert record["quality"] == "rejected"


def _archive(tmp_path, files):
    path = tmp_path / "chunk.7z"
    with py7zr.SevenZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(data, name)
    return path


def test_stream_members_reads_selected_members_in_memory(tmp_path):
    files = {
        "00140000/00140000_a_step_000.step": b"first",
        "00140001/00140001_b_step_000.step": b"second",
        "00140002/00140002_c_step_000.step": b"third",
    }
    path = _archive(tmp_path, files)
    seen = {}
    extract.stream_members(
        path,
        [
            "00140000/00140000_a_step_000.step",
            "00140002/00140002_c_step_000.step",
        ],
        seen.__setitem__,
    )
    assert seen == {
        "00140000/00140000_a_step_000.step": b"first",
        "00140002/00140002_c_step_000.step": b"third",
    }
    assert sorted(path.parent.iterdir()) == [path]  # nothing extracted


def test_process_archive_resumes(tmp_path):
    members = {
        "00140000": "00140000/00140000_a_step_000.step",
        "00140001": "00140001/00140001_b_step_000.step",
    }
    path = _archive(
        tmp_path,
        {
            members["00140000"]: _step(ONSHAPE_METRE),
            members["00140001"]: _step(SI_MILLIMETRE),
        },
    )
    progress = tmp_path / "state" / "step_progress.jsonl"
    # An earlier run finished one model and was cut off mid-line.
    progress.parent.mkdir()
    progress.write_text(
        '{"index": "00140000", "scale_to_m": 1.0}\n{"index": "001',
        encoding="utf-8",
    )

    results = quality._process_archive(
        path,
        members,
        progress,
        lambda index: (step_features.read_step, ()),
        workers=1,
        max_in_flight=1,
    )
    assert results["00140000"] == {"index": "00140000", "scale_to_m": 1.0}
    assert results["00140001"]["scale_to_m"] == 1e-3
    assert set(state.read_progress(progress, "index")) == set(members)


_LICENCE = {
    "index": "00140000",
    "document_id": "a",
    "status": "needs_review",
    "rule": None,
    "attribution": {"owner.name": "x"},
}
_STEP_OK = step_features.read_step(_step(ONSHAPE_METRE))


@pytest.mark.parametrize(
    ("step_member", "obj_member", "step", "mesh", "result", "reason"),
    [
        (None, "o", None, None, "rejected", "no_step"),
        (
            "s",
            "o",
            {**_STEP_OK, "scale_to_m": None},
            None,
            "rejected",
            "units_unknown",
        ),
        ("s", "o", {"error": "boom"}, None, "rejected", "step_failed"),
        (
            "s",
            None,
            {
                **_STEP_OK,
                "topology": {**_STEP_OK["topology"], "ADVANCED_FACE": 0},
            },
            None,
            "rejected",
            "step_no_faces",
        ),
        ("s", None, _STEP_OK, None, "unchecked", None),
        (
            "s",
            "o",
            _STEP_OK,
            {"quality": "passed", "reason": None},
            "passed",
            None,
        ),
        (
            "s",
            "o",
            _STEP_OK,
            {"error": "boom"},
            "rejected",
            "check_failed: boom",
        ),
    ],
)
def test_quality_record(step_member, obj_member, step, mesh, result, reason):
    record = quality._quality_record(
        _LICENCE, step_member, obj_member, step, mesh, 0.001
    )
    assert (record["quality"], record["reason"]) == (result, reason)
    assert record["licence"] == {"status": "needs_review", "rule": None}
    assert record["obj_available"] is (obj_member is not None)
    if result == "passed":
        assert record["obj_scale_to_m"] == 0.001
