"""Read units, topology and surface types from a STEP file by scanning its text.

The scan reads the ISO 10303-21 data section without a CAD kernel. It counts
entity instances by type name, including the parts of complex instances such
as ``#5 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) );``.

The length unit is the one the representation contexts use
(``GLOBAL_UNIT_ASSIGNED_CONTEXT``). It is resolved to metres through its
references, e.g. Onshape writes
``( CONVERSION_BASED_UNIT('METRE', #47) LENGTH_UNIT() NAMED_UNIT(#50) )`` with
``#47 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0), #82)`` and ``#82`` an
SI metre.
"""

import collections
import hashlib
import re
from collections.abc import Mapping
from typing import Any

# Topology entities counted for the dedup signature.
TOPOLOGY = (
    "MANIFOLD_SOLID_BREP",
    "BREP_WITH_VOIDS",
    "CLOSED_SHELL",
    "OPEN_SHELL",
    "ADVANCED_FACE",
    "EDGE_CURVE",
    "VERTEX_POINT",
)
# Surface entities counted for primitive detection.
SURFACES = (
    "PLANE",
    "CYLINDRICAL_SURFACE",
    "CONICAL_SURFACE",
    "SPHERICAL_SURFACE",
    "TOROIDAL_SURFACE",
    "B_SPLINE_SURFACE",
    "B_SPLINE_SURFACE_WITH_KNOTS",
    "RATIONAL_B_SPLINE_SURFACE",
    "SURFACE_OF_REVOLUTION",
    "SURFACE_OF_LINEAR_EXTRUSION",
    "OFFSET_SURFACE",
)
_SI_PREFIX = {
    "EXA": 1e18,
    "PETA": 1e15,
    "TERA": 1e12,
    "GIGA": 1e9,
    "MEGA": 1e6,
    "KILO": 1e3,
    "HECTO": 1e2,
    "DECA": 1e1,
    "DECI": 1e-1,
    "CENTI": 1e-2,
    "MILLI": 1e-3,
    "MICRO": 1e-6,
    "NANO": 1e-9,
    "PICO": 1e-12,
}
# Unit names for common factors; other factors are named in metres.
_UNIT_NAMES = {1.0: "m", 1e-3: "mm", 1e-2: "cm", 0.0254: "inch", 0.3048: "ft"}
_MAX_REFERENCE_DEPTH = 8

# The type name of a simple instance.
_SIMPLE = re.compile(rb"#\d+\s*=\s*([A-Z][A-Z0-9_]*)\s*\(")
# A complex instance up to its ';', skipping ';' inside quoted strings.
_COMPLEX = re.compile(rb"#\d+\s*=\s*(\((?:[^;']+|'[^']*')*);")
# An instance that mentions a unit; unit instances hold no ';' in strings.
_UNIT_INSTANCE = re.compile(rb"#(\d+)\s*=\s*([^;]*UNIT[^;]*);")
_TOKEN = re.compile(rb"[A-Z][A-Z0-9_]*\s*\(|\(|\)|'[^']*'")
_REFERENCE = re.compile(rb"#(\d+)")
_GLOBAL_UNITS = re.compile(rb"GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\s*\(([^)]*)\)")
_SI_UNIT = re.compile(rb"SI_UNIT\s*\(\s*(?:\.(\w+)\.|\$)\s*,\s*\.METRE\.\s*\)")
_CONVERSION = re.compile(
    rb"CONVERSION_BASED_UNIT\s*\(\s*'[^']*'\s*,\s*#(\d+)\s*\)"
)
_MEASURE = re.compile(
    rb"LENGTH_MEASURE_WITH_UNIT\s*\(\s*LENGTH_MEASURE\s*\(\s*([-+0-9.EeDd]+)\s*\)"
    rb"\s*,\s*#(\d+)\s*\)"
)


def read_step(data: bytes) -> dict[str, Any]:
    """Read the features of a STEP file.

    Args:
        data: Content of the STEP file.

    Returns:
        A record with ``sha256``; ``units`` (``"m"``, ``"mm"``, ``"inch"``, ...)
        and ``scale_to_m``, both ``None`` if no length unit is used or the
        contexts use different ones; ``topology`` (instance count per
        topology type) and ``surfaces`` (non-zero instance count per surface
        type).
    """
    data_section = data.partition(b"DATA;")[2]
    counts = collections.Counter(
        name.decode("ascii") for name in _SIMPLE.findall(data_section)
    )
    for body in _COMPLEX.findall(data_section):
        counts.update(instance_type_names(body))
    unit_instances = {
        int(number): body
        for number, body in _UNIT_INSTANCE.findall(data_section)
    }

    factors = set()
    for body in unit_instances.values():
        for context in _GLOBAL_UNITS.finditer(body):
            for reference in _REFERENCE.findall(context.group(1)):
                unit = unit_instances.get(int(reference), b"")
                if b"LENGTH_UNIT" in unit:
                    factors.add(
                        _metre_factor(int(reference), unit_instances, 0)
                    )
    scale = factors.pop() if len(factors) == 1 else None
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "units": None
        if scale is None
        else _UNIT_NAMES.get(scale, f"{scale:g} m"),
        "scale_to_m": scale,
        "topology": {name: counts[name] for name in TOPOLOGY},
        "surfaces": {name: counts[name] for name in SURFACES if counts[name]},
    }


def instance_type_names(body: bytes) -> list[str]:
    """Return the entity type names of a simple or complex instance.

    Args:
        body: The instance text after ``#n =``, without the ``;``.

    Returns:
        One name for a simple instance; the name of each part, at the top
        nesting level, for a complex instance.
    """
    body = body.strip()
    if not body.startswith(b"("):
        match = _TOKEN.match(body)
        token = match.group(0) if match else b""
        return [_name(token)] if token[:1].isalpha() else []
    names = []
    depth = 0
    for match in _TOKEN.finditer(body):
        token = match.group(0)
        if token.startswith(b"'"):
            continue
        if token == b")":
            depth -= 1
            continue
        if depth == 1 and token != b"(":
            names.append(_name(token))
        depth += 1
    return names


def _name(token: bytes) -> str:
    return token.rstrip(b"( \t\r\n").decode("ascii")


def _metre_factor(
    reference: int, instances: Mapping[int, bytes], depth: int
) -> float | None:
    """Resolve a length unit instance to its size in metres."""
    body = instances.get(reference)
    if body is None or depth > _MAX_REFERENCE_DEPTH:
        return None
    si = _SI_UNIT.search(body)
    if si:
        prefix = si.group(1)
        if prefix is None:
            return 1.0
        return _SI_PREFIX.get(prefix.decode("ascii"))
    conversion = _CONVERSION.search(body)
    if not conversion:
        return None
    measure = _MEASURE.search(instances.get(int(conversion.group(1)), b""))
    if not measure:
        return None
    base = _metre_factor(int(measure.group(2)), instances, depth + 1)
    if base is None:
        return None
    value = float(measure.group(1).replace(b"D", b"E").replace(b"d", b"e"))
    return float(f"{value * base:.12g}") if value > 0 else None
