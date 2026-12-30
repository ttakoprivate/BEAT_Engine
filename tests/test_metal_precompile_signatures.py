"""Source check: the compiled Metal worker's precompile list matches the 64-bit gather entries.

The Metal precompile inventory names exact argument types; a stale type is only reported on a
Metal runner ("No matching host method"). PR #38 review: the fork moved the singular gather
destination entries to Int64 (2b6de9b) while upstream's inventory still named Int32.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "beat_engine"
HOST = ROOT / "julia_engine" / "BeatEngineCompiledMetalBundle" / "src" / "MetalHostPrecompile.jl"
SINGULAR = ROOT / "julia_local" / "src" / "BeatEngineMetalSingular.jl"


def _registered(name):
    source = HOST.read_text(encoding="utf-8")
    match = re.search(r"add\(core\." + re.escape(name) + r",\s*\((.*?)\)\)\n", source, re.S)
    assert match, name
    return [t.strip() for t in re.sub(r"\s+", " ", match.group(1)).split(",")]


def test_gather_map_registration_matches_entries_type():
    source = SINGULAR.read_text(encoding="utf-8")
    entries = re.search(r"function _metal_build_singular_gather_map\(\s*entries::(Vector\{Int\d+\})", source)
    values = re.search(
        r"function _metal_build_singular_gather_map\(\s*entries::\S+,\s*values::(Vector\{Int\d+\})", source
    )
    assert entries and values
    assert _registered("_metal_build_singular_gather_map")[:2] == [entries.group(1), values.group(1)]


def test_fill_inputs_registers_int64_entries_and_int32_values():
    types = _registered("_metal_fill_singular_gather_inputs!")
    assert types[:6] == ["Vector{Int64}", "Vector{Int32}"] * 3
    # The gather tables allocate exactly these element types for the six output vectors.
    source = SINGULAR.read_text(encoding="utf-8")
    for name, element in (
        ("row_entries", "Int64"),
        ("rhs_entries", "Int64"),
        ("block_entries", "Int64"),
        ("row_values", "Int32"),
        ("rhs_columns", "Int32"),
        ("block_values", "Int32"),
    ):
        assert re.search(rf"{name} = Vector\{{{element}\}}\(undef", source), name
