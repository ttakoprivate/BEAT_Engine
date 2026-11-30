"""Owner's acceptance criterion for a candidate run against a Float64 reference run (issue #25).

Usage: python3 scripts/acceptance_from_runs.py CANDIDATE_RUN REFERENCE_RUN [--json OUT]

Each RUN is a worker output folder with frequencies/NNNNNN.json and its .npz arrays (as written by
the worker, e.g. _beat_kit/results/20261129-issue20/B/runs/f32_20000). Per frequency, output and
excitation: largest level error in dB within 20 dB of the reference maximum (criterion 0.1 dB),
in deeper nulls (criterion 1 dB), the normalized error max|Δ|/max|ref|, the largest pointwise
complex relative error, and |Δ| at exact reference zeros (in the output's unit; it passes only under
--zero-abs-tolerance, else the row is undecided). Every (frequency, output) of the reference must be
present in the candidate with the same shape; a missing one, non-finite values or an empty
comparison fail, and so do a different target id or physical quantity, a different unit, different axes or quantity metadata (component /
source ids) or a different set of excitation ports; excitations in another order are matched by
port id. Each curve (index of all axes but the last, e.g. excitation × radiation source) is judged
against its own maximum, per frequency over the observation points (polar) and per observation
point over the frequencies (frequency response, --curves). Repeated frequencies are paired by sweep
position and need the same frequency sequence in both runs. Exit 0 only if every row passes (1: a row fails or is missing, 2: undecided rows).
Standard library only (no NumPy): the .npy members are parsed directly (complex64/complex128/
float32/float64, little endian, C order).
"""

import argparse
import ast
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

MAIN_DB, FLOOR_DB, NULL_DB = 0.1, 20.0, 1.0
_FORMATS = {"<c8": ("f", 2), "<c16": ("d", 2), "<f4": ("f", 1), "<f8": ("d", 1)}


def _read_npy(data: bytes):
    if data[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy member")
    major = data[6]
    header_len = struct.unpack("<H" if major == 1 else "<I", data[8:10] if major == 1 else data[8:12])[0]
    start = 10 if major == 1 else 12
    header = ast.literal_eval(data[start:start + header_len].decode("latin1"))
    if header.get("fortran_order"):
        raise ValueError("Fortran-ordered arrays are not supported")
    fmt, width = _FORMATS[header["descr"]]
    shape = tuple(header["shape"])
    count = math.prod(shape) if shape else 1
    values = struct.unpack("<" + fmt * (count * width), data[start + header_len:])
    flat = [complex(values[2 * i], values[2 * i + 1]) for i in range(count)] if width == 2 else \
        [complex(v) for v in values]
    return shape, flat


class Quantity:
    """One output of one frequency: values (row-major), shape, unit, axes, metadata, port ids."""

    def __init__(self, shape, flat, unit, axes, metadata, ports, target_id=None, quantity=None):
        self.shape, self.flat, self.unit, self.axes, self.metadata, self.ports = \
            shape, flat, unit, axes, metadata, ports
        self.target_id, self.quantity = target_id, quantity

    @property
    def has_excitation_axis(self):
        return len(self.shape) >= 2 and (not self.axes or self.axes[0] == "excitation")


def _load(run: Path):
    """[(freq_hz, {output_id: Quantity})] in sweep order (file name = sweep index); a frequency may
    repeat."""
    out = []
    for meta_path in sorted((run / "frequencies").glob("*.json")):
        meta = json.loads(meta_path.read_text())
        ports = meta.get("excitation_port_ids")
        with zipfile.ZipFile(meta_path.parent / meta["arrays_file"]) as archive:
            arrays = {}
            for q in meta["quantities"]:
                shape, flat = _read_npy(archive.read(q["key"] + ".npy"))
                arrays[q["id"]] = Quantity(shape, flat, q.get("unit", ""), q.get("axes"),
                                           q.get("metadata"), ports, q.get("target_id"), q.get("quantity"))
        out.append((float(meta["freq_hz"]), arrays))
    return out


def _pair_sweeps(candidate, reference):
    """[(sweep index, freq, candidate arrays or None, reference arrays)] plus error rows. Unique
    frequencies pair by value; repeated frequencies pair by sweep position and need the same
    frequency sequence in both runs (REVIEW-27-19b782d P2)."""
    ref_f = [f for f, _ in reference]
    cand_f = [f for f, _ in candidate]
    if len(set(ref_f)) == len(ref_f) and len(set(cand_f)) == len(cand_f):
        by_f = dict(candidate)
        pairs = [(i, f, by_f.get(f), arrays) for i, (f, arrays) in enumerate(reference)]
        extra = [{"freq_hz": f, "sweep_index": None, "output": "*", "unit": "", "curve": None,
                  "status": "not in reference"} for f in cand_f if f not in set(ref_f)]
        return pairs, extra
    if cand_f != ref_f:
        return [], [{"freq_hz": None, "sweep_index": None, "output": "*", "unit": "", "curve": None,
                     "status": "repeated frequencies with different sweep grids"}]
    return [(i, f, candidate[i][1], arrays) for i, (f, arrays) in enumerate(reference)], []


def _curves(shape, flat):
    """Curves along the last axis, one per index of all leading axes (excitation, radiation source,
    ...): [(leading index tuple, values)]. Each curve has its own maximum."""
    if len(shape) <= 1:
        return [((), list(flat))]
    points = shape[-1]
    leading = shape[:-1]
    curves = []
    for c in range(math.prod(leading)):
        index, rest = [], c
        for size in reversed(leading):
            index.append(rest % size)
            rest //= size
        curves.append((tuple(reversed(index)), flat[c * points:(c + 1) * points]))
    return curves


METADATA_RTOL = 1e-5   # numbers in metadata carry the run's precision (Float32 vs Float64)


_DISCRETE_SUFFIXES = ("offsets", "offset", "counts", "count", "index", "indices", "ids", "id")


def _is_discrete(key):
    """Partition and index data by field name (interface_offsets, interface_counts,
    physical_driver_orbit_counts, ..._indices, ..._ids): compared exactly. Everything else numeric
    is physical (areas, points_m, ...) and compared within METADATA_RTOL, 10 and 10.0 alike."""
    return key is not None and key.lower().split("_")[-1] in _DISCRETE_SUFFIXES


def _is_location(key):
    """Coordinates in metres (points_m, ..._m): the identity of a point, compared numerically
    exactly (10 == 10.0) with no tolerance, so close points cannot swap unnoticed."""
    return key is not None and key.lower().endswith("_m")


def _same_metadata(a, b, key=None, tolerant=True):
    """Equal ids, strings and structure; discrete fields (by name) exactly; locations numerically
    exactly; other numbers within METADATA_RTOL when `tolerant` (Float32 vs Float64 writing of the
    two runs; REVIEW-27-a334c0b P2, REVIEW-27-66f166c, REVIEW-27-bab4ae8). Within one run (the
    layout over the sweep) `tolerant=False`: every number numerically exact."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if _is_discrete(key):
            return type(a) is type(b) and a == b
        a, b = float(a), float(b)
        if not tolerant or _is_location(key):
            return a == b or (math.isnan(a) and math.isnan(b))
        if not (math.isfinite(a) and math.isfinite(b)):
            return a == b or (math.isnan(a) and math.isnan(b))
        return abs(a - b) <= METADATA_RTOL * max(abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_metadata(a[k], b[k], k, tolerant) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_metadata(x, y, key, tolerant) for x, y in zip(a, b))
    return a == b


def _align(cand: Quantity, ref: Quantity):
    """Candidate values in the reference's excitation order, or (None, reason)."""
    # the output id is a name; target and physical quantity identify what was observed
    # (REVIEW-27-11a3dd8)
    if cand.target_id != ref.target_id:
        return None, f"target {cand.target_id!r} vs {ref.target_id!r}"
    if cand.quantity != ref.quantity:
        return None, f"quantity {cand.quantity!r} vs {ref.quantity!r}"
    if cand.unit != ref.unit:
        return None, f"unit {cand.unit!r} vs {ref.unit!r}"
    if cand.axes != ref.axes:
        return None, f"axes {cand.axes} vs {ref.axes}"
    if not _same_metadata(cand.metadata, ref.metadata):
        return None, "metadata differ (component / source ids)"
    if cand.shape != ref.shape:
        return None, f"shape {cand.shape} vs {ref.shape}"
    # the port set belongs to every output, also to one synthesized from weighted excitations
    # without an excitation axis of its own (REVIEW-27-7d7a8f6)
    if ref.ports is None and cand.ports is None:
        return cand.flat, None
    if ref.ports is None or cand.ports is None:
        return None, "excitation port ids missing in one run"
    if len(set(ref.ports)) != len(ref.ports) or len(set(cand.ports)) != len(cand.ports) \
            or sorted(cand.ports) != sorted(ref.ports):
        return None, f"excitation ports {cand.ports} vs {ref.ports}"
    if not ref.has_excitation_axis:
        # a synthesized output: its weights follow the port order, so the order must agree too
        if cand.ports != ref.ports:
            return None, f"synthesized from ports in another order: {cand.ports} vs {ref.ports}"
        return cand.flat, None
    if len(ref.ports) != ref.shape[0]:
        return None, f"excitation axis of {ref.shape[0]} for {len(ref.ports)} ports"
    per = len(cand.flat) // cand.shape[0]
    position = {port: i for i, port in enumerate(cand.ports)}
    flat = []
    for port in ref.ports:
        i = position[port]
        flat.extend(cand.flat[i * per:(i + 1) * per])
    return flat, None


def _curve_label(index, ref: Quantity):
    if not index:
        return "-"
    parts = []
    for axis, i in enumerate(index):
        name = ref.axes[axis] if ref.axes and axis < len(ref.axes) else \
            ("excitation" if axis == 0 and ref.has_excitation_axis else f"axis{axis}")
        if name == "excitation" and ref.ports:
            parts.append(str(ref.ports[i]))
        else:
            parts.append(f"{name}[{i}]")
    return ",".join(parts)


def _judge(row, cand, ref, zero_abs_tolerance):
    """Fill row with the criterion for one curve (reference maximum over the curve's points)."""
    floor = 10 ** (-FLOOR_DB / 20)
    row.update({"main_db": 0.0, "null_db": 0.0, "normalized": 0.0, "max_relative": 0.0,
                "zero_ref_abs": 0.0})
    values = list(cand) + list(ref)
    if not ref or not all(math.isfinite(v.real) and math.isfinite(v.imag) for v in values):
        row["status"] = "non-finite or empty"
        return row
    peak = max(abs(v) for v in ref)
    worst = 0.0
    for p, r in zip(cand, ref):
        a, delta = abs(r), abs(p - r)
        worst = max(worst, delta)
        if a == 0:
            row["zero_ref_abs"] = max(row["zero_ref_abs"], delta)
            continue
        level = abs(20 * math.log10(abs(p) / a)) if p != 0 else math.inf
        row["max_relative"] = max(row["max_relative"], delta / a)
        key = "main_db" if a >= floor * peak else "null_db"
        row[key] = max(row[key], level)
    row["normalized"] = worst / peak if peak > 0 else (0.0 if worst == 0 else math.inf)
    if not (row["main_db"] <= MAIN_DB and row["null_db"] <= NULL_DB):
        row["status"] = "fail"
    elif row["zero_ref_abs"] == 0:
        row["status"] = "pass"
    elif zero_abs_tolerance is None:
        row["status"] = "undecided"
    else:
        row["status"] = "pass" if row["zero_ref_abs"] <= zero_abs_tolerance else "fail"
    return row


def evaluate(candidate, reference, zero_abs_tolerance=None, kinds=("polar", "response")):
    """Rows for the reference grid.

    `polar`: per sweep point, output and curve (index of all axes but the last), the points of the
    last axis judged against the curve's maximum at that frequency.
    `response`: per output, curve and observation point, the frequency response over the sweep
    judged against its maximum over the frequencies (ROADMAP definition; REVIEW-27-19b782d P1).
    """
    pairs, result = _pair_sweeps(candidate, reference)
    aligned = []          # (sweep index, freq, output id, reference quantity, candidate values)
    for i, f, cand_arrays, ref_arrays in pairs:
        for qid, ref in ref_arrays.items():
            base = {"freq_hz": f, "sweep_index": i, "output": qid, "unit": ref.unit}
            if cand_arrays is None or qid not in cand_arrays:
                result.append({**base, "curve": None, "status": "missing"})
                continue
            cand_flat, reason = _align(cand_arrays[qid], ref)
            if reason is not None:
                result.append({**base, "curve": None, "status": reason})
                continue
            aligned.append((i, f, qid, ref, cand_flat))
        if cand_arrays is not None:
            for qid in cand_arrays:
                if qid not in ref_arrays:
                    result.append({"freq_hz": f, "sweep_index": i, "output": qid, "unit": "", "curve": None,
                                   "status": "not in reference"})
    if "polar" in kinds:
        for i, f, qid, ref, cand_flat in aligned:
            for (index, cand), (_, refc) in zip(_curves(ref.shape, cand_flat), _curves(ref.shape, ref.flat)):
                row = {"kind": "polar", "freq_hz": f, "sweep_index": i, "output": qid, "unit": ref.unit,
                       "curve": _curve_label(index, ref)}
                result.append(_judge(row, cand, refc, zero_abs_tolerance))
    if "response" in kinds:
        series = {}       # (output, curve label, point) -> ([candidate], [reference])
        # a series joins the same array position over the sweep: only valid while the point layout
        # (shape, axes, metadata such as points_m / source ids, target, quantity, unit) stays the
        # same (REVIEW-27-a0fbb0a P1, REVIEW-27-a334c0b P1)
        layout, changed = {}, set()
        for _, _, qid, ref, _ in aligned:
            key = (tuple(ref.shape), json.dumps(ref.axes), ref.target_id, ref.quantity, ref.unit)
            first = layout.setdefault(qid, (key, ref.metadata))   # REVIEW-27-a334c0b P1
            if first[0] != key or not _same_metadata(first[1], ref.metadata, tolerant=False):
                changed.add(qid)
        for qid in sorted(changed):
            result.append({"kind": "response", "freq_hz": None, "sweep_index": None, "output": qid, "unit": "",
                           "curve": None, "status": "point layout changes over the sweep"})
        for _, _, qid, ref, cand_flat in aligned:
            if qid in changed:
                continue
            for (index, cand), (_, refc) in zip(_curves(ref.shape, cand_flat), _curves(ref.shape, ref.flat)):
                label = _curve_label(index, ref)
                for point, (p, r) in enumerate(zip(cand, refc)):
                    entry = series.setdefault((qid, label, point, ref.unit), ([], []))
                    entry[0].append(p)
                    entry[1].append(r)
        for (qid, label, point, unit), (cand, refc) in series.items():
            if len(refc) < 2:
                continue  # one frequency: no response curve beyond the polar statement
            row = {"kind": "response", "freq_hz": None, "sweep_index": None, "output": qid, "unit": unit,
                   "curve": f"{label}@{point}"}
            result.append(_judge(row, cand, refc, zero_abs_tolerance))
    return result


def _json_safe(value):
    """Strict JSON: non-finite numbers as the strings "inf", "-inf", "nan" (REVIEW-27-a0fbb0a P2)."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def exit_code(rows):
    if not rows or any(r["status"] not in ("pass", "undecided") for r in rows):
        return 1
    return 2 if any(r["status"] == "undecided" for r in rows) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--zero-abs-tolerance", type=float, default=None,
                        help="absolute tolerance (output unit) at exact reference zeros")
    parser.add_argument("--curves", choices=("both", "polar", "response"), default="both",
                        help="polar: over the observation points per frequency; response: over the "
                             "frequencies per observation point (default: both)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    kinds = ("polar", "response") if args.curves == "both" else (args.curves,)
    rows = evaluate(_load(args.candidate), _load(args.reference), args.zero_abs_tolerance, kinds)
    print(f"{'kind':>8} {'f [Hz]':>8}  {'output':45} {'curve':>22} {'dB ≥-20':>9} {'dB null':>9} "
          f"{'max|Δ|/max':>11} {'max rel':>9} {'|Δ| at 0':>9}  status")
    for r in rows:
        curve = "-" if r["curve"] is None else r["curve"]
        f = "all" if r["freq_hz"] is None else f"{r['freq_hz']:.0f}"
        kind = r.get("kind", "-")
        if "main_db" in r:
            print(f"{kind:>8} {f:>8}  {r['output']:45} {curve:>22} {r['main_db']:9.4f} {r['null_db']:9.4f} "
                  f"{r['normalized']:11.2e} {r['max_relative']:9.2e} {r['zero_ref_abs']:9.2e} {r['unit']:>4}  "
                  f"{r['status']}")
        else:
            print(f"{kind:>8} {f:>8}  {r['output']:45} {curve:>22}  {r['status']}")
    if not rows:
        print("no comparisons")
    if args.json:
        args.json.write_text(json.dumps(_json_safe(rows), indent=1, allow_nan=False))
    return exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
