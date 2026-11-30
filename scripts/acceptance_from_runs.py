"""Owner's acceptance criterion for a candidate run against a Float64 reference run (issue #25).

Usage: python3 scripts/acceptance_from_runs.py CANDIDATE_RUN REFERENCE_RUN [--json OUT]

Each RUN is a worker output folder with frequencies/NNNNNN.json and its .npz arrays (as written by
the worker, e.g. _beat_kit/results/20261129-issue20/B/runs/f32_20000). Per frequency, output and
excitation: largest level error in dB within 20 dB of the reference maximum (criterion 0.1 dB),
in deeper nulls (criterion 1 dB), the normalized error max|Δ|/max|ref|, the largest pointwise
complex relative error, and |Δ| at exact reference zeros (in the output's unit; it passes only under
--zero-abs-tolerance, else the row is undecided). Every (frequency, output) of the reference must be
present in the candidate with the same shape; a missing one, non-finite values or an empty
comparison fail, and so do a different unit, different axes or quantity metadata (component /
source ids) or a different set of excitation ports; excitations in another order are matched by
port id. Each curve (index of all axes but the last, e.g. excitation × radiation source) is judged
against its own maximum. Exit 0 only if every row passes (1: a row fails or is missing, 2: undecided rows).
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

    def __init__(self, shape, flat, unit, axes, metadata, ports):
        self.shape, self.flat, self.unit, self.axes, self.metadata, self.ports = \
            shape, flat, unit, axes, metadata, ports

    @property
    def has_excitation_axis(self):
        return len(self.shape) >= 2 and (not self.axes or self.axes[0] == "excitation")


def _load(run: Path):
    out = {}
    for meta_path in sorted((run / "frequencies").glob("*.json")):
        meta = json.loads(meta_path.read_text())
        ports = meta.get("excitation_port_ids")
        with zipfile.ZipFile(meta_path.parent / meta["arrays_file"]) as archive:
            arrays = {}
            for q in meta["quantities"]:
                shape, flat = _read_npy(archive.read(q["key"] + ".npy"))
                arrays[q["id"]] = Quantity(shape, flat, q.get("unit", ""), q.get("axes"),
                                           q.get("metadata"), ports)
        out[float(meta["freq_hz"])] = arrays
    return out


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


def _align(cand: Quantity, ref: Quantity):
    """Candidate values in the reference's excitation order, or (None, reason)."""
    if cand.unit != ref.unit:
        return None, f"unit {cand.unit!r} vs {ref.unit!r}"
    if cand.axes != ref.axes:
        return None, f"axes {cand.axes} vs {ref.axes}"
    if cand.metadata != ref.metadata:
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


def evaluate(candidate, reference, zero_abs_tolerance=None):
    """One row per frequency, output and curve (excitation and further leading axes) of the
    reference grid; the points of a curve are its last axis."""
    floor = 10 ** (-FLOOR_DB / 20)
    result = []
    for f in sorted(reference):
        for qid, ref in reference[f].items():
            base = {"freq_hz": f, "output": qid, "unit": ref.unit}
            if f not in candidate or qid not in candidate[f]:
                result.append({**base, "curve": None, "status": "missing"})
                continue
            cand_flat, reason = _align(candidate[f][qid], ref)
            if reason is not None:
                result.append({**base, "curve": None, "status": reason})
                continue
            for (index, cand), (_, refc) in zip(_curves(ref.shape, cand_flat), _curves(ref.shape, ref.flat)):
                row = {**base, "curve": _curve_label(index, ref), "main_db": 0.0, "null_db": 0.0,
                       "normalized": 0.0, "max_relative": 0.0, "zero_ref_abs": 0.0}
                values = list(cand) + list(refc)
                if not refc or not all(math.isfinite(v.real) and math.isfinite(v.imag) for v in values):
                    row["status"] = "non-finite or empty"
                    result.append(row)
                    continue
                peak = max(abs(v) for v in refc)
                worst = 0.0
                for p, r in zip(cand, refc):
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
                result.append(row)
    for f in sorted(candidate):
        for qid in candidate[f]:
            if f not in reference or qid not in reference[f]:
                result.append({"freq_hz": f, "output": qid, "unit": "", "curve": None,
                               "status": "not in reference"})
    return result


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
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    rows = evaluate(_load(args.candidate), _load(args.reference), args.zero_abs_tolerance)
    print(f"{'f [Hz]':>8}  {'output':45} {'curve':>16} {'dB ≥-20':>9} {'dB null':>9} {'max|Δ|/max':>11} "
          f"{'max rel':>9} {'|Δ| at 0':>9}  status")
    for r in rows:
        exc = "-" if r["curve"] is None else r["curve"]
        if "main_db" in r:
            print(f"{r['freq_hz']:8.0f}  {r['output']:45} {exc:>16} {r['main_db']:9.4f} {r['null_db']:9.4f} "
                  f"{r['normalized']:11.2e} {r['max_relative']:9.2e} {r['zero_ref_abs']:9.2e} {r['unit']:>4}  "
                  f"{r['status']}")
        else:
            print(f"{r['freq_hz']:8.0f}  {r['output']:45} {exc:>16}  {r['status']}")
    if not rows:
        print("no comparisons")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
