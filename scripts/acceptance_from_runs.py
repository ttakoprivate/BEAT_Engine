"""Owner's acceptance criterion for a candidate run against a Float64 reference run (issue #25).

Usage: python3 scripts/acceptance_from_runs.py CANDIDATE_RUN REFERENCE_RUN [--json OUT]

Each RUN is a worker output folder with frequencies/NNNNNN.json and its .npz arrays (as written by
the worker, e.g. _beat_kit/results/20261129-issue20/B/runs/f32_20000). Per frequency, output and
excitation: largest level error in dB within 20 dB of the reference maximum (criterion 0.1 dB),
in deeper nulls (criterion 1 dB), the normalized error max|Δ|/max|ref|, the largest pointwise
complex relative error, and |Δ| at exact reference zeros (in the output's unit; it passes only under
--zero-abs-tolerance, else the row is undecided). Every (frequency, output) of the reference must be
present in the candidate with the same shape; a missing one, non-finite values or an empty
comparison fail. Exit 0 only if every row passes (1: a row fails or is missing, 2: undecided rows).
Standard library only (no NumPy): the .npy members are parsed directly (complex64/complex128/
float32/float64, little endian, C order); the first array axis is the excitation.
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


def _load(run: Path):
    out = {}
    for meta_path in sorted((run / "frequencies").glob("*.json")):
        meta = json.loads(meta_path.read_text())
        with zipfile.ZipFile(meta_path.parent / meta["arrays_file"]) as archive:
            arrays = {}
            for q in meta["quantities"]:
                shape, flat = _read_npy(archive.read(q["key"] + ".npy"))
                arrays[q["id"]] = (shape, flat, q.get("unit", ""))
        out[float(meta["freq_hz"])] = arrays
    return out


def _columns(shape, flat):
    """Split into excitations (first axis) of points."""
    if len(shape) < 2:
        return [flat]
    rows = shape[0]
    per = len(flat) // rows
    return [flat[r * per:(r + 1) * per] for r in range(rows)]


def evaluate(candidate, reference, zero_abs_tolerance=None):
    """One row per frequency, output and excitation of the reference grid."""
    floor = 10 ** (-FLOOR_DB / 20)
    result = []
    for f in sorted(reference):
        for qid, (shape, ref_flat, unit) in reference[f].items():
            base = {"freq_hz": f, "output": qid, "unit": unit}
            if f not in candidate or qid not in candidate[f]:
                result.append({**base, "excitation": None, "status": "missing"})
                continue
            c_shape, cand_flat, _ = candidate[f][qid]
            if c_shape != shape:
                result.append({**base, "excitation": None, "status": f"shape {c_shape} vs {shape}"})
                continue
            for e, (cand, ref) in enumerate(zip(_columns(shape, cand_flat), _columns(shape, ref_flat))):
                row = {**base, "excitation": e, "main_db": 0.0, "null_db": 0.0, "normalized": 0.0,
                       "max_relative": 0.0, "zero_ref_abs": 0.0}
                values = list(cand) + list(ref)
                if not ref or not all(math.isfinite(v.real) and math.isfinite(v.imag) for v in values):
                    row["status"] = "non-finite or empty"
                    result.append(row)
                    continue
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
                result.append(row)
    for f in sorted(candidate):
        for qid in candidate[f]:
            if f not in reference or qid not in reference[f]:
                result.append({"freq_hz": f, "output": qid, "unit": "", "excitation": None,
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
    print(f"{'f [Hz]':>8}  {'output':45} {'exc':>4} {'dB ≥-20':>9} {'dB null':>9} {'max|Δ|/max':>11} "
          f"{'max rel':>9} {'|Δ| at 0':>9}  status")
    for r in rows:
        exc = "-" if r["excitation"] is None else str(r["excitation"])
        if "main_db" in r:
            print(f"{r['freq_hz']:8.0f}  {r['output']:45} {exc:>4} {r['main_db']:9.4f} {r['null_db']:9.4f} "
                  f"{r['normalized']:11.2e} {r['max_relative']:9.2e} {r['zero_ref_abs']:9.2e} {r['unit']:>4}  "
                  f"{r['status']}")
        else:
            print(f"{r['freq_hz']:8.0f}  {r['output']:45} {exc:>4}  {r['status']}")
    if not rows:
        print("no comparisons")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
