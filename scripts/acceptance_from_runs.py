"""Owner's acceptance criterion for a candidate run against a Float64 reference run (issue #25).

Usage: python3 scripts/acceptance_from_runs.py CANDIDATE_RUN REFERENCE_RUN [--json OUT]

Each RUN is a worker output folder with frequencies/NNNNNN.json and its .npz arrays (as written by
the worker, e.g. _beat_kit/results/20261129-issue20/B/runs/f32_20000). Per frequency, output and
excitation: largest level error in dB within 20 dB of the reference maximum (criterion 0.1 dB),
in deeper nulls (criterion 1 dB), the normalized error max|Δ|/max|ref|, the largest pointwise
complex relative error, and |Δ| at exact reference zeros. Standard library only (no NumPy): the
.npy members are parsed directly (complex64/complex128/float32/float64, little endian, C order).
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
                arrays[q["id"]] = (shape, flat)
        out[float(meta["freq_hz"])] = arrays
    return out


def _columns(shape, flat):
    """Split into excitations (first axis) of points."""
    if len(shape) < 2:
        return [flat]
    rows = shape[0]
    per = len(flat) // rows
    return [flat[r * per:(r + 1) * per] for r in range(rows)]


def evaluate(candidate, reference):
    floor = 10 ** (-FLOOR_DB / 20)
    result = []
    for f in sorted(reference):
        if f not in candidate:
            continue
        for qid, (shape, ref_flat) in reference[f].items():
            if qid not in candidate[f]:
                continue
            c_shape, cand_flat = candidate[f][qid]
            if c_shape != shape:
                raise ValueError(f"{qid} at {f} Hz: shape {c_shape} vs {shape}")
            row = {"freq_hz": f, "output": qid, "main_db": 0.0, "null_db": 0.0, "normalized": 0.0,
                   "max_relative": 0.0, "zero_ref_abs": 0.0, "pass": True}
            for cand, ref in zip(_columns(shape, cand_flat), _columns(shape, ref_flat)):
                peak = max((abs(v) for v in ref), default=0.0)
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
                if peak > 0:
                    row["normalized"] = max(row["normalized"], worst / peak)
            row["pass"] = row["main_db"] <= MAIN_DB and row["null_db"] <= NULL_DB
            result.append(row)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    rows = evaluate(_load(args.candidate), _load(args.reference))
    print(f"{'f [Hz]':>8}  {'output':45} {'dB ≥-20':>9} {'dB null':>9} {'max|Δ|/max':>11} {'max rel':>9}  ok")
    for r in rows:
        print(f"{r['freq_hz']:8.0f}  {r['output']:45} {r['main_db']:9.4f} {r['null_db']:9.4f} "
              f"{r['normalized']:11.2e} {r['max_relative']:9.2e}  {'yes' if r['pass'] else 'NO'}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return 0 if all(r["pass"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
