"""Roadmap step 6 acceptance on h343: H-matrix path against the dense Float64 reference (Mac kit 73).

Usage: python3 step6_summary.py RESULT_DIR [--frequencies 10000,20000] [--complex-bound X]
                                [--zero-abs-tolerance QUANTITY=VALUE ...] [--json OUT]

RESULT_DIR holds benchmark_worker.py run JSONs, one worker process per configuration and frequency:
  ref64_<F>.json    dense path, CPU, Float64 (the reference)
  hmat_<F>.json     BLAB_COUPLED_BEM_SOLVER=hmatrix, CPU, Float64
  dense32_<F>.json  dense production path (Metal, Float32), memory baseline only

Criteria per frequency (docs/ROADMAP.md, step 6 and the owner's threshold of 29.11.2026):
  * every output of the reference is present in the H-matrix run with the same shape, all finite;
  * per output and curve (index of all axes but the last; a 1-D output is judged value by value,
    which is the stricter reading): level error <= 0.1 dB within 20 dB of the curve's maximum and
    <= 1 dB in deeper nulls;
  * largest pointwise complex relative error per output and curve. The complex bound is set by the
    owner before step 2 is evaluated; until it is given with --complex-bound the rows are reported
    but the result is undecided (exit 2). Points with an exact reference zero are reported as an
    absolute error and pass only under --zero-abs-tolerance for that quantity (else undecided);
  * peak worker memory of the H-matrix sweep <= 35 % of the smaller dense peak (dense Float64
    reference and dense Float32 production path); an unavailable peak is undecided.
The full acceptance needs every requested frequency and at least 10 and 20 kHz; anything less is
reported as limited and exits 1. Exit 0 only if everything passes, 1 on a failure or a missing or
limited run, 2 if nothing fails but something is undecided. Standard library only.
No timing claim: wall times are single measurements and printed for information only.
"""

import argparse
import array
import base64
import json
import math
import sys
from pathlib import Path

MAIN_DB, FLOOR_DB, NULL_DB = 0.1, 20.0, 1.0
MEMORY_RATIO = 0.35
REQUIRED_HZ = (10000.0, 20000.0)


def decode(entry):
    raw, shape = entry
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("invalid output shape")
    floats = array.array("d")
    floats.frombytes(base64.b64decode(raw, validate=True))
    if len(floats) != 2 * math.prod(shape):
        raise ValueError("output length does not match its shape")
    return shape, [complex(floats[i], floats[i + 1]) for i in range(0, len(floats), 2)]


def curves(shape, values):
    """(curve label, values) per index of all axes but the last; 1-D and scalars value by value."""
    if len(shape) <= 1:
        return [(f"[{i}]", [v]) for i, v in enumerate(values)]
    width = shape[-1]
    out = []
    for c in range(len(values) // width if width else 0):
        index, rest = [], c
        for n in reversed(shape[:-1]):
            index.append(rest % n)
            rest //= n
        out.append(("[" + ",".join(map(str, reversed(index))) + ",:]", values[c * width:(c + 1) * width]))
    return out


def compare_curve(cand, ref, zero_tol):
    """Row dict for one curve: dB errors, complex relative error, zero-reference handling."""
    finite = all(math.isfinite(z.real) and math.isfinite(z.imag) for z in cand + ref)
    peak = max((abs(r) for r in ref), default=0.0)
    row = {"finite": finite, "db_main": 0.0, "db_null": 0.0, "rel": 0.0, "zero_abs": None, "points": len(ref)}
    if not finite or not ref:
        row["status"] = "fail" if not finite else "undecided"
        return row
    floor = peak * 10 ** (-FLOOR_DB / 20)
    for c, r in zip(cand, ref):
        if r == 0:
            row["zero_abs"] = max(row["zero_abs"] or 0.0, abs(c))
            continue
        row["rel"] = max(row["rel"], abs(c - r) / abs(r))
        db = math.inf if c == 0 else abs(20 * math.log10(abs(c) / abs(r)))
        key = "db_main" if abs(r) >= floor else "db_null"
        row[key] = max(row[key], db)
    status = "pass" if row["db_main"] <= MAIN_DB and row["db_null"] <= NULL_DB else "fail"
    if status == "pass" and row["zero_abs"] is not None:
        if zero_tol is None:
            status = "undecided"
        elif row["zero_abs"] > zero_tol:
            status = "fail"
    row["status"] = status
    return row


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def peak_mb(run):
    value = ((run or {}).get("memory_mb") or {}).get("peak_sweep")
    return value if isinstance(value, (int, float)) and value > 0 else None


def evaluate(res, freqs, complex_bound, zero_tol):
    report = {"frequencies": [], "limited": [], "failures": [], "undecided": []}
    missing_required = [f for f in REQUIRED_HZ if not any(math.isclose(f, g) for g in freqs)]
    if missing_required:
        report["limited"].append(f"requested frequencies lack {missing_required} Hz")
    for f in freqs:
        tag = f"{f:g}"
        runs = {name: load(res / f"{name}_{tag}.json") for name in ("ref64", "hmat", "dense32")}
        entry = {"freq_hz": f, "rows": [], "memory": {}}
        report["frequencies"].append(entry)
        if runs["ref64"] is None or runs["hmat"] is None:
            report["failures"].append(f"{tag} Hz: reference or H-matrix run missing/unreadable")
            continue
        ref, hmat = runs["ref64"], runs["hmat"]
        if ref.get("precision") != "float64" or hmat.get("precision") != "float64":
            report["failures"].append(f"{tag} Hz: reference and H-matrix run must both be Float64")
        for name, run, want in (("ref64", ref, None), ("hmat", hmat, "hmatrix")):
            rows = run.get("frequencies") or []
            if len(rows) != 1 or not math.isclose(float(rows[0].get("requested_freq_hz", -1)), f):
                report["failures"].append(f"{tag} Hz: {name} is not a single-frequency run at {tag} Hz")
                continue
            solver = (rows[0].get("diagnostics") or {}).get("coupled_bem_solver")
            if want and solver != want:
                report["failures"].append(f"{tag} Hz: {name} ran coupled_bem_solver={solver!r}, not {want!r}")
            if not want and solver not in (None, "dense"):
                report["failures"].append(f"{tag} Hz: reference ran coupled_bem_solver={solver!r}, not dense")
        ref_out, cand_out = ref.get("outputs") or {}, hmat.get("outputs") or {}
        if not ref_out:
            report["failures"].append(f"{tag} Hz: reference has no outputs")
        for key in sorted(ref_out):
            quantity = key.split(":", 1)[0]
            if key not in cand_out:
                report["failures"].append(f"{tag} Hz: {key} missing in H-matrix run")
                continue
            try:
                rshape, rvals = decode(ref_out[key])
                cshape, cvals = decode(cand_out[key])
            except ValueError as error:
                report["failures"].append(f"{tag} Hz: {key}: {error}")
                continue
            if rshape != cshape:
                report["failures"].append(f"{tag} Hz: {key}: shape {cshape} != reference {rshape}")
                continue
            for (label, rc), (_, cc) in zip(curves(rshape, rvals), curves(cshape, cvals)):
                row = compare_curve(cc, rc, zero_tol.get(quantity))
                if row["status"] == "pass" and complex_bound is not None and row["rel"] > complex_bound:
                    row["status"] = "fail"
                row.update(output=key.split("@", 1)[0], curve=label)
                entry["rows"].append(row)
                if row["status"] != "pass":
                    report["failures" if row["status"] == "fail" else "undecided"].append(
                        f"{tag} Hz: {row['output']} {label} {row['status']}")
        extra = sorted(set(cand_out) - set(ref_out))
        if extra:
            report["failures"].append(f"{tag} Hz: H-matrix run has outputs the reference lacks: {extra}")
        h, r64, d32 = peak_mb(hmat), peak_mb(ref), peak_mb(runs["dense32"])
        dense = [m for m in (r64, d32) if m is not None]
        entry["memory"] = {"hmat_mb": h, "ref64_mb": r64, "dense32_mb": d32,
                           "ratio": h / min(dense) if h is not None and dense else None}
        if runs["dense32"] is None:
            report["limited"].append(f"{tag} Hz: dense Float32 memory baseline missing")
        if entry["memory"]["ratio"] is None:
            report["undecided"].append(f"{tag} Hz: peak memory unavailable")
        elif entry["memory"]["ratio"] > MEMORY_RATIO:
            report["failures"].append(f"{tag} Hz: memory {entry['memory']['ratio']:.1%} of dense > 35 %")
        entry["wall_s"] = {n: (runs[n] or {}).get("wall_s") for n in runs}
    if complex_bound is None:
        report["undecided"].append("complex bound not set (owner decision, roadmap step 2)")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--frequencies", default="10000,20000")
    parser.add_argument("--complex-bound", type=float, help="owner's complex relative error bound")
    parser.add_argument("--zero-abs-tolerance", action="append", default=[], metavar="QUANTITY=VALUE")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    freqs = [float(x) for x in args.frequencies.replace(" ", ",").split(",") if x]
    zero_tol = {}
    for item in args.zero_abs_tolerance:
        name, _, value = item.partition("=")
        zero_tol[name] = float(value)
    if args.complex_bound is not None and not (math.isfinite(args.complex_bound) and args.complex_bound > 0):
        parser.error("--complex-bound must be a positive finite number")
    report = evaluate(args.result_dir, freqs, args.complex_bound, zero_tol)
    for entry in report["frequencies"]:
        print(f"== {entry['freq_hz']:g} Hz")
        for row in entry["rows"]:
            zero = "" if row["zero_abs"] is None else f"  |Δ| at ref=0: {row['zero_abs']:.3g}"
            print(f"  {row['status']:9s} {row['output']} {row['curve']}: max complex rel {row['rel']:.3e}, "
                  f"{row['db_main']:.4f} dB (<=20 dB), {row['db_null']:.3f} dB (nulls){zero}")
        mem = entry.get("memory") or {}
        if mem:
            ratio = "n/a" if mem.get("ratio") is None else f"{mem['ratio']:.1%}"
            print(f"  memory peak MB: hmat {mem.get('hmat_mb')}, dense64 {mem.get('ref64_mb')}, "
                  f"dense32 {mem.get('dense32_mb')} -> {ratio} (criterion <= 35 %)")
        if entry.get("wall_s"):
            print(f"  wall s (single runs, no timing claim): {entry['wall_s']}")
    for label in ("limited", "failures", "undecided"):
        for line in report[label]:
            print(f"{label.upper()}: {line}")
    code = 1 if report["failures"] or report["limited"] else 2 if report["undecided"] else 0
    print({0: "ACCEPTED", 1: "NOT ACCEPTED", 2: "UNDECIDED"}[code])
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
