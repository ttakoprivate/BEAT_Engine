"""Roadmap step 6 acceptance on h343: H-matrix path against the dense Float64 reference (Mac kit 73).

Usage: python3 step6_summary.py RESULT_DIR --request REQUEST.json [--commit SHA]
                                [--frequencies 10000,20000] [--complex-bound X]
                                [--zero-abs-tolerance QUANTITY=VALUE ...] [--json OUT]

RESULT_DIR holds benchmark_worker.py run JSONs, one worker process per configuration and frequency:
  ref64_<F>.json    dense path, CPU, Float64 (the reference)
  hmat_<F>.json     BLAB_COUPLED_BEM_SOLVER=hmatrix, CPU, Float64
  dense32_<F>.json  dense production path (Metal, Float32), memory baseline only

Criteria per frequency (docs/ROADMAP.md, step 6 and the owner's threshold of 29.11.2026):
  * comparison identity: all three runs are single-frequency runs at that frequency from the same
    commit (and --commit, if given) and the same case; ref64 is cpu/float64/dense, hmat is
    cpu/float64/hmatrix, dense32 is metal/float32/dense, both as requested (worker header) and as
    effectively run (row diagnostics bem_backend/precision; missing counts as a mismatch);
  * completeness: every output named in the captured request (--request) is present in the reference
    and the H-matrix run with the same shape and at least one value, every curve has at least one
    point, and outputs whose first axis is the excitation have one row per requested excitation;
    exterior pressure has [excitation, observation] (unweighted) or [observation] (weighted) with one
    observation per requested point (options.points_m).
    Without --request completeness is not established and the result is undecided;
  * every output of the reference is present in the H-matrix run with the same shape, all finite;
  * per output and curve (index of all axes but the last; a 1-D output is judged value by value,
    which is the stricter reading): level error <= 0.1 dB within 20 dB of the curve's maximum and
    <= 1 dB in deeper nulls;
  * largest pointwise complex relative error per output and curve. The complex bound is set by the
    owner before step 2 is evaluated; until it is given with --complex-bound the rows are reported
    but the result is undecided (exit 2). Points with an exact reference zero are reported as an
    absolute error and pass only under --zero-abs-tolerance for that quantity (else undecided).
    A criterion that is already exceeded makes the curve fail, whatever else is undecided;
  * peak worker memory of the H-matrix sweep <= 35 % of the smaller dense peak (dense Float64
    reference and dense Float32 production path). Both dense peaks must be positive and finite and
    all three runs must use the same measurement method; otherwise memory is undecided, unless the
    H-matrix peak already exceeds 35 % of an available dense peak (then it fails).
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
# Coupled-driver quantities whose first axis is "excitation" (BeatEngineCompiledDriver.jl, quantity_wire).
EXCITATION_LEADING = {
    "fem_nodal_pressure",
    "bem_boundary_pressure",
    "bem_boundary_neumann",
    "interface_average_normal_velocity",
    "interface_normal_derivative",
    "diaphragm_velocity",
    "voice_coil_current",
    "interface_radiated_pressure",
    "exterior_pressure",
}
# name: (backend, precision, coupled_bem_solver values accepted)
ROLES = {
    "ref64": ("cpu", "float64", (None, "dense")),
    "hmat": ("cpu", "float64", ("hmatrix",)),
    "dense32": ("metal", "float32", (None, "dense")),
}
METHOD_KEYS = ("metric", "scope", "peak_kind")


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
        out.append(("[" + ",".join(map(str, reversed(index))) + ",:]", values[c * width : (c + 1) * width]))
    return out


def compare_curve(cand, ref, zero_tol, complex_bound=None):
    """Row dict for one curve: dB errors, complex relative error, zero-reference handling.

    Any exceeded criterion fails the curve; only then are missing bounds or tolerances undecided."""
    finite = all(math.isfinite(z.real) and math.isfinite(z.imag) for z in cand + ref)
    peak = max((abs(r) for r in ref), default=0.0)
    row = {"finite": finite, "db_main": 0.0, "db_null": 0.0, "rel": 0.0, "zero_abs": None, "points": len(ref)}
    if not finite or not ref or len(cand) != len(ref):
        row["status"] = "fail"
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
    failed = (
        row["db_main"] > MAIN_DB
        or row["db_null"] > NULL_DB
        or (complex_bound is not None and row["rel"] > complex_bound)
        or (row["zero_abs"] is not None and zero_tol is not None and not row["zero_abs"] <= zero_tol)
    )
    undecided = row["zero_abs"] is not None and zero_tol is None
    row["status"] = "fail" if failed else "undecided" if undecided else "pass"
    return row


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def peak_mb(run):
    value = ((run or {}).get("memory_mb") or {}).get("peak_sweep")
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    return value if ok else None


def method(run):
    measurement = (run or {}).get("memory_measurement") or {}
    return tuple(measurement.get(k) for k in METHOD_KEYS)


def check_identity(tag, f, runs, commit, report):
    """Frequency, commit, case, backend, effective precision and solver of all present runs."""
    present = {n: r for n, r in runs.items() if r is not None}
    for name, run in present.items():
        backend, precision, solvers = ROLES[name]
        if run.get("backend") != backend or run.get("precision") != precision:
            report["failures"].append(
                f"{tag} Hz: {name} ran {run.get('backend')}/{run.get('precision')}, not {backend}/{precision}"
            )
        rows = run.get("frequencies") or []
        try:
            at_f = len(rows) == 1 and math.isclose(float(rows[0].get("requested_freq_hz")), f)
        except (TypeError, ValueError):
            at_f = False
        if not at_f:
            report["failures"].append(f"{tag} Hz: {name} is not a single-frequency run at {tag} Hz")
            continue
        diagnostics = rows[0].get("diagnostics") or {}
        effective = (diagnostics.get("bem_backend"), diagnostics.get("precision"))
        if effective != (backend, precision):
            report["failures"].append(
                f"{tag} Hz: {name} effectively ran {effective[0]}/{effective[1]} "
                f"(row diagnostics), not {backend}/{precision}"
            )
        solver = diagnostics.get("coupled_bem_solver")
        if solver not in solvers:
            report["failures"].append(f"{tag} Hz: {name} ran coupled_bem_solver={solver!r}, not {solvers[-1]!r}")
    for field in ("commit", "case"):
        values = {n: r.get(field) for n, r in present.items()}
        if any(not v for v in values.values()) or len(set(values.values())) > 1:
            report["failures"].append(f"{tag} Hz: runs differ in or lack {field}: {values}")
    if commit:
        stale = {
            n: r.get("commit")
            for n, r in present.items()
            if not str(r.get("commit") or "x").startswith(commit) and not commit.startswith(str(r.get("commit")))
        }
        if stale:
            report["failures"].append(f"{tag} Hz: runs are not from commit {commit}: {stale}")


def requested_outputs(request):
    """{"quantity:id": output spec} and the number of excitations named in a captured request."""
    outputs = {f"{o['quantity']}:{o['id']}": o for o in request.get("outputs") or []}
    return outputs, len(request.get("excitation_port_ids") or [])


def output_name(key):
    """ "quantity:id" of a worker output key "quantity:id@index:frequency" (ids may contain @)."""
    return key.rsplit("@", 1)[0]


def selected_weights(options, freq, request_freqs):
    """Excitation weights the driver uses for `freq` (BeatEngineCompiledDriver exterior_pressure).

    A non-empty excitation_weights_sweep selects the row of the requested frequency, otherwise
    excitation_weights applies. An empty selection means per-excitation pressures. Returns
    (weights, None) or (None, reason) when the row cannot be told from the captured request."""
    sweep = options.get("excitation_weights_sweep") or []
    if not sweep:
        return list(options.get("excitation_weights") or []), None
    freqs = request_freqs if isinstance(request_freqs, list) else []
    if len(sweep) != len(freqs):
        return None, f"excitation_weights_sweep has {len(sweep)} rows for {len(freqs)} requested frequencies"
    try:
        captured = [float(g) for g in freqs]
    except (TypeError, ValueError):
        return None, "frequencies_hz of the captured request are not numbers"
    # Same rule as benchmark_worker.weight_row_indices for a single-frequency run: an exact match
    # wins over a close one; candidate positions with different rows cannot be told apart.
    candidates = [i for i, g in enumerate(captured) if g == freq] or [
        i for i, g in enumerate(captured) if math.isclose(g, freq, rel_tol=1e-9, abs_tol=1e-6)
    ]
    if not candidates:
        return None, f"no excitation_weights_sweep row for {freq:g} Hz in the captured request"
    if len({json.dumps(sweep[i], sort_keys=True) for i in candidates}) > 1:
        return None, f"{freq:g} Hz matches sweep positions {candidates} with different excitation weights"
    return list(sweep[candidates[0]] or []), None


def shape_problem(quantity, spec, shape, excitations, freq=None, request_freqs=None):
    """Why `shape` does not fit the request (None if it does), per the driver's quantity_wire axes."""
    options = (spec or {}).get("options") or {}
    points = options.get("points_m")
    n_points = len(points) if isinstance(points, list) else None
    if quantity == "exterior_pressure":
        weights, reason = selected_weights(options, freq, request_freqs)
        if reason:
            return reason
    if quantity == "exterior_pressure" and weights:
        expected = [n_points]  # weighted synthesis: axis "observation" only
        return None if n_points is not None and shape == expected else f"expected [observation] = {expected}"
    if quantity == "exterior_pressure":
        expected = [excitations, n_points]
        return (
            None if n_points is not None and shape == expected else f"expected [excitation, observation] = {expected}"
        )
    if quantity == "interface_radiated_pressure":
        ok = n_points is not None and len(shape) == 3 and shape[0] == excitations and shape[-1] == n_points
        return None if ok else f"expected [excitation={excitations}, radiation_source, observation={n_points}]"
    if quantity in EXCITATION_LEADING and shape[:1] != [excitations]:
        return f"no row per requested excitation ({excitations})"
    return None


def evaluate(res, freqs, complex_bound, zero_tol, request=None, commit=None):
    report = {"frequencies": [], "limited": [], "failures": [], "undecided": []}
    wanted, excitations = requested_outputs(request) if request is not None else ({}, 0)
    if request is None:
        report["undecided"].append("no captured request (--request): requested outputs not checked")
    elif not wanted or excitations < 1:
        report["failures"].append("captured request names no outputs or no excitations")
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
        check_identity(tag, f, runs, commit, report)
        ref_out, cand_out = ref.get("outputs") or {}, hmat.get("outputs") or {}
        if not ref_out:
            report["failures"].append(f"{tag} Hz: reference has no outputs")
        for name, outputs in (("reference", ref_out), ("H-matrix run", cand_out)):
            have = {output_name(k) for k in outputs}
            lacking = sorted(set(wanted) - have)
            if lacking:
                report["failures"].append(f"{tag} Hz: {name} lacks requested outputs {lacking}")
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
            if not rvals or not curves(rshape, rvals):
                report["failures"].append(f"{tag} Hz: {key}: no values (shape {rshape})")
                continue
            problem = (
                shape_problem(
                    quantity, wanted.get(output_name(key)), rshape, excitations, f, request.get("frequencies_hz")
                )
                if request is not None
                else None
            )
            if problem:
                report["failures"].append(f"{tag} Hz: {key}: shape {rshape} does not fit the request: {problem}")
            for (label, rc), (_, cc) in zip(curves(rshape, rvals), curves(cshape, cvals)):
                row = compare_curve(cc, rc, zero_tol.get(quantity), complex_bound)
                row.update(output=output_name(key), curve=label)
                entry["rows"].append(row)
                if row["status"] != "pass":
                    report["failures" if row["status"] == "fail" else "undecided"].append(
                        f"{tag} Hz: {row['output']} {label} {row['status']}"
                    )
        extra = sorted(set(cand_out) - set(ref_out))
        if extra:
            report["failures"].append(f"{tag} Hz: H-matrix run has outputs the reference lacks: {extra}")
        h, r64, d32 = peak_mb(hmat), peak_mb(ref), peak_mb(runs["dense32"])
        dense = [m for m in (r64, d32) if m is not None]
        methods = {n: method(runs[n]) for n in runs if runs[n] is not None}
        comparable = len(set(methods.values())) == 1 and None not in next(iter(methods.values()))
        complete = h is not None and len(dense) == 2 and comparable
        entry["memory"] = {
            "hmat_mb": h,
            "ref64_mb": r64,
            "dense32_mb": d32,
            "ratio": h / min(dense) if complete else None,
            "method": {n: dict(zip(METHOD_KEYS, m)) for n, m in methods.items()},
        }
        if runs["dense32"] is None:
            report["limited"].append(f"{tag} Hz: dense Float32 memory baseline missing")
        if complete:
            if entry["memory"]["ratio"] > MEMORY_RATIO:
                report["failures"].append(f"{tag} Hz: memory {entry['memory']['ratio']:.1%} of dense > 35 %")
        elif h is not None and dense and comparable and h / max(dense) > MEMORY_RATIO:
            report["failures"].append(f"{tag} Hz: memory {h / max(dense):.1%} of an available dense peak > 35 %")
        else:
            why = "measurement methods differ" if not comparable else "a peak is unavailable"
            report["undecided"].append(f"{tag} Hz: memory not decided ({why}: hmat {h}, ref64 {r64}, dense32 {d32})")
        entry["wall_s"] = {n: (runs[n] or {}).get("wall_s") for n in runs}
    if complex_bound is None:
        report["undecided"].append("complex bound not set (owner decision, roadmap step 2)")
    return report


class Parser(argparse.ArgumentParser):
    """Usage errors exit 1 (NOT ACCEPTED), never 2, which the runner reads as UNDECIDED."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv=None):
    parser = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--request", type=Path, help="captured request (h343_request.json) for completeness")
    parser.add_argument("--commit", help="commit all runs must come from (the runner's worktree)")
    parser.add_argument("--frequencies", default="10000,20000")
    parser.add_argument("--complex-bound", type=float, help="owner's complex relative error bound")
    parser.add_argument("--zero-abs-tolerance", action="append", default=[], metavar="QUANTITY=VALUE")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    freqs = [float(x) for x in args.frequencies.replace(" ", ",").split(",") if x]
    zero_tol = {}
    for item in args.zero_abs_tolerance:
        name, sep, value = item.partition("=")
        try:
            tolerance = float(value)
        except ValueError:
            tolerance = math.nan
        if not name or not sep or not (math.isfinite(tolerance) and tolerance >= 0):
            parser.error(f"--zero-abs-tolerance {item!r}: expected QUANTITY=VALUE with a finite VALUE >= 0")
        zero_tol[name] = tolerance
    if args.complex_bound is not None and not (math.isfinite(args.complex_bound) and args.complex_bound > 0):
        parser.error("--complex-bound must be a positive finite number")
    request = None
    if args.request is not None:
        request = load(args.request)
        if not isinstance(request, dict):
            parser.error(f"--request {args.request} is not a readable JSON object")
    report = evaluate(args.result_dir, freqs, args.complex_bound, zero_tol, request, args.commit)
    for entry in report["frequencies"]:
        print(f"== {entry['freq_hz']:g} Hz")
        for row in entry["rows"]:
            zero = "" if row["zero_abs"] is None else f"  |Δ| at ref=0: {row['zero_abs']:.3g}"
            print(
                f"  {row['status']:9s} {row['output']} {row['curve']}: max complex rel {row['rel']:.3e}, "
                f"{row['db_main']:.4f} dB (<=20 dB), {row['db_null']:.3f} dB (nulls){zero}"
            )
        mem = entry.get("memory") or {}
        if mem:
            ratio = "n/a" if mem.get("ratio") is None else f"{mem['ratio']:.1%}"
            print(
                f"  memory peak MB: hmat {mem.get('hmat_mb')}, dense64 {mem.get('ref64_mb')}, "
                f"dense32 {mem.get('dense32_mb')} -> {ratio} (criterion <= 35 %)"
            )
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
