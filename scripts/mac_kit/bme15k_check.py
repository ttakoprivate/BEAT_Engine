"""Issue #39: clarify the 15 kHz outlier of beat-metal-experimental (BME) against a Float64 reference.

  python3 bme15k_check.py REF64.json NAME=CANDIDATE.json [NAME=CANDIDATE.json ...] [--frequency 15000]

REF64.json is a benchmark_worker.py run on the CPU in Float64 (checked: record and every frequency
row). Each candidate is either another benchmark_worker.py run of the same request, or a neutral
JSON for runs made outside this repository (the BME and stock Boundary Lab runs of 27.12.2026):

  {"outputs": {"<quantity>:<id>": {"values": [[re, im], ...], "shape": [n_excitations, n_points],
                                   "unit": "...", "axes": [...], "excitation_port_ids": [...]}}}

values are row-major, first axis = excitation (as benchmark_worker.py stores them); unit, axes
and port ids are optional, and when given they must match the reference (excitations are then
paired by port id, otherwise by position, reported as "unverified").

Per candidate, output and excitation row: dB error within 20 dB of the row's peak and deeper,
the largest pointwise complex relative error, and the point with the largest dB error (index in
the row, its level below the peak, both complex values). With two or more candidates, also the
point where the candidates disagree most in level, with each candidate's error there against
the reference: that names the side which deviates (ChatGPT, #39, 27.12.2026). Rule (owner,
28.12.2026): <= 0.1 dB within 20 dB of the maximum, <= 1 dB deeper, complex error <= 1e-2.
Every output needs at least one excitation row with at least one point; the complex
bound must be finite and nonnegative. Exact-zero reference points: the largest absolute error (with unit and index) is printed; a
nonzero one makes the row OPEN (no absolute bound is set), never PASS. --role NAME=BACKEND:PRECISION
checks that a benchmark_worker.py candidate was really solved so in every row (a fallback is an
input error). Exit 0: every candidate passes, 2: none fails but some is OPEN, 3: some candidate
fails, 1: input error.
Prints numbers only; nothing here describes the model.
"""

import argparse
import array
import base64
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_benchmarks import aligned  # noqa: E402

NEAR_FRACTION = 0.1  # 20 dB below the row peak


class InputError(Exception):
    pass


def db_error(a, b):
    if b == 0:
        return math.nan
    if a == 0:
        return math.inf
    return abs(20 * math.log10(abs(a) / abs(b)))


def wire(entry):
    """A neutral output entry as the benchmark_worker.py triple [base64, shape, identity]."""
    values, shape = entry.get("values"), entry.get("shape")
    if not isinstance(values, list) or not isinstance(shape, list) or not shape:
        raise InputError("neutral output needs 'values' and 'shape'")
    floats = array.array("d")
    for pair in values:
        if not isinstance(pair, list) or len(pair) != 2:
            raise InputError("neutral values are [re, im] pairs")
        floats.extend((float(pair[0]), float(pair[1])))
    packed = [base64.b64encode(floats.tobytes()).decode(), shape]
    ident = {k: entry[k] for k in ("unit", "axes", "excitation_port_ids") if k in entry}
    if ident:
        packed.append(ident)
    return packed


def candidate_outputs(run, reference):
    """Candidate outputs keyed like the reference ("quantity:id@index:freq")."""
    outputs = run.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise InputError("candidate has no outputs")
    if all(isinstance(v, list) for v in outputs.values()):
        if outputs.keys() != reference.keys():
            raise InputError("candidate outputs/frequencies differ from the reference")
        return outputs
    by_name = {}
    for key in reference:
        name = key.split("@", 1)[0]
        if name in by_name:
            raise InputError("a neutral candidate needs a reference with one frequency")
        by_name[name] = key
    if outputs.keys() != by_name.keys():
        raise InputError(f"candidate outputs {sorted(outputs)} differ from the reference {sorted(by_name)}")
    return {by_name[name]: wire(entry) for name, entry in outputs.items()}


def check_role(run, name, role, frequency):
    """A benchmark_worker.py run: record and every frequency row solved as `role`
    ("backend:precision"), at `frequency`. A silent fallback (e.g. BLAB_FORCE_FLOAT64 running a
    Metal Float32 request on the CPU in Float64) makes the run unsuitable for its role (#43 review)."""
    backend, _, precision = role.partition(":")
    if (run.get("backend"), run.get("precision")) != (backend, precision):
        raise InputError(f"{name} is {run.get('backend')}:{run.get('precision')}, expected {role}")
    rows = run.get("frequencies") or []
    if not rows:
        raise InputError(f"{name} has no frequency rows")
    for row in rows:
        d = row.get("diagnostics") or {}
        if (d.get("bem_backend"), d.get("precision")) != (backend, precision):
            raise InputError(
                f"{name} row was solved as {d.get('bem_backend')}:{d.get('precision')}, expected {role}: "
                "unsuitable for its role"
            )
        if frequency is not None and not math.isclose(float(row.get("requested_freq_hz", math.nan)), frequency):
            raise InputError(f"{name} row at {row.get('requested_freq_hz')} Hz, expected {frequency:g} Hz")


def check_reference(ref, frequency):
    check_role(ref, "reference", "cpu:float64", frequency)
    if not ref.get("outputs"):
        raise InputError("reference has no outputs")


def split_rows(values, reference, labels):
    width = len(reference) // len(labels) if labels else 0
    for i, label in enumerate(labels):
        yield i, label, values[i * width : (i + 1) * width], reference[i * width : (i + 1) * width]


def judge(values, reference, bound):
    """Row verdict: FAIL on the dB rule or the complex bound; OPEN when every nonzero point passes
    but some exact-zero reference point has a nonzero error (no absolute bound is set, #43 review);
    PASS otherwise, including a row of exact zeros reproduced exactly."""
    peak = max((abs(b) for b in reference), default=0.0)
    near = deep = rel = 0.0
    worst = None  # (dB, index)
    zero = (0.0, None)  # (max |a| at b == 0, index)
    compared = 0
    for i, (a, b) in enumerate(zip(values, reference)):
        if b == 0:
            if zero[1] is None or abs(a) > zero[0]:
                zero = (abs(a), i)
            continue
        compared += 1
        rel = max(rel, abs(a - b) / abs(b))
        db = db_error(a, b)
        if abs(b) >= peak * NEAR_FRACTION:
            near = max(near, db)
        else:
            deep = max(deep, db)
        if worst is None or db > worst[0]:
            worst = (db, i)
    if compared and (near > 0.1 or deep > 1.0 or rel > bound):
        status = "FAIL"
    elif zero[0] > 0:
        status = "OPEN"
    elif compared or zero[1] is not None:
        status = "PASS"
    else:
        status = "FAIL"  # empty row: nothing compared
    return {
        "near": near,
        "deep": deep,
        "rel": rel,
        "worst": worst,
        "peak": peak,
        "zero": zero,
        "status": status,
        "compared": compared,
    }


def below_peak(b, peak):
    return 20 * math.log10(abs(b) / peak) if b and peak else -math.inf


def fmt(z):
    return f"{z.real:.6e}{z.imag:+.6e}j"


def level_difference(a, b):
    """|dB| between two values; inf when exactly one is zero, 0 when both are."""
    if a == 0 and b == 0:
        return 0.0
    if a == 0 or b == 0:
        return math.inf
    return abs(20 * math.log10(abs(a) / abs(b)))


def compare(ref, candidates, bound):
    """Print the report; return {name: "PASS" | "OPEN" | "FAIL"}."""
    verdicts = {}
    aligned_rows = {}  # (key, reference row index) -> {name: (label, verified, values, reference)}
    for name, run in candidates.items():
        outs = candidate_outputs(run, ref["outputs"])
        statuses = set()
        print(f"=== {name}")
        for key in sorted(ref["outputs"]):
            try:
                values, reference, labels, verified = aligned(key, outs[key], ref["outputs"][key])
            except ValueError as error:
                raise InputError(str(error)) from error
            ident = ref["outputs"][key][2] if len(ref["outputs"][key]) > 2 else {}
            unit = (ident or {}).get("unit", "?")
            rows = compared = 0
            for index, label, v, r in split_rows(values, reference, labels):
                j = judge(v, r, bound)
                rows += 1
                compared += len(r)  # every aligned point, absolute at exact zeros
                statuses.add(j["status"])
                aligned_rows.setdefault((key, index), {})[name] = (label, verified, v, r)
                line = (
                    f"{key} [{label}{'' if verified else ', unverified'}]: near {j['near']:.4f} dB, "
                    f"deep {j['deep']:.4f} dB, complex {j['rel']:.3e} -> {j['status']}"
                )
                if j["worst"] is not None:
                    db, i = j["worst"]
                    line += (
                        f"; worst point {i} ({below_peak(r[i], j['peak']):.1f} dB re peak): "
                        f"ref {fmt(r[i])}, cand {fmt(v[i])}, {db:.3f} dB"
                    )
                else:
                    line += "; no nonzero reference point"
                if j["zero"][1] is not None:
                    line += f"; exact-zero reference: max |error| {j['zero'][0]:.3e} {unit} at point {j['zero'][1]}"
                print(line)
            # Every output must be compared somewhere: no rows or no points is not a pass (#43 review:
            # an empty polar passed alongside a valid one). Exact-zero points count: the row verdict
            # (PASS on exact equality, OPEN on a nonzero absolute error) decides them.
            if rows == 0:
                print(f"{key}: FAIL (no excitation row)")
                statuses.add("FAIL")
            elif compared == 0:
                print(f"{key}: FAIL (no point in any row)")
                statuses.add("FAIL")
        verdict = "FAIL" if "FAIL" in statuses else "OPEN" if "OPEN" in statuses else "PASS"
        print(f"{name}: {verdict}")
        verdicts[name] = verdict
    names = list(candidates)
    if len(names) >= 2:
        print("=== disagreement between candidates (largest level difference, errors against Float64)")
        for (key, _), runs in sorted(aligned_rows.items()):
            for x in range(len(names)):
                for y in range(x + 1, len(names)):
                    (la, ver_a, va, r), (lb, ver_b, vb, _) = runs[names[x]], runs[names[y]]
                    best = None
                    for i, (a, b) in enumerate(zip(va, vb)):
                        d = level_difference(a, b)
                        if best is None or d > best[0]:
                            best = (d, i)
                    if best is None:
                        continue
                    d, i = best
                    peak = max((abs(b) for b in r), default=0.0)
                    label = la if la == lb else f"{la} / {lb}"
                    if not (ver_a and ver_b):
                        label += ", unverified"
                    print(
                        f"{key} [{label}] {names[x]} vs {names[y]}: {d:.3f} dB at point {i} "
                        f"({below_peak(r[i], peak):.1f} dB re peak); ref {fmt(r[i])}, "
                        f"{names[x]} {fmt(va[i])} ({level_difference(va[i], r[i]):.3f} dB), "
                        f"{names[y]} {fmt(vb[i])} ({level_difference(vb[i], r[i]):.3f} dB)"
                    )
    return verdicts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path)
    p.add_argument("candidates", nargs="+", help="NAME=FILE")
    p.add_argument("--frequency", type=float, default=15000.0)
    p.add_argument("--complex-bound", type=float, default=0.01)
    p.add_argument(
        "--role",
        action="append",
        default=[],
        help="NAME=BACKEND:PRECISION: that candidate must be a benchmark_worker.py run solved so in every row",
    )
    a = p.parse_args(argv)
    try:
        ref = json.loads(a.reference.read_text())
        if not (math.isfinite(a.complex_bound) and a.complex_bound >= 0):
            raise InputError(f"--complex-bound must be finite and >= 0, got {a.complex_bound}")
        check_reference(ref, a.frequency)
        candidates = {}
        for spec in a.candidates:
            name, sep, path = spec.partition("=")
            if not sep or not name or name in candidates:
                raise InputError(f"candidate {spec!r}: expected a unique NAME=FILE")
            candidates[name] = json.loads(Path(path).read_text())
        for spec in a.role:
            name, sep, role = spec.partition("=")
            if not sep or name not in candidates or role.count(":") != 1:
                raise InputError(f"--role {spec!r}: expected NAME=BACKEND:PRECISION for a given candidate")
            check_role(candidates[name], name, role, a.frequency)
        verdicts = compare(ref, candidates, a.complex_bound)
    except (InputError, OSError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}")
        return 1
    failing = [n for n, v in verdicts.items() if v == "FAIL"]
    open_ = [n for n, v in verdicts.items() if v == "OPEN"]
    if failing:
        print("VERDICT: failing: " + ", ".join(failing) + ("; open: " + ", ".join(open_) if open_ else ""))
        return 3
    if open_:
        print(
            "VERDICT: no failure, open (error at exact-zero reference points, no absolute bound): " + ", ".join(open_)
        )
        return 2
    print("VERDICT: all candidates pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
