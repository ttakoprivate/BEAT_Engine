"""PR #38 Mac check: dB and complex-error acceptance of a candidate benchmark_worker run against a
Float64 reference run (same request, same frequencies).

Usage: python3 u015_check.py REFERENCE.json CANDIDATE.json [--request REQUEST.json] [--complex-bound 0.01]

Per output and curve (first-axis row, e.g. excitation): level error <= 0.1 dB within 20 dB of the
row's maximum, <= 1 dB in deeper points, and the largest pointwise complex relative error against
the owner's bound (1e-2, decision of 27.12.2026). Exact-zero reference points are listed as
absolute errors and do not decide. Exit 0 if every row passes, 1 otherwise. Nothing compared is a
FAIL: no outputs, an empty row, a row with only exact-zero references, or (with --request) a
requested output missing from either run (PR #38 review).
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_benchmarks import aligned  # noqa: E402


def rows_of(key, cand, ref):
    values, reference, labels, verified = aligned(key, cand, ref)
    n = len(labels)
    width = len(reference) // n if n else 0
    for i, label in enumerate(labels):
        yield label, values[i * width : (i + 1) * width], reference[i * width : (i + 1) * width], verified


def judge(values, reference):
    """(dB near peak, dB deeper, max complex rel, max |err| at exact-zero refs, compared points)."""
    peak = max((abs(b) for b in reference), default=0.0)
    near = deep = rel = zero = 0.0
    compared = 0
    for a, b in zip(values, reference):
        if b == 0:
            zero = max(zero, abs(a))
            continue
        compared += 1
        rel = max(rel, abs(a - b) / abs(b))
        if a == 0:
            db = math.inf
        else:
            db = abs(20 * math.log10(abs(a) / abs(b)))
        if peak > 0 and abs(b) >= peak * 0.1:
            near = max(near, db)
        else:
            deep = max(deep, db)
    return near, deep, rel, zero, compared


def requested_outputs(request):
    """Output names as benchmark_worker keys them ("quantity:id")."""
    return {f"{o['quantity']}:{o['id']}" for o in request.get("outputs", [])}


def request_coverage(request, outputs):
    """Every requested output at every frequency slot of the runs, with the requested excitation
    ports on an excitation axis (identical omissions in both runs must not pass, PR #38 review)."""
    ok = True
    slots = {key.split("@", 1)[1] for key in outputs}
    ports = sorted(request.get("excitation_port_ids") or [])
    for name in sorted(requested_outputs(request)):
        for slot in sorted(slots):
            entry = outputs.get(f"{name}@{slot}")
            if entry is None:
                print(f"FAIL: requested output {name} missing at {slot}")
                ok = False
                continue
            axes = (entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else {}).get("axes") or []
            if axes[:1] == ["excitation"]:
                got = sorted(entry[2].get("excitation_port_ids") or [])
                if got != ports:
                    print(f"FAIL: {name}@{slot} has excitation ports {got}, the request asks for {ports}")
                    ok = False
    return ok


def provenance(ref, cand, roles, frequency):
    """Mac acceptance mode: both runs from one commit and case, at `frequency`, each in its role
    (backend:precision) in the record and in every frequency row's diagnostics (PR #38 review: a
    second CPU/Float64 file passed as the Metal candidate)."""
    ok = True

    def fail(message):
        nonlocal ok
        print(f"FAIL: {message}")
        ok = False

    for field in ("commit", "case"):
        if not ref.get(field) or ref.get(field) != cand.get(field):
            fail(f"{field} differs or is missing: reference {ref.get(field)!r}, candidate {cand.get(field)!r}")
    for name, run, role in (("reference", ref, roles[0]), ("candidate", cand, roles[1])):
        backend, precision = role.split(":")
        if (run.get("backend"), run.get("precision")) != (backend, precision):
            fail(f"{name} run is {run.get('backend')}:{run.get('precision')}, expected {role}")
        rows = run.get("frequencies") or []
        if not rows:
            fail(f"{name} run has no frequency rows")
        for row in rows:
            diagnostics = row.get("diagnostics") or {}
            got = f"{diagnostics.get('bem_backend')}:{diagnostics.get('precision')}"
            if got != role:
                fail(f"{name} {row.get('requested_freq_hz')} Hz was solved as {got}, expected {role}")
            if frequency is not None and not math.isclose(float(row.get("requested_freq_hz", math.nan)), frequency):
                fail(f"{name} row at {row.get('requested_freq_hz')} Hz, expected {frequency:g} Hz")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--request", type=Path, help="the solved request: every output it asks for must be compared")
    p.add_argument("--complex-bound", type=float, default=0.01)
    p.add_argument(
        "--roles",
        help="Mac acceptance mode, e.g. cpu:float64,metal:float32: commit, case, frequency and the backend "
        "and precision of each run (record and per-frequency diagnostics) must match",
    )
    p.add_argument("--frequency", type=float, help="with --roles: the one frequency both runs must hold")
    a = p.parse_args()
    ref, cand = json.loads(a.reference.read_text()), json.loads(a.candidate.read_text())
    if not ref.get("outputs"):
        print("FAIL: the reference run has no outputs")
        return 1
    if ref["outputs"].keys() != cand.get("outputs", {}).keys():
        print("FAIL: outputs/frequencies differ")
        return 1
    ok = True
    if a.roles is not None:
        roles = a.roles.split(",")
        if len(roles) != 2 or not all(r.count(":") == 1 for r in roles):
            print("FAIL: --roles needs REFERENCE_BACKEND:PRECISION,CANDIDATE_BACKEND:PRECISION")
            return 1
        ok &= provenance(ref, cand, roles, a.frequency)
    if a.request is not None:
        ok &= request_coverage(json.loads(a.request.read_text()), ref["outputs"])
    for key in sorted(ref["outputs"]):
        rows = list(rows_of(key, cand["outputs"][key], ref["outputs"][key]))
        if not rows:
            print(f"{key}: FAIL (no row)")
            ok = False
        for label, v, r, verified in rows:
            near, deep, rel, zero, compared = judge(v, r)
            row_ok = compared > 0 and near <= 0.1 and deep <= 1.0 and rel <= a.complex_bound
            ok &= row_ok
            note = "" if compared else "  (no nonzero reference point)"
            print(
                f"{key} [{label}{'' if verified else ', positional'}]: points {compared}"
                f"{f' + {len(r) - compared} zero refs' if len(r) > compared else ''} | dB near {near:.4f} "
                f"deep {deep:.4f} | max complex rel {rel:.3e} | |err| at zero refs {zero:.3e} "
                f"(output unit) | {'ok' if row_ok else 'FAIL'}{note}"
            )
    print("PASS" if ok else "FAIL", f"(complex bound {a.complex_bound:g}, 0.1 dB within 20 dB, 1 dB deeper)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
