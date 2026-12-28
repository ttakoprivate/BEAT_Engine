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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--request", type=Path, help="the solved request: every output it asks for must be compared")
    p.add_argument("--complex-bound", type=float, default=0.01)
    a = p.parse_args()
    ref, cand = json.loads(a.reference.read_text()), json.loads(a.candidate.read_text())
    if not ref.get("outputs"):
        print("FAIL: the reference run has no outputs")
        return 1
    if ref["outputs"].keys() != cand.get("outputs", {}).keys():
        print("FAIL: outputs/frequencies differ")
        return 1
    ok = True
    if a.request is not None:
        present = {key.split("@", 1)[0] for key in ref["outputs"]}
        missing = sorted(requested_outputs(json.loads(a.request.read_text())) - present)
        if missing:
            print(f"FAIL: requested outputs not in the runs: {', '.join(missing)}")
            ok = False
    for key in sorted(ref["outputs"]):
        for label, v, r, verified in rows_of(key, cand["outputs"][key], ref["outputs"][key]):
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
