"""PR #38 Mac check: dB and complex-error acceptance of a candidate benchmark_worker run against a
Float64 reference run (same request, same frequencies).

Usage: python3 u015_check.py REFERENCE.json CANDIDATE.json [--complex-bound 0.01]

Per output and curve (first-axis row, e.g. excitation): level error <= 0.1 dB within 20 dB of the
row's maximum, <= 1 dB in deeper points, and the largest pointwise complex relative error against
the owner's bound (1e-2, decision of 27.12.2026). Exact-zero reference points are listed as
absolute errors and do not decide. Exit 0 if every row passes, 1 otherwise.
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
    peak = max((abs(b) for b in reference), default=0.0)
    near = deep = rel = zero = 0.0
    for a, b in zip(values, reference):
        if b == 0:
            zero = max(zero, abs(a))
            continue
        rel = max(rel, abs(a - b) / abs(b))
        if a == 0:
            db = math.inf
        else:
            db = abs(20 * math.log10(abs(a) / abs(b)))
        if peak > 0 and abs(b) >= peak * 0.1:
            near = max(near, db)
        else:
            deep = max(deep, db)
    return near, deep, rel, zero


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--complex-bound", type=float, default=0.01)
    a = p.parse_args()
    ref, cand = json.loads(a.reference.read_text()), json.loads(a.candidate.read_text())
    if ref["outputs"].keys() != cand["outputs"].keys():
        print("FAIL: outputs/frequencies differ")
        return 1
    ok = True
    for key in sorted(ref["outputs"]):
        worst = (0.0, 0.0, 0.0, 0.0)
        bad = 0
        rows = 0
        for _, v, r, _ in rows_of(key, cand["outputs"][key], ref["outputs"][key]):
            near, deep, rel, zero = judge(v, r)
            rows += 1
            if near > 0.1 or deep > 1.0 or rel > a.complex_bound:
                bad += 1
            worst = tuple(max(x, y) for x, y in zip(worst, (near, deep, rel, zero)))
        ok &= bad == 0
        print(
            f"{key}: rows {rows}, failing {bad} | dB near {worst[0]:.4f} deep {worst[1]:.4f} | "
            f"max complex rel {worst[2]:.3e} | |err| at zero refs {worst[3]:.3e}"
        )
    print("PASS" if ok else "FAIL", f"(complex bound {a.complex_bound:g}, 0.1 dB within 20 dB, 1 dB deeper)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
