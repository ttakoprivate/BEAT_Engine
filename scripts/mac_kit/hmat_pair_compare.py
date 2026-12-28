"""Compare two benchmark-worker runs output by output (informative, no acceptance verdict).

Usage: python3 hmat_pair_compare.py CANDIDATE.json REFERENCE.json

For a model too large for the dense Float64 reference on the machine, the H-matrix run is compared
with the dense production run (Float32 on Metal) instead: neither is exact, so the numbers say how
far the two paths are apart, not which one is right. Per output quantity: the largest complex relative
error over all excitations and the largest dB deviation within 20 dB of each curve's maximum and below
it (the metrics of step6_summary.py), then wall time and peak sweep memory of both runs. Only numbers.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step6_summary import compare_curve, curves, decode  # noqa: E402


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    cand, ref = (json.loads(Path(p).read_text()) for p in argv)
    worst = {}
    common = sorted(set(cand.get("outputs") or {}) & set(ref.get("outputs") or {}))
    for key in common:
        cs, cv = decode(cand["outputs"][key])
        rs, rv = decode(ref["outputs"][key])
        if cs != rs:
            print(f"{key}: shapes differ {cs} vs {rs}")
            continue
        name = key.split(":")[0]
        w = worst.setdefault(name, {"rel": 0.0, "db_main": 0.0, "db_null": 0.0, "curves": 0})
        for (_, c), (_, r) in zip(curves(cs, cv), curves(rs, rv)):
            row = compare_curve(c, r, None)
            w["rel"] = max(w["rel"], row["rel"])
            w["db_main"] = max(w["db_main"], row["db_main"])
            w["db_null"] = max(w["db_null"], row["db_null"])
            w["curves"] += 1
    for name, w in sorted(worst.items()):
        print(
            f"  {name}: max complex rel {w['rel']:.3e}, {w['db_main']:.4f} dB (<=20 dB), "
            f"{w['db_null']:.3f} dB (deeper), {w['curves']} curves"
        )
    for tag, run in (("candidate", cand), ("reference", ref)):
        peak = (run.get("memory_mb") or {}).get("peak_sweep")
        print(
            f"  {tag}: {run.get('backend')}/{run.get('precision')} commit {run.get('commit')}, "
            f"wall {run.get('wall_s', 0):.1f} s, peak {peak or 0:.0f} MB"
        )
    print(f"  outputs compared: {len(common)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
