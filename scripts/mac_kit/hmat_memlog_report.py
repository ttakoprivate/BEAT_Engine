"""Table of the H-matrix per-phase memory log (issue #47) from a benchmark_worker run JSON.

    python hmat_memlog_report.py run.json [--log worker.log]

Prints, per frequency of the timed sweep, every phase the solver recorded with BLAB_HMAT_MEMLOG=1
(process footprint, its change from the previous phase, resident size, Julia heap, seconds since the
frequency started, and the sizes recorded with the phase), then the sweep's sampled peak. With --log,
the warm-up's [hmat-mem] lines from the worker log are listed first (the warm-up does not return its
records in the run JSON). Only numbers and phase names are printed: no geometry, no field data.
"""

import argparse
import json
import re
from pathlib import Path

SIZE_KEYS = (
    "bem_vertices",
    "system_order",
    "rest_nnz",
    "H_A_entries",
    "H_C_entries",
    "flux_columns",
    "B",
    "S2",
    "Q",
    "M",
    "near_order",
    "near_nnz",
    "Z_eltype",
    "Z_GB",
    "n",
    "columns",
    "memory",
    "max_iterations",
    "rhs",
    "reuse",
    "op_GB",
    "oracle_GB",
    "geometry_GB",
    "H_A_GB",
    "prepared_GB",
    "joint_GB",
    "baseline_live_GB",
    "live_gain_GB",
    "device_status",
    "sync",
    "pool_reclaim",
    "release_ok",
)


def rows_from_json(run):
    for f in run.get("frequencies", []):
        diag = f.get("coupled_bem_solver_diagnostics") or (f.get("diagnostics") or {}).get(
            "coupled_bem_solver_diagnostics"
        )
        yield f.get("freq_hz", f.get("frequency_hz")), (diag or {}).get("memlog") or []


def print_table(title, records):
    print(f"== {title}")
    if not records:
        print("   (no memlog records: run without BLAB_HMAT_MEMLOG=1 or an older commit)")
        return
    t0 = records[0].get("t", 0.0)
    prev = None
    print(
        f"   {'phase':34s} {'footprint':>10s} {'delta':>9s} {'rss':>9s} {'jl_live':>9s} {'device':>8s} {'t[s]':>8s}  sizes"
    )
    for r in records:
        fp = r.get("footprint_mb")
        delta = "" if prev is None or fp is None else f"{fp - prev:+9.0f}"
        sizes = " ".join(f"{k}={r[k]}" for k in SIZE_KEYS if k in r)
        print(
            f"   {r.get('phase', '?'):34s} {fp:10.0f} {delta:>9s} {r.get('rss_mb', 0):9.0f} "
            f"{r.get('julia_live_mb', 0):9.0f} {r.get('device_allocated_mb', 0):8.0f} {r.get('t', t0) - t0:8.1f}  {sizes}"
        )
        prev = fp
    peak = max(records, key=lambda r: r.get("footprint_mb") or 0)
    print(f"   largest recorded footprint: {peak['footprint_mb']:.0f} MB at {peak['phase']}")


LINE = re.compile(r"\[hmat-mem\] (\S+) footprint=([\d.]+)MB rss=([\d.]+)MB julia_live=([\d.]+)MB ?(.*)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--log", type=Path)
    a = ap.parse_args()
    run = json.loads(a.run.read_text())
    if a.log and a.log.exists():
        lines = [m for m in (LINE.search(x) for x in a.log.read_text(errors="replace").splitlines()) if m]
        print(f"== worker log: {len(lines)} [hmat-mem] lines (warm-up and sweep, in order)")
        prev = None
        for m in lines:
            fp = float(m.group(2))
            d = "" if prev is None else f"{fp - prev:+9.0f}"
            print(
                f"   {m.group(1):34s} {fp:10.0f} {d:>9s} {float(m.group(3)):9.0f} {float(m.group(4)):9.0f}  {m.group(5)}"
            )
            prev = fp
    for freq, recs in rows_from_json(run):
        print_table(f"sweep {freq} Hz", recs)
    mem = run.get("memory_mb") or {}
    print(f"== sampled by the worker: before_sweep {mem.get('before_sweep')} MB, peak_sweep {mem.get('peak_sweep')} MB")
    wm = run.get("warmup_memory")
    if wm:
        print(f"   warm-up: before {wm.get('before_mb')} MB, peak {wm.get('peak_mb')} MB, swap {wm.get('swap_mb')} MB")


if __name__ == "__main__":
    main()
