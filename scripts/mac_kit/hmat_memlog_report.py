"""Table of the H-matrix per-phase memory log (issue #47) from a benchmark_worker run JSON.

    python hmat_memlog_report.py run.json [--log worker.log]

Prints, per frequency of the timed sweep, every phase the solver recorded with BLAB_HMAT_MEMLOG=1
(process footprint, its change from the previous phase, resident size, Julia heap, seconds since the
frequency started, and the sizes recorded with the phase), then the sweep's sampled peak. The warm-up's
records (warmup_memory.solver_memlog, one table per warm-up solve) come first. With --log, the
[hmat-mem] lines that benchmark_worker forwarded to its stderr are listed too (warm-up and sweep in
order, also those of a solve that did not finish). Only numbers and phase names are printed: no
geometry, no field data.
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
    "sync",
    "release_ok",
)


def rows_from_json(run):
    for f in run.get("frequencies", []):
        diag = f.get("coupled_bem_solver_diagnostics") or (f.get("diagnostics") or {}).get(
            "coupled_bem_solver_diagnostics"
        )
        yield f.get("freq_hz", f.get("frequency_hz")), (diag or {}).get("memlog") or []


def cell(value, width, fmt=".0f"):
    """A number as measured (a real 0 stays 0); JSON null as 'null'; a missing key is handled by the caller."""
    return f"{'null':>{width}s}" if value is None else f"{value:{width}{fmt}}"


def device_cell(r, kind, width=8):
    """Device counter: the number when measured; 'absent' for a record without the key (older commit),
    'n/a' for the CPU path, 'unavail' / 'failed' when the query gave no value. Never 0 for a missing value.
    Records of the 2bd6218 logger carry only `device_status` (allocated counter); it is read the same way."""
    key = f"device_{kind}_mb"
    if key not in r:
        return f"{'absent':>{width}s}"
    status = r.get(f"device_{kind}_status")
    if status is None and kind == "allocated":
        # Logger of 2bd6218 (PR #52 review on d8ce1ae): one `device_status` for the allocated counter and
        # the placeholder device_allocated_mb=0.0 whenever the query gave no value; the status decides.
        status = r.get("device_status")
    value = r.get(key)
    if value is not None and status in (None, "ok"):
        return f"{value:{width}.0f}"
    if status == "not_applicable":
        return f"{'n/a':>{width}s}"
    if status and status.startswith("failed"):
        return f"{'failed':>{width}s}"
    if status == "unavailable":
        return f"{'unavail':>{width}s}"
    return f"{'null':>{width}s}"


def print_table(title, records):
    print(f"== {title}")
    if not records:
        print("   (no memlog records: run without BLAB_HMAT_MEMLOG=1 or an older commit)")
        return
    t0 = records[0].get("t", 0.0)
    prev = None
    print(
        f"   {'phase':34s} {'footprint':>10s} {'delta':>9s} {'rss':>9s} {'jl_live':>9s} "
        f"{'dev_used':>8s} {'dev_resv':>8s} {'t[s]':>8s}  sizes"
    )
    for r in records:
        fp = r.get("footprint_mb")
        delta = "" if prev is None or fp is None else f"{fp - prev:+9.0f}"
        sizes = " ".join(f"{k}={r[k]}" for k in SIZE_KEYS if k in r)
        if "gc" in r or "pool_reclaim" in r:
            sizes = (
                sizes + " " if sizes else ""
            ) + f"gc={r.get('gc', 'absent')} pool_reclaim={r.get('pool_reclaim', 'absent')}"
        t = r.get("t")
        dt = f"{'null':>8s}" if t is None or t0 is None else f"{t - t0:8.1f}"
        print(
            f"   {r.get('phase', '?'):34s} {cell(fp, 10)} {delta:>9s} {cell(r.get('rss_mb'), 9)} "
            f"{cell(r.get('julia_live_mb'), 9)} {device_cell(r, 'allocated')} {device_cell(r, 'reserved')} {dt}  {sizes}"
        )
        prev = fp
    with_fp = [r for r in records if r.get("footprint_mb") is not None]
    if with_fp:
        peak = max(with_fp, key=lambda r: r["footprint_mb"])
        print(f"   largest recorded footprint: {peak['footprint_mb']:.0f} MB at {peak['phase']}")
    sources = sorted(
        {
            f"{r.get('device_backend')}: used={r.get('device_allocated_source')}, reserved={r.get('device_reserved_source')}"
            for r in records
            if "device_backend" in r
        }
    )
    for s in sources:
        print(f"   device counters: {s}")
    failures = sorted(
        {
            f"{k}={r[k]}"
            for r in records
            for k in ("device_allocated_status", "device_reserved_status", "device_status", "pool_reclaim")
            if isinstance(r.get(k), str) and r[k].startswith("failed")
        }
    )
    for f in failures:
        print(f"   query/action failed: {f}")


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
    wm = run.get("warmup_memory") or {}
    for i, entry in enumerate(wm.get("solver_memlog") or [], start=1):
        print_table(f"warm-up solve {i}, {entry.get('freq_hz')} Hz", entry.get("memlog") or [])
    for freq, recs in rows_from_json(run):
        print_table(f"sweep {freq} Hz", recs)
    mem = run.get("memory_mb") or {}
    print(f"== sampled by the worker: before_sweep {mem.get('before_sweep')} MB, peak_sweep {mem.get('peak_sweep')} MB")
    if wm:
        print(f"   warm-up: before {wm.get('before_mb')} MB, peak {wm.get('peak_mb')} MB, swap {wm.get('swap_mb')} MB")


if __name__ == "__main__":
    main()
