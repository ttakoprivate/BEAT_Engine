"""Summarize a step-4 indicator run (72_step4_indicator_h343.sh) against the roadmap criteria.

Usage: step4_summary.py <result_dir> [--frequencies 10000,20000] [--seeds 101,102,103,104] [--repeats 3]

The expected frequencies default to the captured request (<result_dir>/h343_request.json). A run limited
to fewer frequencies than the request is labelled as such and cannot pass for the full step.

Accuracy: every expected (frequency, excitation, output, driver, seed) entry must be present exactly once,
as announced by the per-frequency manifest the Julia script writes, and satisfy
1/3 <= |estimate| / |true assembly error| <= 3. Entries the prototype could not compute count as failures.

Cost: per frequency and sweep (1 = first sweep of a process, 2 = warm repeat), at least --repeats runs
with and without the indicator. Overhead = median(on) / median(off) - 1 of the sweep wall time, including
the re-solve that hands the state to the prototype (capture_s); criterion <= 20 %. An overhead whose
on-range overlaps the off-range is reported as within run-to-run variance (docs/Benchmarking.md).

"Full" requires a captured request and both 10 and 20 kHz; anything else is reported as limited.
Cost needs at least 3 distinct interleaved pairs (repeat numbers) per frequency; each timing row carries
frequency, repeat, arm and sweep, and every combination must appear exactly once.

Exit status 0 only if both criteria pass on complete data. Standard library only.
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUTPUTS = ("diaphragm_velocity", "voice_coil_current")
UNIT = {"diaphragm_velocity": "m/s", "voice_coil_current": "A"}
SECTIONS = ("model64_s", "reference_s", "capture_s", "indicator_s", "solve_s")
REQUIRED_FREQUENCIES = (10000.0, 20000.0)  # roadmap step 4 on h343
MIN_REPEATS = 3


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3e}"


def accuracy(rows: list[dict], frequencies: list[float], seeds: list[int], excitations: int | None) -> bool:
    manifests = {r["frequency_hz"]: r for r in rows if r.get("kind") == "manifest"}
    entries = [r for r in rows if r.get("kind") == "entry"]
    passed = True
    print("accuracy: |estimate| / |true assembly error|, criterion [1/3, 3]")
    counts = Counter((r["frequency_hz"], r["excitation"], r["output"], r["driver"], r["seed"]) for r in entries)
    duplicates = [k for k, n in counts.items() if n > 1]
    if duplicates:
        print(f"  FAIL duplicate entries: {len(duplicates)}, e.g. {duplicates[0]}")
        passed = False
    unexpected = sorted({r["frequency_hz"] for r in entries} - set(frequencies))
    if unexpected:
        print(f"  FAIL entries at unexpected frequencies {unexpected}")
        passed = False
    for f in frequencies:
        manifest = manifests.get(f)
        if manifest is None:
            print(f"  {f:7.0f} Hz FAIL no manifest (run missing or aborted before the frequency)")
            passed = False
            continue
        if excitations is not None and manifest["excitations"] != excitations:
            print(f"  {f:7.0f} Hz FAIL {manifest['excitations']} excitations solved, request has {excitations}")
            passed = False
        if sorted(manifest["seeds"]) != sorted(seeds):
            print(f"  {f:7.0f} Hz FAIL seeds {manifest['seeds']} differ from expected {seeds}")
            passed = False
        expected = {
            (f, k, o, d, s)
            for k in range(1, manifest["excitations"] + 1)
            for o in OUTPUTS
            for d in range(1, manifest["drivers"][o] + 1)
            for s in seeds
        }
        present = {k for k in counts if k[0] == f}
        missing = expected - present
        if missing or present - expected:
            print(f"  {f:7.0f} Hz FAIL missing {len(missing)}, extra {len(present - expected)} entries")
            passed = False
        for output in OUTPUTS:
            if manifest["drivers"][output] == 0:
                print(f"  {f:7.0f} Hz FAIL no {output} driver output")
                passed = False
        by_key = defaultdict(list)
        for r in entries:
            if r["frequency_hz"] == f:
                by_key[(r["output"], r["excitation"])].append(r)
        for (output, excitation), items in sorted(by_key.items()):
            missing_items = [r for r in items if "not_computed" in r or r.get("ratio") is None]
            ratios = [r["ratio"] for r in items if r.get("ratio") is not None]
            outside = [x for x in ratios if not 1 / 3 <= x <= 3]
            ok = not missing_items and not outside
            passed &= ok
            relative = [r for r in items if r.get("total_relative_vs_float64") is not None]
            zeros = [r for r in items if r.get("total_relative_vs_float64") is None]
            line = (
                f"  {f:7.0f} Hz {output:18s} exc {excitation:3d} | n {len(items):3d}"
                f" | ratio min {min(ratios, default=float('nan')):.3g} max {max(ratios, default=float('nan')):.3g}"
                f" | outside {len(outside)} | not computed {len(missing_items)}"
                f" | inconclusive {sum(1 for r in items if r.get('inconclusive'))}"
                f" | max true assembly rel {fmt(max((r['true_assembly_relative'] for r in relative), default=None))}"
                f" | max total rel vs Float64 {fmt(max((r['total_relative_vs_float64'] for r in relative), default=None))}"
            )
            if zeros:
                worst = max(r["total_abs_vs_float64"] for r in zeros)
                line += f" | exact-zero references {len(zeros)}, max abs error {worst:.3e} {UNIT[output]}"
            print(line + (" | OK" if ok else " | FAIL"))
    return passed and bool(frequencies)


def cost(result_dir: Path, frequencies: list[float], repeats: int) -> bool:
    passed = bool(frequencies)
    if repeats < MIN_REPEATS:
        print(f"  FAIL --repeats {repeats} is below the {MIN_REPEATS} interleaved pairs docs/Benchmarking.md requires")
        passed = False
    print("cost: sweep wall time (s), median [min, max]; overhead = median(on) / median(off) - 1, criterion <= 20 %")
    for f in frequencies:
        runs = read_jsonl(result_dir / f"timing_{f:.0f}.jsonl")
        # Every (repeat, arm, sweep) of this frequency exactly once; repeats are distinct processes.
        keys = Counter((r.get("frequency_hz"), r.get("repeat"), bool(r["indicator"]), r.get("sweep")) for r in runs)
        expected = {(f, rep, on, sweep) for rep in range(1, repeats + 1) for on in (False, True) for sweep in (1, 2)}
        duplicated = [k for k, n in keys.items() if n > 1]
        missing, extra = expected - set(keys), set(keys) - expected
        if duplicated or missing or extra:
            print(
                f"  {f:7.0f} Hz FAIL timing rows: missing {len(missing)}, duplicated {len(duplicated)},"
                f" unexpected {len(extra)} (repeat, arm and sweep must each appear once)"
            )
            passed = False
        for sweep in (1, 2):
            sel = [r for r in runs if r.get("sweep") == sweep]
            off = [r for r in sel if not r["indicator"]]
            on = [r for r in sel if r["indicator"]]
            label = f"  {f:7.0f} Hz sweep {sweep} ({'first' if sweep == 1 else 'warm'})"
            if len(off) < repeats or len(on) < repeats:
                print(f"{label}: FAIL fewer than {repeats} runs per arm (off {len(off)}, on {len(on)})")
                passed = False
                continue
            off_wall, on_wall = [r["wall_s"] for r in off], [r["wall_s"] for r in on]
            overhead = statistics.median(on_wall) / statistics.median(off_wall) - 1
            within_noise = min(on_wall) <= max(off_wall)
            errors = sorted({e for r in on for e in r.get("not_computed", [])})
            ok = overhead <= 0.20 and not errors
            passed &= ok
            print(
                f"{label}: off {statistics.median(off_wall):.1f} [{min(off_wall):.1f}, {max(off_wall):.1f}]"
                f" on {statistics.median(on_wall):.1f} [{min(on_wall):.1f}, {max(on_wall):.1f}]"
                f" overhead {100 * overhead:.1f} %{' (within run-to-run variance)' if within_noise else ''}"
                f" | {'OK' if ok else 'FAIL'}"
            )
            for name, arm in (("off", off), ("on", on)):
                sections = ", ".join(f"{k} {statistics.median(r[k] for r in arm):.2f}" for k in SECTIONS)
                print(
                    f"    {name}: {sections} | peak footprint MiB {statistics.median(r['peak_footprint_MiB'] for r in arm):.0f}"
                    f" | growth over the sweep MiB {statistics.median(r['footprint_growth_MiB'] for r in arm):.0f}"
                )
            if errors:
                print(f"    not computed: {errors}")
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--frequencies")
    parser.add_argument("--seeds", default="101,102,103,104")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    request_path = args.result_dir / "h343_request.json"
    request = json.loads(request_path.read_text()) if request_path.exists() else {}
    requested = [float(f) for f in request.get("frequencies_hz", [])]
    frequencies = [float(f) for f in args.frequencies.split(",")] if args.frequencies else requested
    excitations = len(request["excitation_port_ids"]) if "excitation_port_ids" in request else None
    # "full" means the h343 step-4 set: a captured request and both 10 and 20 kHz.
    limited = (
        not request
        or sorted(frequencies) != sorted(REQUIRED_FREQUENCIES)
        or sorted(requested) != sorted(REQUIRED_FREQUENCIES)
    )
    seeds = [int(s) for s in args.seeds.split(",")]
    a = accuracy(read_jsonl(args.result_dir / "accuracy.jsonl"), frequencies, seeds, excitations)
    c = cost(args.result_dir, frequencies, args.repeats)
    scope = (
        f"limited: {', '.join(f'{f:.0f}' for f in frequencies) or 'no'} Hz"
        f"{'' if request else ', no captured request'}; full needs 10000 and 20000 Hz"
        if limited
        else "full"
    )
    print(f"step 4 h343 ({scope}): accuracy {'PASS' if a else 'FAIL'}, cost {'PASS' if c else 'FAIL'}")
    return 0 if a and c and not limited else 1


if __name__ == "__main__":
    sys.exit(main())
