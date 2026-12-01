"""Summarize a step-4 indicator run (72_step4_indicator_h343.sh) against the roadmap criteria.

Accuracy: every entry needs 1/3 <= |estimate| / |true assembly error| <= 3. Entries the prototype could
not compute count as failures. Cost: per frequency, median and range of the wall time with and without
the indicator over the interleaved runs; the overhead counts only when it lies outside the run-to-run
range of the baseline (docs/Benchmarking.md). Standard library only.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def accuracy(rows: list[dict]) -> bool:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["frequency_hz"], row["output"])].append(row)
    passed = bool(rows)
    print("accuracy: |estimate| / |true assembly error|, criterion [1/3, 3]")
    for (frequency, output), items in sorted(groups.items()):
        missing = [r for r in items if "not_computed" in r or r.get("ratio") is None]
        ratios = [r["ratio"] for r in items if r.get("ratio") is not None]
        outside = [x for x in ratios if not 1 / 3 <= x <= 3]
        inconclusive = sum(1 for r in items if r.get("inconclusive"))
        true_rel = [r["true_assembly_relative"] for r in items if r.get("true_assembly_relative") is not None]
        total_rel = [r["total_relative_vs_float64"] for r in items if r.get("total_relative_vs_float64") is not None]
        ok = not missing and not outside
        passed &= ok
        print(
            f"  {frequency:7.0f} Hz {output:20s} entries {len(items):4d} | ratio min {min(ratios, default=float('nan')):.3g}"
            f" median {statistics.median(ratios) if ratios else float('nan'):.3g} max {max(ratios, default=float('nan')):.3g}"
            f" | outside {len(outside)} | not computed {len(missing)} | inconclusive {inconclusive}"
            f" | max true assembly rel {max(true_rel, default=float('nan')):.3e}"
            f" | max total rel vs Float64 {max(total_rel, default=float('nan')):.3e} | {'OK' if ok else 'FAIL'}"
        )
    return passed


def cost(result_dir: Path) -> bool:
    passed = True
    files = sorted(result_dir.glob("timing_*.jsonl"))
    print("cost: wall time per run (s), median [min, max]; overhead = median(on) / median(off) - 1, criterion <= 20 %")
    for path in files:
        runs = read_jsonl(path)
        off = [r["wall_s"] for r in runs if not r["indicator"]]
        on = [r for r in runs if r["indicator"]]
        on_wall = [r["wall_s"] for r in on]
        if len(off) < 3 or len(on) < 3:
            print(f"  {path.name}: fewer than 3 runs per arm (off {len(off)}, on {len(on)}), no statement")
            passed = False
            continue
        overhead = statistics.median(on_wall) / statistics.median(off) - 1
        within_noise = min(on_wall) <= max(off)
        sections = {
            key: statistics.median(r[key] for r in on)
            for key in ("model64_s", "reference_s", "capture_s", "indicator_s", "solve_s")
        }
        print(
            f"  {path.stem}: off {statistics.median(off):.1f} [{min(off):.1f}, {max(off):.1f}]"
            f" on {statistics.median(on_wall):.1f} [{min(on_wall):.1f}, {max(on_wall):.1f}]"
            f" overhead {100 * overhead:.1f} %{' (within run-to-run range)' if within_noise else ''}"
        )
        print("    sections (on, median s): " + ", ".join(f"{k} {v:.2f}" for k, v in sections.items()))
        added = sum(sections[k] for k in ("model64_s", "reference_s", "capture_s", "indicator_s"))
        print(
            f"    indicator sections / median baseline wall: {100 * added / statistics.median(off):.1f} %"
            f" (without capture_s: {100 * (added - sections['capture_s']) / statistics.median(off):.1f} %)"
        )
        print(
            "    peak RSS MiB median: off "
            f"{statistics.median(r['peak_rss_MiB'] for r in runs if not r['indicator']):.0f}"
            f", on {statistics.median(r['peak_rss_MiB'] for r in on):.0f}"
        )
        errors = sorted({e for r in on for e in r.get("not_computed", [])})
        if errors:
            print(f"    not computed: {errors}")
        passed &= overhead <= 0.20 and not errors
    return passed and bool(files)


def main() -> int:
    result_dir = Path(sys.argv[1])
    a = accuracy(read_jsonl(result_dir / "accuracy.jsonl"))
    c = cost(result_dir)
    print(f"step 4 h343: accuracy {'PASS' if a else 'FAIL'}, cost {'PASS' if c else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
