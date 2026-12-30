"""Compare repeated benchmark_worker.py runs: speed with variance, sections, memory, accuracy.

  python scripts/compare_benchmarks.py --reference ref.json \\
      --stage "main CPU=runs/main_cpu_r*.json" --stage "branch Metal=runs/branch_metal_r*.json"

Each --stage is LABEL=GLOB over the runs of one configuration. Stages are
compared in the order given. With --variance (the run-to-run half-range, in %,
established for this machine and workload), a change is called real when it
exceeds twice that, and "close" otherwise: add runs and use the per-section
timings to locate it. Without --variance, stages with 3+ runs are compared by
whether their min-max ranges overlap. Accuracy is the worst across all runs
against --reference: relative L2 over every output, and the worst dB error over
points within 30 dB of each output's peak (deeper nulls are noise in dB). With --pointwise, also
the largest pointwise complex relative error per output, frequency and excitation, and the largest
absolute error at exact-zero reference entries.
"""

import argparse
import array
import base64
import glob
import json
import math
import statistics
from pathlib import Path


def complex_values(entry):
    raw, shape = entry[0], entry[1]
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("invalid output shape")
    floats = array.array("d")
    floats.frombytes(base64.b64decode(raw, validate=True))
    if len(floats) != 2 * math.prod(shape):
        raise ValueError("output length does not match its shape")
    if not all(math.isfinite(value) for value in floats):
        raise ValueError("output contains non-finite values")
    return [complex(floats[i], floats[i + 1]) for i in range(0, len(floats), 2)]


def identity(entry):
    """The stored axes/unit/excitation port ids of an output, or None (files before they were kept)."""
    return entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else None


def aligned(key, actual, entry):
    """(candidate values in reference order, reference values, first-axis labels, verified).

    With identities on both sides the units and axes must match, and excitations (first axis
    "excitation") are paired by port id; a different set of ports is rejected. Without them the
    pairing is positional and reported as unverified.
    """
    if actual[1] != entry[1]:
        raise ValueError(f"{key}: output shape does not match the reference")
    values, reference = complex_values(actual), complex_values(entry)
    shape = entry[1]
    rows = shape[0] if len(shape) > 1 else 1
    width = len(reference) // rows if rows else 0
    mine, theirs = identity(actual), identity(entry)
    if mine is None or theirs is None:
        return values, reference, [f"#{i + 1}" for i in range(rows)], False
    for field in ("unit", "axes"):
        if mine.get(field) != theirs.get(field):
            raise ValueError(f"{key}: {field} {mine.get(field)!r} does not match the reference {theirs.get(field)!r}")
    axes = theirs.get("axes") or []
    if not axes or axes[0] != "excitation" or len(shape) < 2:
        return values, reference, [f"{axes[0] if axes else 'row'}#{i + 1}" for i in range(rows)], True
    ref_ports, run_ports = theirs.get("excitation_port_ids"), mine.get("excitation_port_ids")
    if not ref_ports or not run_ports or len(ref_ports) != rows or sorted(ref_ports) != sorted(run_ports):
        raise ValueError(f"{key}: excitation ports {run_ports} do not match the reference {ref_ports}")
    if len(set(ref_ports)) != len(ref_ports):
        raise ValueError(f"{key}: duplicate excitation port ids {ref_ports}")
    order = [run_ports.index(port) for port in ref_ports]
    values = [value for row in order for value in values[row * width : (row + 1) * width]]
    return values, reference, list(ref_ports), True


def accuracy(run, ref):
    """{quantity: (relative L2, worst dB within 30 dB of peak)}."""
    groups = {}
    if not ref["outputs"]:
        raise ValueError("reference has no outputs")
    if run["outputs"].keys() != ref["outputs"].keys():
        raise ValueError("output quantities/frequencies do not match the reference")
    for key, entry in ref["outputs"].items():
        values, reference, _, _ = aligned(key, run["outputs"][key], entry)
        groups.setdefault(key.rsplit("@", 1)[0], []).append((values, reference))
    result = {}
    for quantity, pairs in groups.items():
        num = den = worst = 0.0
        for values, reference in pairs:
            num += sum(abs(a - b) ** 2 for a, b in zip(values, reference))
            den += sum(abs(b) ** 2 for b in reference)
            peak = max((abs(b) for b in reference), default=0.0)
            for a, b in zip(values, reference):
                if abs(b) > peak * 10 ** (-30 / 20):
                    error = abs(20 * math.log10(abs(a) / abs(b))) if abs(a) else math.inf
                    worst = max(worst, error)
        relative = math.sqrt(num / den) if den else (math.inf if num else 0.0)
        result[quantity] = (relative, worst)
    return result


def pointwise(run, ref):
    """{output key: (labels, [(max complex relative error, max |error| at exact-zero references)], verified)}.

    One entry per index of the output's first axis. For compiled-system outputs whose first axis is
    "excitation", the labels are the excitation port ids and candidate rows are matched to the
    reference by id (`aligned`); other first axes are labelled with the axis name. Files written
    before identities were kept are compared by position and marked unverified.
    """
    if run["outputs"].keys() != ref["outputs"].keys():
        raise ValueError("output quantities/frequencies do not match the reference")
    result = {}
    for key, entry in ref["outputs"].items():
        values, reference, labels, verified = aligned(key, run["outputs"][key], entry)
        rows = len(labels)
        width = len(reference) // rows if rows else 0
        per_row = []
        for row in range(rows):
            relative = zero_absolute = 0.0
            for a, b in zip(values[row * width : (row + 1) * width], reference[row * width : (row + 1) * width]):
                if b == 0:
                    zero_absolute = max(zero_absolute, abs(a))
                else:
                    relative = max(relative, abs(a - b) / abs(b))
            per_row.append((relative, zero_absolute))
        result[key] = (labels, per_row, verified)
    return result


def stage_accuracy(runs, reference):
    """Validate every repeat and report each metric's worst value."""
    worst = {}
    for index, run in enumerate(runs, start=1):
        try:
            metrics = accuracy(run, reference)
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from exc
        for quantity, (relative, db) in metrics.items():
            previous = worst.get(quantity, (0.0, 0.0))
            worst[quantity] = (max(previous[0], relative), max(previous[1], db))
    return worst


def sections(runs):
    """Median over runs of each section's sweep total, in first-seen order."""
    keys = []
    for run in runs:
        for row in run["frequencies"]:
            keys.extend(k for k in row["timings"] if k not in keys)
    totals = {
        k: statistics.median(sum(r["timings"].get(k, 0.0) for r in run["frequencies"]) for run in runs) for k in keys
    }
    return {k: v for k, v in totals.items() if v >= 0.01}


def warmup_condition(run):
    """(kind, ordered warm-up frequencies or None when unknown, first sweep in its worker) of one run.

    Records without `warmup` predate it: the fork's cold runs (empty --warmup-frequencies) wrote
    only `warmup_s: 0.0`; every other legacy run was warmed with a list it did not store. Sweep 1
    pays one-off costs later sweeps in the same worker do not (docs/Benchmarking.md), so it is
    only comparable with another sweep 1.
    """
    first = run.get("repeat_in_worker", 1) == 1
    if "warmup" not in run:
        return ("none", (), first) if run.get("warmup_s") == 0.0 else ("two", None, first)
    if run["warmup"] == "none":
        return ("none", (), first)
    listed = run.get("warmup_frequencies")
    return (run["warmup"], None if listed is None else tuple(float(f) for f in listed), first)


def warmups_comparable(conditions):
    """Equal conditions, and none whose warm-up frequencies are unknown."""
    return len(conditions) == 1 and all(frequencies is not None for _, frequencies, _ in conditions)


def describe_warmup(condition):
    kind, frequencies, first = condition
    sweep = "sweep 1" if first else "later sweep"
    if frequencies is None:
        return f"{kind} (frequencies not recorded), {sweep}"
    if kind == "none":
        return f"none, {sweep}"
    return f"{kind} at {', '.join(f'{f:g}' for f in frequencies)} Hz, {sweep}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", action="append", required=True, help="LABEL=GLOB")
    parser.add_argument("--reference", type=Path, help="run JSON to measure accuracy against")
    parser.add_argument("--variance", type=float, help="established run-to-run half-range, percent")
    parser.add_argument(
        "--pointwise",
        action="store_true",
        help="with --reference: per output, frequency and excitation, the largest pointwise complex relative error",
    )
    parser.add_argument(
        "--allow-mixed-warmup",
        action="store_true",
        help="compare runs taken with different --warmup settings (cold and warmed sweeps)",
    )
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None

    stages = []
    for spec in args.stage:
        label, pattern = spec.split("=", 1)
        runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(pattern))]
        if not runs:
            raise SystemExit(f"no runs match {pattern!r}")
        stages.append((label, runs))
    # A cold sweep (--warmup none) includes run-time compilation a warmed one does not, and a
    # warm-up at other frequencies absorbs other compilation: compare only equal conditions.
    warmups = {warmup_condition(run) for _, runs in stages for run in runs}
    if not warmups_comparable(warmups) and not args.allow_mixed_warmup:
        parser.error(
            f"runs differ in their warm-up or its frequencies are not recorded "
            f"({'; '.join(sorted(map(describe_warmup, warmups)))}); pass --allow-mixed-warmup to compare them"
        )

    first_median = statistics.median(r["wall_s"] for r in stages[0][1])
    for label, runs in stages:
        walls = [r["wall_s"] for r in runs]
        median = statistics.median(walls)
        half_range = (max(walls) - min(walls)) / 2 / median * 100
        memories = [r["memory_mb"] for r in runs]
        memory_kinds = {
            tuple(
                r.get("memory_measurement", {}).get(key)
                for key in (
                    "metric",
                    "scope",
                    "peak_kind",
                    "poll_interval_s",
                    "dedicated_gpu_memory",
                )
            )
            for r in runs
        }
        print(f"{label} ({runs[0]['commit']}, {runs[0]['backend']}, n={len(runs)})")
        print(
            f"  wall    {median:.2f} s  range {min(walls):.2f}-{max(walls):.2f} (±{half_range:.1f}%)"
            f"  {first_median / median:.2f}x vs {stages[0][0]}"
        )
        if len(memory_kinds) != 1:
            print("  memory  unavailable (measurement methods differ across runs)")
        elif all(m["peak_sweep"] is not None and m["before_sweep"] is not None for m in memories):
            peak = statistics.median(m["peak_sweep"] for m in memories)
            growth = statistics.median(m["peak_sweep"] - m["before_sweep"] for m in memories)
            print(f"  memory  peak {peak:.0f} MB, +{growth:.0f} MB over the pre-sweep worker")
            metric, scope, peak_kind, interval, gpu = next(iter(memory_kinds))
            if metric is None:
                print("          measurement method unspecified (legacy report)")
            else:
                print(f"          {metric}; {scope}; {peak_kind}; polling {interval} s; dedicated GPU: {gpu}")
        else:
            print("  memory  unavailable (not measured for every run)")
        print("  sections " + "  ".join(f"{k.removesuffix('_s')} {v:.2f}" for k, v in sections(runs).items()))
        if reference is not None:
            try:
                metrics = stage_accuracy(runs, reference)
            except ValueError as exc:
                parser.error(f"{label}: {exc}")
            print(
                "  accuracy (worst across runs) "
                + "; ".join(f"{q} {rel:.1e} rel, {db:.3f} dB" for q, (rel, db) in metrics.items())
            )
            if args.pointwise:
                worst = {}
                for run in runs:
                    try:
                        rows = pointwise(run, reference)
                    except ValueError as exc:
                        parser.error(f"{label}: {exc}")
                    for key, (labels, per_row, verified) in rows.items():
                        previous = worst.get(key, (labels, [(0.0, 0.0)] * len(per_row), True))
                        worst[key] = (
                            labels,
                            [(max(a[0], b[0]), max(a[1], b[1])) for a, b in zip(previous[1], per_row)],
                            previous[2] and verified,
                        )
                print(
                    "  pointwise (worst across runs; per first-axis entry: max complex rel. error / max |error| at zeros)"
                )
                for key, (labels, per_row, verified) in worst.items():
                    cells = ", ".join(f"{label} {rel:.3e} / {zero:.1e}" for label, (rel, zero) in zip(labels, per_row))
                    note = "" if verified else "  [order unverified: run file without port ids]"
                    print(f"    {key}: {cells}{note}")
    print("changes:")
    for (label_a, runs_a), (label_b, runs_b) in zip(stages, stages[1:]):
        a, b = [r["wall_s"] for r in runs_a], [r["wall_s"] for r in runs_b]
        change = statistics.median(a) / statistics.median(b) - 1
        size = f"{change * 100:.1f}% faster" if change > 0 else f"{-change / (1 + change) * 100:.1f}% slower"
        if args.variance is not None:
            real = abs(change) * 100 > 2 * args.variance
            verdict = size if real else f"close ({size}, within 2x ±{args.variance}%): add runs, check sections"
        elif min(len(a), len(b)) >= 3:
            overlap = min(max(a), max(b)) >= max(min(a), min(b))
            verdict = f"within variance ({size})" if overlap else size
        else:
            verdict = f"{size}; no verdict without --variance or 3+ runs per stage"
        print(f"  {label_a} -> {label_b}: {verdict}")


if __name__ == "__main__":
    main()
