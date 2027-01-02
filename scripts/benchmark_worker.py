"""Time one BEAT sweep through the real worker and keep what is needed to compare it.

One invocation = one configuration: a worker is started, a two-frequency warm-up
request absorbs most JIT compilation, then --repeats timed sweeps run in that same
warm worker. Both entry points rebuild their per-request caches for every request.
Sweep 1 matches a fresh worker's sweep, including one-off costs the short warm-up
does not trigger; later sweeps are steady state and can be faster. Compare sweep 1
with sweep 1, or repeats with repeats. The result JSON records wall
time, every per-frequency section timing the worker reports, worker memory, the
effective diagnostics, and the complex outputs (for accuracy against a reference).
See docs/Benchmarking.md for the procedure; compare runs with compare_benchmarks.py.

  python scripts/benchmark_worker.py --request system.json --backend metal --out run.json
  python scripts/benchmark_worker.py --mesh box.msh --backend cpu --out run.json

--request takes a compiled-system request (the path Boundary Lab system solves use);
--mesh builds a source request for the exterior radiator driver. The engine that
runs is whichever `beat_engine` is importable, so benchmark another commit with
PYTHONPATH=<checkout>/src.
"""

import argparse
import array
import base64
import ctypes
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

from beat_engine import EngineWorker, engine_paths

DEFAULT_FREQUENCIES = [20.0 * 1000.0 ** (i / 11) for i in range(12)]  # 12 log-spaced, 20 Hz - 20 kHz
MEMORY_POLL_INTERVAL_S = 0.02


def windows_working_set_reader(pid):
    """Read current resident host bytes; neither lifetime peak nor GPU VRAM."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_uint32]
    kernel.K32GetProcessMemoryInfo.restype = ctypes.c_int
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_int

    def read():
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return counters.WorkingSetSize
        finally:
            kernel.CloseHandle(handle)

    return read


def swap_used_reader():
    """Callable returning the machine's used swap in bytes (macOS vm.swapusage, Linux /proc/meminfo), or None."""
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        except OSError:
            return lambda: None

        class XswUsage(ctypes.Structure):
            _fields_ = [
                ("total", ctypes.c_uint64),
                ("avail", ctypes.c_uint64),
                ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32),
                ("encrypted", ctypes.c_bool),
            ]

        buf = XswUsage()
        size = ctypes.c_size_t(ctypes.sizeof(buf))

        def read_darwin():
            size.value = ctypes.sizeof(buf)
            ok = libc.sysctlbyname(b"vm.swapusage", ctypes.byref(buf), ctypes.byref(size), None, 0) == 0
            return int(buf.used) if ok else None

        return read_darwin
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():

        def read_linux():
            values = {}
            for line in meminfo.read_text().splitlines():
                key, _, rest = line.partition(":")
                if key in ("SwapTotal", "SwapFree"):
                    values[key] = int(rest.split()[0]) * 1024
            if len(values) != 2:
                return None
            return values["SwapTotal"] - values["SwapFree"]

        return read_linux
    return lambda: None


class PeakMemory:
    """Peak memory of one process, polled from a thread.

    macOS: phys_footprint, which includes Metal buffers in unified memory (RSS
    does not). Linux: VmRSS. Windows: current process working set (host RAM,
    not dedicated GPU memory). Peaks are sampled within the sweep, not lifetime.
    """

    def __init__(self, pid: int, interval_s: float = MEMORY_POLL_INTERVAL_S):
        self.pid, self.interval_s, self.peak = pid, interval_s, None
        self._read = self._reader()
        self._read_swap = swap_used_reader()
        self.swap_start = self.swap_peak = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _reader(self):
        if sys.platform == "win32":
            return windows_working_set_reader(self.pid)
        if sys.platform == "darwin":
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

            class RUsageV4(ctypes.Structure):
                _fields_ = [("uuid", ctypes.c_uint8 * 16), ("vals", ctypes.c_uint64 * 36)]

            buf = RUsageV4()
            return lambda: buf.vals[7] if libc.proc_pid_rusage(self.pid, 4, ctypes.byref(buf)) == 0 else None
        status = Path(f"/proc/{self.pid}/status")
        if status.exists():

            def read():
                for line in status.read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
                return None

            return read
        return lambda: None

    def _read_safely(self):
        # The worker may have exited (a failed sweep): a missing process is a missing sample, never an
        # exception that would replace the worker's own error (ChatGPT review on PR #42).
        try:
            return self._read()
        except (OSError, ValueError):
            return None

    def current_mb(self) -> float | None:
        value = self._read_safely()
        return None if value is None else value / 2**20

    @property
    def peak_mb(self) -> float | None:
        return None if self.peak is None else self.peak / 2**20

    @property
    def swap_mb(self) -> dict:
        """Machine-wide used swap at the start of the phase and its sampled peak (MB; None = not measured)."""
        mb = lambda v: None if v is None else v / 2**20  # noqa: E731
        return {"start": mb(self.swap_start), "peak": mb(self.swap_peak)}

    def _sample(self):
        value = self._read_safely()
        if value is not None:
            self.peak = value if self.peak is None else max(self.peak, value)
        try:
            swap = self._read_swap()
        except (OSError, ValueError):
            swap = None
        if swap is not None:
            if self.swap_start is None:
                self.swap_start = swap
            self.swap_peak = swap if self.swap_peak is None else max(self.swap_peak, swap)

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()


def source_request(mesh: Path, backend: str, frequencies, scale: float, tag: int):
    return {
        "config": {
            "mesh_file": str(mesh),
            "scale_factor": scale,
            "tag_throat": tag,
            "symmetry": "off",
            "step_size": 5.0,
            "distance": 2.0,
            "quadrature_order": 4,
            "singular_order": 4,
        },
        "frequencies_hz": frequencies,
        "beat_engine_backend": backend,
    }


def _weight_sweeps(request: dict) -> list:
    return [
        (output.get("options") or {}).get("excitation_weights_sweep")
        for output in request.get("outputs") or []
        if (output.get("options") or {}).get("excitation_weights_sweep")
    ]


def weight_row_indices(request: dict, frequencies) -> list | None:
    """Captured sweep position whose excitation_weights_sweep row each chosen frequency takes.

    The Julia driver reads the rows by position in the sweep (BeatEngineCompiledDriver.jl), so an
    unchanged sweep keeps its positions, duplicates included. For a subset, an exact frequency match
    wins over a merely close one; several candidate positions with different rows are refused
    (pass the indices explicitly). None when no output has a weight sweep."""
    sweeps = _weight_sweeps(request)
    if not sweeps:
        return None
    captured = [float(g) for g in request.get("frequencies_hz") or []]
    for sweep in sweeps:
        if len(sweep) != len(captured):
            raise ValueError("excitation_weights_sweep does not match the captured frequencies")
    chosen = [float(f) for f in frequencies]
    if chosen == captured:
        # Only an exactly unchanged sweep keeps its positions; a reordered or repeated list of
        # merely close frequencies goes through the exact matching below.
        return list(range(len(chosen)))
    indices = []
    for f in chosen:
        candidates = [i for i, g in enumerate(captured) if g == f] or [
            i for i, g in enumerate(captured) if math.isclose(g, f, rel_tol=1e-9, abs_tol=1e-6)
        ]
        if not candidates:
            raise ValueError(f"no excitation_weights_sweep row for {f:g} Hz in the request")
        if any(len({json.dumps(sweep[i], sort_keys=True) for i in candidates}) > 1 for sweep in sweeps):
            raise ValueError(
                f"{f:g} Hz matches sweep positions {candidates} with different excitation weights; "
                "the position must be given explicitly"
            )
        indices.append(candidates[0])
    return indices


def select_weight_rows(request: dict, frequencies, indices=None) -> None:
    """Keep excitation_weights_sweep rows aligned with the chosen frequencies (one row each, duplicates included).

    `indices` are the captured sweep positions of `frequencies`; without them they are resolved by
    weight_row_indices."""
    if not _weight_sweeps(request):
        return
    if indices is None:
        indices = weight_row_indices(request, frequencies)
    if len(indices) != len(frequencies):
        raise ValueError("one captured sweep position per chosen frequency is required")
    captured = request.get("frequencies_hz") or []
    for output in request.get("outputs") or []:
        options = output.get("options") or {}
        sweep = options.get("excitation_weights_sweep")
        if not sweep:
            continue
        if len(sweep) != len(captured):
            raise ValueError(f"{output.get('id')}: excitation_weights_sweep does not match the captured frequencies")
        rows = []
        for f, index in zip(frequencies, indices):
            if not 0 <= index < len(captured) or not math.isclose(
                float(captured[index]), float(f), rel_tol=1e-9, abs_tol=1e-6
            ):
                raise ValueError(f"{output.get('id')}: sweep position {index} is not {f:g} Hz in the request")
            rows.append(sweep[index])
        options["excitation_weights_sweep"] = rows


def system_request(path: Path, backend: str, precision: str, frequencies, indices=None):
    request = json.loads(path.read_text())
    select_weight_rows(request, frequencies, indices)
    request["frequencies_hz"] = frequencies
    request.setdefault("solver_options", {}).update({"bem_backend": backend, "precision": precision})
    return request


def outputs_of(result, *, requested_frequency=None, frequency_index=0) -> dict:
    """Complex outputs keyed by quantity, output ID, sweep index and frequency."""
    actual_frequency = float(result["freq_hz"])
    freq = actual_frequency if requested_frequency is None else float(requested_frequency)
    # Workers may report a Float32 frequency. Preserve the requested Float64
    # identity while checking that the returned row belongs to this sweep slot.
    if (
        not math.isfinite(freq)
        or not math.isfinite(actual_frequency)
        or not math.isclose(actual_frequency, freq, rel_tol=2e-6, abs_tol=1e-5)
    ):
        raise ValueError("Returned frequency does not match the requested sweep slot")
    found = {}
    for q in result.get("quantities", []):  # compiled-system results
        values = q.get("values")
        if not isinstance(values, dict) or "content_base64" not in values:
            raise ValueError(f"Invalid benchmark output values: {q.get('id')}")
        name = f"{q['quantity']}:{q['id']}"
        if name in found:
            raise ValueError(f"Duplicate benchmark output: {name}")
        found[name] = values
    for key in ("horizontal_pressure", "vertical_pressure"):  # source-request results
        if isinstance(result.get(key), dict):
            found[key] = result[key]
    packed = {}
    for name, wire in found.items():
        if "content_base64" in wire:
            raw = base64.b64decode(wire["content_base64"])
            if wire["dtype"] == "complex64":
                raw = array.array("d", array.array("f", raw)).tobytes()
            shape = wire["shape"]
        else:  # {"real": [[...]], "imag": [[...]]}
            rows_re, rows_im = wire["real"], wire["imag"]
            floats = array.array("d")
            for row_re, row_im in zip(rows_re, rows_im):
                for re, im in zip(row_re, row_im):
                    floats.extend((re, im))
            raw = floats.tobytes()
            shape = [len(rows_re), len(rows_re[0]) if rows_re else 0]
        packed[f"{name}@{frequency_index}:{freq!r}"] = [base64.b64encode(raw).decode(), shape]
    return packed


def forward_solver_line(text):
    """Status callback: the solver's [hmat-mem] phase lines go to this script's stderr (issue #47).

    EngineWorker keeps the worker's stderr internally; without this the redirected benchmark log has
    none of them. Other status lines are not repeated, so the log stays as before."""
    if text.startswith("[hmat-mem]"):
        print(text, file=sys.stderr, flush=True)


def solver_memlog(rows):
    """The H-matrix per-phase memory records of each returned row, with its frequency (issue #47)."""
    out = []
    for result in rows:
        diag = (result.get("diagnostics") or {}).get("coupled_bem_solver_diagnostics")
        records = diag.get("memlog") if isinstance(diag, dict) else None
        if records:
            out.append({"freq_hz": float(result["freq_hz"]), "memlog": records})
    return out


def submit(worker, request, path: Path):
    path.write_text(json.dumps(request))
    rows, started = [], time.perf_counter()
    for event in worker.submit(path, status_callback=forward_solver_line):
        if event["type"] == "result":
            rows.append(event["result"])
        elif event["type"] == "failed":
            raise SystemExit(f"FAILED {path.name}: {event.get('error')}")
    return time.perf_counter() - started, rows


STARTUP_TIMEOUT_ENV = "BEAT_WORKER_STARTUP_TIMEOUT_S"


def parse_startup_timeout(text):
    """Seconds from BEAT_WORKER_STARTUP_TIMEOUT_S: finite and 0 < s <= threading.TIMEOUT_MAX."""
    try:
        seconds = float(text)
    except (TypeError, ValueError):
        raise SystemExit(f"{STARTUP_TIMEOUT_ENV}={text!r} is not a number of seconds.") from None
    if not (math.isfinite(seconds) and 0 < seconds <= threading.TIMEOUT_MAX):
        raise SystemExit(
            f"{STARTUP_TIMEOUT_ENV}={text!r} must be finite and in (0, {threading.TIMEOUT_MAX:g}] seconds."
        )
    return seconds


def worker_startup_options(worker_class, text):
    """Keyword arguments for the worker's start-up limit.

    BEAT_WORKER_STARTUP_TIMEOUT_S unset: nothing is passed, so every client (also an older checkout
    selected with PYTHONPATH) keeps its own default. Set: the value is validated and passed; a client
    without the `startup_timeout_s` parameter is refused with a clear message. A first start that loads
    and compiles optional packages (e.g. CUDA.jl for BLAB_HMATRIX_DEVICE=cuda) can need longer than the
    default.
    """
    if text is None or text.strip() == "":
        return {}
    seconds = parse_startup_timeout(text)
    try:
        accepts = "startup_timeout_s" in inspect.signature(worker_class).parameters
    except (TypeError, ValueError):
        accepts = False
    if not accepts:
        raise SystemExit(
            f"{STARTUP_TIMEOUT_ENV} is set, but the beat_engine client in use ({worker_class.__module__}) "
            "has no startup_timeout_s parameter. Unset the variable or use a newer checkout."
        )
    return {"startup_timeout_s": seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--request", type=Path, help="compiled-system request JSON")
    what.add_argument("--mesh", type=Path, help="mesh for a source (exterior radiator) request")
    parser.add_argument("--backend", required=True, choices=("cpu", "cuda", "rocm", "metal"))
    parser.add_argument("--precision", default="float32", help="compiled-system requests only")
    parser.add_argument("--frequencies", type=float, nargs="+", default=DEFAULT_FREQUENCIES)
    parser.add_argument("--scale", type=float, default=0.001, help="--mesh scale factor")
    parser.add_argument("--tag", type=int, default=2, help="--mesh radiator physical tag")
    parser.add_argument("--threads", default="4")
    parser.add_argument("--label", default="", help="free text stored with the run")
    parser.add_argument(
        "--advertise-metal", action="store_true", help="for workers that run Metal but predate advertising it"
    )
    parser.add_argument("--repeats", type=int, default=1, help="timed sweeps in the one warm worker")
    parser.add_argument(
        "--warmup-frequencies",
        type=int,
        default=2,
        choices=(0, 1, 2),
        help="warm-up solves before the sweep (0 skips the warm-up, e.g. for a long memory run on a large model)",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="run JSON; with --repeats N > 1, one file per sweep as <out>_r<i>.json"
    )
    args = parser.parse_args()

    try:
        paths = engine_paths(args.backend)
    except ValueError:  # packages that predate engine_paths("metal")
        cpu = engine_paths("cpu")
        paths = type(cpu)(**{**cpu.__dict__, "project": Path(cpu.root) / f"julia_{args.backend}"})
    if args.request:
        script = paths.system_solver
        positions = weight_row_indices(json.loads(args.request.read_text()), args.frequencies)
        build = lambda f, i: system_request(args.request, args.backend, args.precision, f, i)  # noqa: E731
    else:
        script = paths.source_solver
        positions = None
        build = lambda f, i: source_request(args.mesh.resolve(), args.backend, f, args.scale, args.tag)  # noqa: E731

    root = Path(paths.root)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    scratch = args.out.with_suffix(".requests")
    scratch.mkdir(parents=True, exist_ok=True)
    worker = EngineWorker(
        julia_executable="julia",
        solver_script=script,
        julia_threads=args.threads,
        julia_project=paths.project,
        **worker_startup_options(EngineWorker, os.environ.get(STARTUP_TIMEOUT_ENV)),
    )
    status = {"state": "starting", "completed_sweeps": [], "repeats": args.repeats, "commit": commit}
    write_status(args, status)
    phase = "startup"
    try:
        started = time.perf_counter()
        worker.ensure_started()
        startup_s = time.perf_counter() - started
        if args.advertise_metal:
            worker._worker_info.setdefault("backends", {}).setdefault(
                "metal", {"available": True, "reason": "", "phasor_conventions": ["exp(-i omega t)"]}
            )
        freqs = list(args.frequencies)
        picks = [len(freqs) // 4, 3 * len(freqs) // 4][: args.warmup_frequencies]
        warm = None if positions is None else [positions[k] for k in picks]
        # The warm-up is measured separately from the sweep (process footprint and machine swap), so a
        # warm-up that already exhausts memory is visible and not hidden behind the sweep's numbers.
        phase = "warmup"
        warm_memory = PeakMemory(worker._process.pid)
        warm_before_mb = warm_memory.current_mb()
        if picks:
            with warm_memory:
                warmup_s, warm_rows = submit(worker, build([freqs[k] for k in picks], warm), scratch / "warmup.json")
        else:  # --warmup-frequencies 0: the sweep's first frequency pays the one-off costs (compilation)
            warmup_s, warm_rows = 0.0, []
        warmup_memory = {
            "before_mb": warm_before_mb,
            "peak_mb": warm_memory.peak_mb,
            "swap_mb": warm_memory.swap_mb,
            "frequencies_hz": [float(freqs[k]) for k in picks],
        }
        # The solver's own per-phase records of the warm-up (BLAB_HMAT_MEMLOG=1), one entry per warm-up
        # solve in order; the sweep's records stay with each frequency of the run.
        warm_memlog = solver_memlog(warm_rows)
        if warm_memlog:
            warmup_memory["solver_memlog"] = warm_memlog
        # Saved right after the phase: a failure in a later sweep keeps the warm-up diagnosis.
        status.update(state="warmup_done", startup_s=startup_s, warmup_s=warmup_s, warmup_memory=warmup_memory)
        write_status(args, status)
        for repeat in range(1, args.repeats + 1):
            phase = f"sweep {repeat}"
            memory = PeakMemory(worker._process.pid)
            before_mb = memory.current_mb()
            with memory:
                wall_s, rows = submit(worker, build(freqs, positions), scratch / f"sweep_{repeat}.json")
            # Saved before the next sweep and before the worker is stopped, so a later failure or a
            # teardown timeout keeps every finished sweep (as in PR #41).
            write_run(
                run_path(args, repeat),
                args,
                commit,
                startup_s,
                warmup_s,
                repeat,
                wall_s,
                rows,
                before_mb,
                memory.peak_mb,
                warmup_memory=warmup_memory,
                sweep_swap_mb=memory.swap_mb,
            )
            status["completed_sweeps"].append(repeat)
            status["state"] = "sweeping"
            write_status(args, status)
    except BaseException as exc:
        # The run stays recognisably incomplete: failed phase and error next to the finished sweeps.
        status.update(state="failed", failed_phase=phase, error=f"{type(exc).__name__}: {exc}")
        try:
            write_status(args, status)
        except OSError:
            pass
        # Teardown is its own phase; a teardown failure is recorded separately and never replaces the
        # primary error, which is what propagates (ChatGPT review on PR #42).
        teardown(worker, args, status, primary_failed=True)
        raise
    teardown(worker, args, status, primary_failed=False)
    status["state"] = "completed"
    write_status(args, status)


def teardown(worker, args, status, primary_failed):
    """Stop the worker as phase "teardown"; record a failure there in the status file.

    After a primary failure the teardown error is kept as `teardown_error` next to the primary
    `error` and swallowed, so the primary error propagates. Without one the run is marked failed in
    phase "teardown" (finished sweeps stay listed) and the teardown error propagates.
    """
    status["teardown"] = "running"
    try:
        write_status(args, status)  # a teardown that hangs or is killed shows as such
    except OSError:
        pass
    try:
        worker.terminate()
    except BaseException as exc:
        status["teardown"] = "failed"
        status["teardown_error"] = f"{type(exc).__name__}: {exc}"
        if not primary_failed:
            status.update(state="failed", failed_phase="teardown", error=status["teardown_error"])
        try:
            write_status(args, status)
        except OSError:
            pass
        if not primary_failed:
            raise
        return
    status["teardown"] = "done"
    if primary_failed:
        try:
            write_status(args, status)
        except OSError:
            pass


def run_path(args, repeat):
    """Result JSON of sweep `repeat`: --out itself for one sweep, <out>_r<i>.json otherwise."""
    return args.out if args.repeats == 1 else args.out.with_name(f"{args.out.stem}_r{repeat}.json")


def status_path(args):
    """Run status next to the results: state, failed phase, finished sweeps, warm-up diagnosis."""
    return args.out.with_name(f"{args.out.stem}.status.json")


def write_json_atomic(path: Path, record):
    """A reader never sees a half-written file, and an interrupted write leaves the old one."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(record))
    os.replace(partial, path)


def write_status(args, status):
    write_json_atomic(status_path(args), status)


def write_run(
    out,
    args,
    commit,
    startup_s,
    warmup_s,
    repeat,
    wall_s,
    rows,
    before_mb,
    peak_mb,
    warmup_memory=None,
    sweep_swap_mb=None,
):
    frequencies, outputs = [], {}
    for index, (result, requested_frequency) in enumerate(zip(rows, args.frequencies, strict=True)):
        diagnostics = result.get("diagnostics") or {}
        timings = result.get("timings") or diagnostics.get("timings") or {}
        frequencies.append(
            {
                "freq_hz": float(result["freq_hz"]),
                "requested_freq_hz": float(requested_frequency),
                "timings": {k: v for k, v in timings.items() if isinstance(v, (int, float))},
                "diagnostics": {k: v for k, v in diagnostics.items() if isinstance(v, (int, float, str, bool))},
            }
        )
        # The external BEM solver's own report (H-matrix build seconds, storage, GMRES iterations) is a
        # small nested dict; keep it as-is so step-6 runs show where the H-matrix time goes.
        if isinstance(diagnostics.get("coupled_bem_solver_diagnostics"), dict):
            frequencies[-1]["coupled_bem_solver_diagnostics"] = diagnostics["coupled_bem_solver_diagnostics"]
        outputs.update(outputs_of(result, requested_frequency=requested_frequency, frequency_index=index))
    record = {
        "label": args.label,
        "commit": commit,
        "backend": args.backend,
        "precision": args.precision,
        "case": str(args.request or args.mesh),
        "threads": args.threads,
        "host": platform.machine(),
        "startup_s": startup_s,
        "warmup_s": warmup_s,
        "repeat_in_worker": repeat,
        "wall_s": wall_s,
        "memory_mb": {"before_sweep": before_mb, "peak_sweep": peak_mb},
        # Warm-up phase (process footprint, machine swap) and the sweep's machine swap; None = not measured.
        "warmup_memory": warmup_memory,
        "sweep_swap_mb": sweep_swap_mb,
        "memory_measurement": {
            "metric": {"win32": "working_set", "linux": "resident_set", "darwin": "phys_footprint"}.get(
                sys.platform, "unavailable"
            ),
            "scope": "worker_process",
            "peak_kind": "sampled_within_sweep",
            "poll_interval_s": MEMORY_POLL_INTERVAL_S,
            "dedicated_gpu_memory": "not_measured",
        },
        "frequencies": frequencies,
        "outputs": outputs,
        "output_key_version": 2,
    }
    write_json_atomic(out, record)
    totals = {}
    for row in frequencies:
        for key, value in row["timings"].items():
            totals[key] = totals.get(key, 0.0) + value
    sections = "  ".join(f"{k}={v:.2f}" for k, v in sorted(totals.items()) if v >= 0.01)
    peak = "unavailable" if peak_mb is None else f"{peak_mb:.0f} MB"
    print(f"{commit} {args.backend} r{repeat}: wall {wall_s:.2f} s  peak {peak}  {sections}")


if __name__ == "__main__":
    main()
