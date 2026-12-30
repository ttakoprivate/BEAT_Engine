import argparse
import array
import base64
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load_script("benchmark_worker")
compare = load_script("compare_benchmarks")


@pytest.mark.parametrize("failure", [None, "open", "query"])
def test_windows_reader_uses_current_bytes_and_closes_handles(monkeypatch, failure):
    closed = []
    handle = 2**40 + 123  # Catch accidental truncation of a 64-bit HANDLE.

    def query(process, pointer, size):
        assert process == handle
        pointer._obj.PeakWorkingSetSize = 64 * 2**20
        pointer._obj.WorkingSetSize = 8 * 2**20
        return failure != "query"

    kernel = SimpleNamespace(
        OpenProcess=lambda *args: 0 if failure == "open" else handle,
        K32GetProcessMemoryInfo=query,
        CloseHandle=lambda process: closed.append(process),
    )
    monkeypatch.setattr(benchmark.ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    value = benchmark.windows_working_set_reader(1234)()
    assert value == (8 * 2**20 if failure is None else None)
    assert closed == ([] if failure == "open" else [handle])


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows working-set API")
def test_windows_memory_tracks_touched_allocation():
    memory = benchmark.PeakMemory(os.getpid())
    before = memory.current_mb()
    assert before is not None and before > 0
    with memory:
        allocation = bytearray(32 * 2**20)
        allocation[::4096] = b"x" * (len(allocation) // 4096)
        during = memory.current_mb()
    assert during > before + 16
    assert memory.peak_mb > before + 16
    assert allocation[0] == ord("x")


def wire(values, shape=None):
    floats = array.array("d", (part for value in values for part in (complex(value).real, complex(value).imag)))
    return [base64.b64encode(floats.tobytes()).decode(), shape if shape is not None else [len(values)]]


def run(values, shape=None):
    return {"outputs": {"pressure@100.000": wire(values, shape)}}


def test_windows_report_preserves_unavailable_memory(tmp_path, monkeypatch, capsys):
    monkeypatch.delattr(os, "uname", raising=False)
    monkeypatch.setattr(benchmark.PeakMemory, "_reader", lambda self: lambda: None)
    with benchmark.PeakMemory(os.getpid()) as memory:
        assert memory.current_mb() is None
    assert memory.peak_mb is None
    args = argparse.Namespace(
        label="test", backend="cpu", precision="float32", request=None, mesh="test.msh", threads="2", frequencies=[]
    )
    out = tmp_path / "run.json"
    benchmark.write_run(out, args, "test", 0, 0, 1, 1, [], None, memory.peak_mb)
    record = json.loads(out.read_text())
    assert record["memory_mb"] == {"before_sweep": None, "peak_sweep": None}
    assert record["host"] == benchmark.platform.machine()
    assert "peak unavailable" in capsys.readouterr().out


def benchmark_result(frequency, values=(1, 2)):
    return {
        "freq_hz": frequency,
        "quantities": [
            {
                "id": name,
                "quantity": "exterior_pressure",
                "values": {
                    "dtype": "complex128",
                    "shape": [1],
                    "content_base64": wire([value])[0],
                },
            }
            for name, value in zip(("probe@near", "probe@far"), values)
        ],
    }


def test_benchmark_preserves_same_quantity_outputs_and_close_frequencies():
    outputs = {}
    for index, frequency in enumerate((100.0001, 100.0002, 100.0001)):
        outputs.update(benchmark.outputs_of(benchmark_result(frequency), frequency_index=index))
    assert len(outputs) == 6
    metrics = compare.accuracy({"outputs": outputs}, {"outputs": outputs})
    assert set(metrics) == {"exterior_pressure:probe@near", "exterior_pressure:probe@far"}
    changed = dict(outputs)
    key = next(key for key in outputs if "probe@far" in key)
    changed[key] = wire([4])
    assert compare.accuracy({"outputs": changed}, {"outputs": outputs})["exterior_pressure:probe@far"][0] > 0


def test_benchmark_canonicalizes_float32_frequency_without_rounding_identity():
    frequency = 123.456789
    reported = array.array("f", [frequency])[0]
    actual = benchmark.outputs_of(benchmark_result(reported), requested_frequency=frequency)
    expected = benchmark.outputs_of(benchmark_result(frequency), requested_frequency=frequency)
    assert actual == expected
    with pytest.raises(ValueError, match="frequency"):
        benchmark.outputs_of(benchmark_result(124), requested_frequency=frequency)


def test_benchmark_rejects_duplicate_output_identity():
    result = benchmark_result(100)
    result["quantities"].append(result["quantities"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        benchmark.outputs_of(result)


def test_benchmark_rejects_invalid_output_instead_of_dropping_it():
    result = benchmark_result(100)
    result["quantities"][1]["values"] = None
    with pytest.raises(ValueError, match="Invalid benchmark output"):
        benchmark.outputs_of(result)


def test_benchmark_rejects_missing_sweep_rows(tmp_path):
    args = argparse.Namespace(frequencies=[100, 200])
    with pytest.raises(ValueError, match="zip"):
        benchmark.write_run(tmp_path / "run.json", args, "test", 0, 0, 1, 1, [benchmark_result(100)], None, None)
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize("actual", [run([1]), run([1], [2]), run([1, 2], [1, 2]), {"outputs": {}}])
def test_accuracy_rejects_missing_or_truncated_outputs(actual):
    with pytest.raises(ValueError, match="shape|length|quantities"):
        compare.accuracy(actual, run([1, 2]))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_accuracy_rejects_nonfinite_values(value):
    with pytest.raises(ValueError, match="non-finite"):
        compare.accuracy(run([value]), run([1]))
    with pytest.raises(ValueError, match="non-finite"):
        compare.accuracy(run([1]), run([value]))


def test_accuracy_handles_zero_signals():
    assert compare.accuracy(run([0]), run([1]))["pressure"] == (1.0, math.inf)
    assert compare.accuracy(run([1]), run([0]))["pressure"][0] == math.inf
    assert compare.accuracy(run([0]), run([0]))["pressure"] == (0.0, 0.0)


def test_accuracy_measures_complex_phase():
    relative, db = compare.accuracy(run([1j]), run([1]))["pressure"]
    assert relative == pytest.approx(math.sqrt(2))
    assert db == 0


def test_stage_checks_later_repeats():
    ref = run([1])
    relative, db = compare.stage_accuracy([ref, run([2])], ref)["pressure"]
    assert relative == 1
    assert db == pytest.approx(20 * math.log10(2))
    with pytest.raises(ValueError, match="run 2"):
        compare.stage_accuracy([ref, run([])], ref)


def test_cli_compares_all_repeats_with_unavailable_memory(tmp_path, monkeypatch, capsys):
    for index, value in enumerate([1, 2]):
        record = {
            **run([value]),
            "wall_s": 1.0,
            "commit": "test",
            "backend": "cpu",
            "memory_mb": {"before_sweep": None, "peak_sweep": None},
            "frequencies": [],
        }
        (tmp_path / f"run{index}.json").write_text(json.dumps(record))
    monkeypatch.setattr(
        sys, "argv", ["compare", "--reference", str(tmp_path / "run0.json"), "--stage", f"cpu={tmp_path / 'run*.json'}"]
    )
    compare.main()
    output = capsys.readouterr().out
    assert "memory  unavailable" in output
    assert "pressure 1.0e+00 rel, 6.021 dB" in output


def test_cli_rejects_invalid_later_repeat(tmp_path, monkeypatch):
    reference = {
        **run([1]),
        "wall_s": 1.0,
        "commit": "test",
        "backend": "cpu",
        "memory_mb": {"before_sweep": None, "peak_sweep": None},
        "frequencies": [],
    }
    (tmp_path / "run0.json").write_text(json.dumps(reference))
    (tmp_path / "run1.json").write_text(json.dumps({**reference, "outputs": {}}))
    monkeypatch.setattr(
        sys, "argv", ["compare", "--reference", str(tmp_path / "run0.json"), "--stage", f"cpu={tmp_path / 'run*.json'}"]
    )
    with pytest.raises(SystemExit) as exc:
        compare.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("kind", ["working_set", "mixed", "legacy"])
def test_cli_labels_memory_and_does_not_mix_measurements(tmp_path, monkeypatch, capsys, kind):
    for index in range(2):
        record = {
            "wall_s": 1.0,
            "commit": "test",
            "backend": "rocm",
            "frequencies": [],
            "memory_mb": {"before_sweep": 100.0, "peak_sweep": 120.0},
        }
        if kind != "legacy":
            record["memory_measurement"] = {
                "metric": "resident_set" if kind == "mixed" and index else "working_set",
                "scope": "worker_process",
                "peak_kind": "sampled_within_sweep",
                "poll_interval_s": 0.02,
                "dedicated_gpu_memory": "not_measured",
            }
        (tmp_path / f"run{index}.json").write_text(json.dumps(record))
    monkeypatch.setattr(sys, "argv", ["compare", "--stage", f"rocm={tmp_path / 'run*.json'}"])
    compare.main()
    output = capsys.readouterr().out
    if kind == "mixed":
        assert "measurement methods differ" in output
        assert "peak 120" not in output
    else:
        assert "peak 120 MB" in output
        if kind == "legacy":
            assert "unspecified (legacy report)" in output
        else:
            assert "working_set; worker_process; sampled_within_sweep" in output
            assert "dedicated GPU: not_measured" in output


def test_system_request_selects_weight_rows_for_the_chosen_frequencies(tmp_path):
    w10, w20 = [{"real": 1.0}], [{"real": 0.5, "imag": 0.2}]
    captured = {
        "frequencies_hz": [10000.0, 20000.0],
        "outputs": [
            {"id": "far", "quantity": "exterior_pressure", "options": {"excitation_weights_sweep": [w10, w20]}},
            {"id": "p1", "quantity": "polar_pressure"},
        ],
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(captured))

    def rows(frequencies):
        request = benchmark.system_request(path, "cpu", "float64", frequencies)
        assert request["frequencies_hz"] == frequencies
        return request["outputs"][0]["options"]["excitation_weights_sweep"]

    assert rows([20000.0, 20000.0]) == [w20, w20]  # warm-up of a single-frequency run
    assert rows([20000.0]) == [w20]
    assert rows([10000.0, 20000.0]) == [w10, w20]
    with pytest.raises(ValueError):
        rows([15000.0])  # no captured weights for an uncaptured frequency


def test_weight_rows_keep_sweep_positions_and_prefer_exact_matches(tmp_path):
    a, b = [{"real": 1.0}, {"real": 0.0}], [{"real": 0.0}, {"real": 1.0}]

    def request(frequencies, sweep):
        path = tmp_path / "request.json"
        path.write_text(
            json.dumps(
                {
                    "frequencies_hz": frequencies,
                    "outputs": [
                        {"id": "far", "quantity": "exterior_pressure", "options": {"excitation_weights_sweep": sweep}}
                    ],
                }
            )
        )
        return path

    def rows(path, frequencies, indices=None):
        built = benchmark.system_request(path, "cpu", "float64", frequencies, indices)
        return built["outputs"][0]["options"]["excitation_weights_sweep"]

    # Unchanged sweep with a repeated frequency: every position keeps its own excitation.
    repeated = request([10000.0, 20000.0, 20000.0], [[], a, b])
    captured = json.loads(repeated.read_text())
    positions = benchmark.weight_row_indices(captured, [10000.0, 20000.0, 20000.0])
    assert positions == [0, 1, 2]
    assert rows(repeated, [10000.0, 20000.0, 20000.0], positions) == [[], a, b]
    assert rows(repeated, [10000.0, 20000.0, 20000.0]) == [[], a, b]
    assert rows(repeated, [20000.0, 20000.0], [positions[1], positions[2]]) == [a, b]  # warm-up subset
    with pytest.raises(ValueError):
        rows(repeated, [20000.0])  # two positions, two different rows: refuse rather than guess
    with pytest.raises(ValueError):
        rows(repeated, [20000.0], [0])  # an explicit position must hold that frequency

    # Exact match behind a close neighbour wins.
    near = request([10000.0, 20000.00001, 20000.0], [[], a, []])
    assert rows(near, [20000.0]) == [[]]
    assert rows(near, [20000.00001]) == [a]

    # Equal rows at several positions are not ambiguous.
    same = request([10000.0, 20000.0, 20000.0], [[], a, a])
    assert rows(same, [20000.0]) == [a]


def test_weight_rows_reordered_close_sweep_uses_exact_matching(tmp_path):
    """Regression (review of PR #33): an equally long but changed list of close frequencies
    must not be taken for the unchanged sweep."""
    import itertools

    a, b = [{"real": 1.0}, {"real": 0.0}], [{"real": 0.0}, {"real": 1.0}]
    captured_hz = [10000.0, 20000.00001, 20000.0]
    by_frequency = {10000.0: [], 20000.00001: a, 20000.0: b}
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "frequencies_hz": captured_hz,
                "outputs": [
                    {"id": "far", "quantity": "exterior_pressure", "options": {"excitation_weights_sweep": [[], a, b]}}
                ],
            }
        )
    )

    built = benchmark.system_request(path, "cpu", "float64", [10000.0, 20000.0, 20000.00001])
    assert built["outputs"][0]["options"]["excitation_weights_sweep"] == [[], b, a]

    for chosen in itertools.product(captured_hz, repeat=3):
        chosen = list(chosen)
        built = benchmark.system_request(path, "cpu", "float64", chosen)
        assert built["outputs"][0]["options"]["excitation_weights_sweep"] == [by_frequency[f] for f in chosen]


class _OldClient:
    """Worker class of an older checkout: no startup_timeout_s parameter (ChatGPT review on PR #33)."""

    def __init__(self, julia_executable, solver_script, julia_threads=None, julia_project=None):
        pass


class _NewClient:
    def __init__(self, julia_executable, solver_script, startup_timeout_s=300.0):
        pass


@pytest.mark.parametrize("text", [None, "", "  "])
def test_startup_timeout_unset_passes_nothing(text):
    # Unset: every client keeps its own default, also an older one selected with PYTHONPATH.
    assert benchmark.worker_startup_options(_OldClient, text) == {}
    assert benchmark.worker_startup_options(_NewClient, text) == {}


def test_startup_timeout_set_is_passed_to_new_client():
    assert benchmark.worker_startup_options(_NewClient, "900") == {"startup_timeout_s": 900.0}


def test_startup_timeout_set_with_old_client_is_refused_clearly():
    with pytest.raises(SystemExit, match="no startup_timeout_s parameter"):
        benchmark.worker_startup_options(_OldClient, "900")


@pytest.mark.parametrize("text", ["1e300", "nan", "inf", "-inf", "0", "-5", "abc"])
def test_startup_timeout_invalid_values_are_refused(text):
    with pytest.raises(SystemExit, match="BEAT_WORKER_STARTUP_TIMEOUT_S"):
        benchmark.worker_startup_options(_NewClient, text)


def test_current_engine_worker_accepts_the_option():
    from beat_engine import EngineWorker

    assert benchmark.worker_startup_options(EngineWorker, "2") == {"startup_timeout_s": 2.0}


diag = load_script("mac_kit/step6_hmat_diag")


def test_warmup_memory_and_swap_are_recorded(tmp_path):
    # ChatGPT review on PR #33: the warm-up was not measured, so swap or an overrun there was invisible.
    with benchmark.PeakMemory(os.getpid()) as memory:
        pass
    assert set(memory.swap_mb) == {"start", "peak"}
    if Path("/proc/meminfo").exists():
        assert isinstance(memory.swap_mb["peak"], float)
    args = argparse.Namespace(
        label="test", backend="cpu", precision="float32", request=None, mesh="test.msh", threads="2", frequencies=[]
    )
    warm = {"before_mb": 10.0, "peak_mb": 20.0, "swap_mb": {"start": 0.0, "peak": 5.0}, "frequencies_hz": [2000.0]}
    out = tmp_path / "run.json"
    benchmark.write_run(
        out, args, "test", 0, 0, 1, 1, [], 1.0, 2.0, warmup_memory=warm, sweep_swap_mb={"start": 5.0, "peak": 6.0}
    )
    record = json.loads(out.read_text())
    assert record["warmup_memory"] == warm
    assert record["sweep_swap_mb"] == {"start": 5.0, "peak": 6.0}
    assert record["memory_mb"] == {"before_sweep": 1.0, "peak_sweep": 2.0}


def test_hmat_diag_says_not_measured_instead_of_zero(tmp_path, capsys):
    run = {
        "wall_s": 1.0,
        "memory_mb": {"before_sweep": None, "peak_sweep": None},
        "frequencies": [{"freq_hz": 20000.0, "coupled_bem_solver_diagnostics": {"build": {}}}],
    }
    path = tmp_path / "unmeasured.json"
    path.write_text(json.dumps(run))
    assert diag.main([str(path)]) == 0
    text = capsys.readouterr().out
    assert "not measured" in text and "peak 0 MB" not in text


class _FakeWorker:
    """In-process stand-in for EngineWorker: answers each request, fails on chosen submits."""

    fail_on = {}  # submit number (1 = warm-up) -> "failed" | "exit"

    def __init__(self, **kwargs):
        self._worker_info = {}
        self._process = SimpleNamespace(pid=os.getpid())
        self.calls = 0

    def ensure_started(self):
        pass

    def submit(self, path, status_callback=None):
        self.calls += 1
        mode = self.fail_on.get(self.calls)
        if mode == "exit":
            raise RuntimeError("worker exited with code 7: distinct stderr text")
        if mode == "failed":
            yield {"type": "failed", "error": "solver failed"}
            return
        for frequency in json.loads(Path(path).read_text())["frequencies_hz"]:
            yield {"type": "result", "result": benchmark_result(frequency)}
        yield {"type": "completed"}

    def terminate(self):
        pass


def _run_main(tmp_path, monkeypatch, fail_on, repeats=2):
    monkeypatch.setattr(benchmark, "EngineWorker", _FakeWorker)
    monkeypatch.setattr(_FakeWorker, "fail_on", fail_on)
    monkeypatch.delenv("BEAT_WORKER_STARTUP_TIMEOUT_S", raising=False)
    (tmp_path / "fixture.msh").write_text("")
    out = tmp_path / "run.json"
    argv = ["benchmark_worker.py", "--mesh", str(tmp_path / "fixture.msh"), "--backend", "cpu"]
    argv += ["--frequencies", "20000", "--repeats", str(repeats), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    return out


def _status(out):
    return json.loads(out.with_name(f"{out.stem}.status.json").read_text())


def test_warmup_and_finished_sweeps_survive_a_failed_sweep(tmp_path, monkeypatch):
    # ChatGPT review on PR #42: everything was written only after all sweeps.
    out = _run_main(tmp_path, monkeypatch, {3: "failed"})  # 1 warm-up, 2 sweep 1, 3 sweep 2
    with pytest.raises(SystemExit, match="FAILED"):
        benchmark.main()
    status = _status(out)
    assert status["state"] == "failed" and status["failed_phase"] == "sweep 2"
    assert status["completed_sweeps"] == [1]
    assert status["warmup_memory"]["frequencies_hz"] == [20000.0, 20000.0]
    first = json.loads((tmp_path / "run_r1.json").read_text())
    assert first["repeat_in_worker"] == 1 and first["warmup_memory"] == status["warmup_memory"]
    assert not (tmp_path / "run_r2.json").exists()
    assert not list(tmp_path.glob("*.partial"))


def test_warmup_is_kept_when_the_first_sweep_fails(tmp_path, monkeypatch):
    out = _run_main(tmp_path, monkeypatch, {2: "failed"}, repeats=1)
    with pytest.raises(SystemExit):
        benchmark.main()
    status = _status(out)
    assert status["state"] == "failed" and status["failed_phase"] == "sweep 1"
    assert status["completed_sweeps"] == [] and "peak_mb" in status["warmup_memory"]
    assert not out.exists()


def test_worker_error_is_not_replaced_by_the_memory_reader(tmp_path, monkeypatch):
    # The worker's own error stays the raised exception even if its process (and /proc entry) is gone.
    out = _run_main(tmp_path, monkeypatch, {3: "exit"})
    monkeypatch.setattr(benchmark.PeakMemory, "_reader", lambda self: _gone)
    with pytest.raises(RuntimeError, match="code 7: distinct stderr text"):
        benchmark.main()
    assert "code 7" in _status(out)["error"]


def _gone():
    raise FileNotFoundError("/proc/<pid>/status")


def test_memory_reader_treats_a_vanished_process_as_a_missing_sample(monkeypatch):
    monkeypatch.setattr(benchmark.PeakMemory, "_reader", lambda self: _gone)
    with benchmark.PeakMemory(os.getpid()) as memory:
        assert memory.current_mb() is None
    assert memory.peak_mb is None


def test_completed_run_writes_every_sweep_and_status(tmp_path, monkeypatch):
    out = _run_main(tmp_path, monkeypatch, {})
    benchmark.main()
    status = _status(out)
    assert status["state"] == "completed" and status["completed_sweeps"] == [1, 2]
    for repeat in (1, 2):
        record = json.loads((tmp_path / f"run_r{repeat}.json").read_text())
        assert record["repeat_in_worker"] == repeat and "sweep_swap_mb" in record


class _TeardownTimeout(_FakeWorker):
    def terminate(self):
        raise benchmark.subprocess.TimeoutExpired(["julia", "--worker"], 2.0)


def test_teardown_failure_after_finished_sweeps_is_recorded(tmp_path, monkeypatch):
    # ChatGPT review on PR #42: a teardown timeout left the status at "sweeping" without an error.
    out = _run_main(tmp_path, monkeypatch, {})
    monkeypatch.setattr(benchmark, "EngineWorker", _TeardownTimeout)
    with pytest.raises(benchmark.subprocess.TimeoutExpired):
        benchmark.main()
    status = _status(out)
    assert status["state"] == "failed" and status["failed_phase"] == "teardown"
    assert status["completed_sweeps"] == [1, 2] and status["teardown"] == "failed"
    assert "TimeoutExpired" in status["error"] and status["error"] == status["teardown_error"]
    assert (tmp_path / "run_r1.json").exists() and (tmp_path / "run_r2.json").exists()


def test_teardown_failure_after_a_sweep_failure_keeps_the_primary_error(tmp_path, monkeypatch):
    out = _run_main(tmp_path, monkeypatch, {3: "exit"})
    monkeypatch.setattr(benchmark, "EngineWorker", _TeardownTimeout)
    with pytest.raises(RuntimeError, match="code 7"):
        benchmark.main()
    status = _status(out)
    assert status["state"] == "failed" and status["failed_phase"] == "sweep 2"
    assert "code 7" in status["error"] and "TimeoutExpired" in status["teardown_error"]
    assert status["teardown"] == "failed" and status["completed_sweeps"] == [1]


def test_clean_teardown_is_recorded(tmp_path, monkeypatch):
    out = _run_main(tmp_path, monkeypatch, {})
    benchmark.main()
    assert _status(out)["teardown"] == "done"


class _MemlogWorker(_FakeWorker):
    """Answers like the H-matrix solver with BLAB_HMAT_MEMLOG=1: [hmat-mem] lines on the worker's stderr
    (handed to the status callback, as EngineWorker._collect_stderr does) and memlog records per row."""

    def submit(self, path, status_callback=None):
        self.calls += 1
        for frequency in json.loads(Path(path).read_text())["frequencies_hz"]:
            records = []
            for phase, fp in (("frequency_start", 100.0 * self.calls), ("precond_Z_factored", 100.0 * self.calls + 50)):
                records.append({"phase": phase, "t": 1.0, "footprint_mb": fp, "rss_mb": fp, "julia_live_mb": 1.0})
                if status_callback is not None:
                    status_callback(f"[hmat-mem] {phase} footprint={fp}MB rss={fp}MB julia_live=1.0MB")
                    status_callback("BEAT Engine status line that is not repeated")
            result = benchmark_result(frequency)
            result["diagnostics"] = {"coupled_bem_solver_diagnostics": {"solver": "hmatrix", "memlog": records}}
            yield {"type": "result", "result": result}
        yield {"type": "completed"}


def test_warmup_memlog_reaches_the_run_json_and_the_report(tmp_path, monkeypatch, capsys):
    # ChatGPT review on PR #49: the warm-up's [hmat-mem] lines stayed inside EngineWorker and its rows were
    # dropped, so kit 76 had no warm-up phases. Now: records in warmup_memory.solver_memlog, lines on stderr.
    out = _run_main(tmp_path, monkeypatch, {}, repeats=1)
    monkeypatch.setattr(benchmark, "EngineWorker", _MemlogWorker)
    benchmark.main()
    log = tmp_path / "worker.log"
    log.write_text(capsys.readouterr().err)
    lines = [x for x in log.read_text().splitlines() if x.startswith("[hmat-mem]")]
    assert len(lines) == 6  # 2 warm-up solves + 1 sweep solve, 2 phases each
    assert "not repeated" not in log.read_text()
    run = json.loads(out.read_text())
    warm = run["warmup_memory"]["solver_memlog"]
    assert [w["freq_hz"] for w in warm] == [20000.0, 20000.0]
    assert [r["footprint_mb"] for r in warm[0]["memlog"]] == [100.0, 150.0]
    assert _status(out)["warmup_memory"]["solver_memlog"] == warm
    import subprocess

    report = Path(__file__).resolve().parents[1] / "scripts" / "mac_kit" / "hmat_memlog_report.py"
    text = subprocess.run(
        [sys.executable, str(report), str(out), "--log", str(log)], capture_output=True, text=True, check=True
    ).stdout
    assert "6 [hmat-mem] lines" in text
    assert "warm-up solve 1, 20000.0 Hz" in text and "warm-up solve 2, 20000.0 Hz" in text
    assert "sweep 20000.0 Hz" in text and "largest recorded footprint: 250 MB" in text


def test_benchmark_worker_passes_a_status_callback_to_the_real_client():
    import inspect

    from beat_engine import EngineWorker

    assert "status_callback" in inspect.signature(EngineWorker.submit).parameters
