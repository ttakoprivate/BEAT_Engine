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
            "warmup": "none",  # comparable warm-up (see test_cli_compares_only_equal_warmup_conditions)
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
        "warmup": "none",  # so the exit below comes from the invalid repeat, not the warm-up check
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
            "warmup": "none",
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


def test_warmup_frequencies_default_requested_and_skipped():
    sweep = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert benchmark.warmup_frequencies(sweep) == [200.0, 400.0]
    assert benchmark.warmup_frequencies([10000.0]) == [10000.0, 10000.0]
    assert benchmark.warmup_frequencies([10000.0], [1000.0]) == [1000.0]
    assert benchmark.warmup_frequencies([10000.0], []) == []


def test_pointwise_reports_each_excitation_and_exact_zero_references():
    reference = run([1, 0, 2, 4j], [2, 2])
    candidate = run([1.1, 0.5, 2, 4j * 1.01], [2, 2])
    labels, rows, verified = compare.pointwise(candidate, reference)["pressure@100.000"]
    assert labels == ["#1", "#2"] and not verified  # no identities stored: positional, unverified
    assert rows[0] == (pytest.approx(0.1), pytest.approx(0.5))
    assert rows[1] == (pytest.approx(0.01), 0.0)
    assert compare.pointwise(run([1j]), run([1]))["pressure@100.000"][1] == [(pytest.approx(math.sqrt(2)), 0.0)]
    with pytest.raises(ValueError, match="shape"):
        compare.pointwise(run([1, 0, 2, 4j], [4, 1]), reference)


def coil_result(ports, values, unit="A", axes=("excitation", "transducer")):
    return {
        "freq_hz": 2000.0,
        "excitation_port_ids": list(ports),
        "quantities": [
            {
                "id": "coil",
                "quantity": "voice_coil_current",
                "unit": unit,
                "axes": list(axes),
                "values": {"dtype": "complex128", "shape": [len(values), 1], "content_base64": wire(values)[0]},
            }
        ],
    }


def outputs(result):
    return {"outputs": benchmark.outputs_of(result)}


def test_pointwise_matches_excitations_by_port_id():
    # Review of #30: same values in swapped port order must not compare as identical.
    reference = outputs(coil_result(["L", "R"], [1, 2]))
    candidate = outputs(coil_result(["R", "L"], [1, 2]))
    ((labels, rows, verified),) = compare.pointwise(candidate, reference).values()
    assert labels == ["L", "R"] and verified
    assert rows[0][0] == pytest.approx(1.0)  # L: candidate 2 A against 1 A
    assert rows[1][0] == pytest.approx(0.5)  # R: candidate 1 A against 2 A
    relative = compare.accuracy(candidate, reference)["voice_coil_current:coil"][0]
    assert relative > 0.5  # L2 pairs by port id as well
    same = compare.pointwise(outputs(coil_result(["L", "R"], [1, 2])), reference)
    assert [r[0] for r in next(iter(same.values()))[1]] == [0.0, 0.0]


@pytest.mark.parametrize(
    "candidate, message",
    [
        (coil_result(["L", "X"], [1, 2]), "excitation ports"),
        (coil_result(["L", "R"], [1, 2], unit="mA"), "unit"),
        (coil_result(["L", "R"], [1, 2], axes=("transducer", "excitation")), "axes"),
    ],
)
def test_pointwise_rejects_other_ports_units_or_axes(candidate, message):
    reference = outputs(coil_result(["L", "R"], [1, 2]))
    with pytest.raises(ValueError, match=message):
        compare.pointwise(outputs(candidate), reference)
    with pytest.raises(ValueError, match=message):
        compare.accuracy(outputs(candidate), reference)


def test_pointwise_labels_outputs_without_an_excitation_axis():
    result = coil_result(["L"], [1, 2], axes=("observation", "transducer"))
    labels, _, verified = next(iter(compare.pointwise(outputs(result), outputs(result)).values()))
    assert labels == ["observation#1", "observation#2"] and verified


matrix = load_script("benchmark_matrix")
porous_requests = load_script("porous_benchmark_requests")


def test_matrix_interleaves_rounds_and_compares_in_config_order(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(matrix.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    other = tmp_path / "main" / "src"
    argv = ["matrix", "--backend", "cuda", "--runs", "2", "--out-dir", str(tmp_path / "runs")]
    argv += ["--config", f"main=req.json@{other}", "--config", "JCA limp=req.json"]
    monkeypatch.setattr(sys, "argv", argv)
    matrix.main()
    runs, (compare_command, _) = calls[:-1], calls[-1]
    outs = [Path(command[command.index("--out") + 1]).name for command, _ in runs]
    assert outs == ["main_r1.json", "JCA_limp_r1.json", "main_r2.json", "JCA_limp_r2.json"]
    assert all(command[command.index("--backend") + 1] == "cuda" for command, _ in runs)
    assert all(Path(command[command.index("--out") + 1]).is_absolute() for command, _ in runs)
    assert runs[0][1]["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(other.resolve())
    assert runs[1][1]["env"].get("PYTHONPATH") == os.environ.get("PYTHONPATH")
    stages = [compare_command[i + 1] for i, arg in enumerate(compare_command) if arg == "--stage"]
    assert [stage.split("=")[0] for stage in stages] == ["main", "JCA limp"]
    assert stages[1].endswith("JCA_limp_r*.json")


def test_matrix_config_keeps_windows_drive_letters():
    label, request, source = matrix.parse_config(r"main=C:\runs\sawmod.json@C:\src\BEAT_main\src")
    assert label == "main"
    assert str(request).endswith(r"C:\runs\sawmod.json") or request.name == "sawmod.json"
    assert str(source).endswith("src")


def test_porous_variants_change_only_the_body_material(tmp_path, monkeypatch):
    regions = [
        {"id": "region:chamber", "kind": "bounded_air", "loss_model": {"bulk_loss_factor": 0.02}},
        {"id": "region:port", "kind": "bounded_air", "loss_model": {"bulk_loss_factor": 0.01}},
    ]
    request = {"compiled_system": {"regions": regions}, "solver_options": {"precision": "float32"}}
    (tmp_path / "box.json").write_text(json.dumps(request))
    argv = ["porous", str(tmp_path / "box.json"), "--body", "region:chamber", "--out-dir", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    porous_requests.main()
    loss = {}
    for name in ("air", "jca", "jcal", "limp"):
        variant = json.loads((tmp_path / "out" / f"box_{name}.json").read_text())
        assert variant["solver_options"] == {"precision": "float32", "phasor_convention": "exp(+i omega t)"}
        chamber, port = variant["compiled_system"]["regions"]
        assert port == regions[1]
        loss[name] = chamber["loss_model"]
    assert loss["air"] == {"bulk_loss_factor": 0.02}
    assert (loss["jca"]["model"], loss["jca"]["frame"], loss["jca"]["porosity"]) == ("jca", "rigid", 0.98)
    assert loss["jcal"]["static_thermal_permeability_m2"] == 2e-9 and loss["jcal"]["model"] == "jcal"
    assert loss["limp"]["frame"] == "limp" and loss["limp"]["frame_density_kg_per_m3"] == 30.0


def test_benchmark_records_result_arrival_and_cold_sweep(tmp_path):
    args = argparse.Namespace(
        label="cold",
        backend="cpu",
        precision="float32",
        request=None,
        mesh="test.msh",
        threads="2",
        frequencies=[100.0, 200.0],
        warmup="none",
    )
    rows = [{**benchmark_result(100.0), "_arrival_s": 1.5}, {**benchmark_result(200.0), "_arrival_s": 2.0}]
    out = tmp_path / "run.json"
    benchmark.write_run(out, args, "test", 0.5, None, 1, 2.0, rows, None, None)
    record = json.loads(out.read_text())
    assert record["warmup"] == "none" and record["warmup_s"] is None
    assert [row["arrival_s"] for row in record["frequencies"]] == [1.5, 2.0]
    assert len(record["outputs"]) == 4


def test_cli_refuses_mixed_warmup_unless_allowed(tmp_path, monkeypatch, capsys):
    base = {
        **run([1]),
        "wall_s": 1.0,
        "commit": "test",
        "backend": "cpu",
        "memory_mb": {"before_sweep": None, "peak_sweep": None},
        "frequencies": [],
    }
    (tmp_path / "warm.json").write_text(json.dumps(base))  # legacy record: warmed
    (tmp_path / "cold.json").write_text(json.dumps({**base, "warmup": "none"}))
    argv = ["compare", "--stage", f"warm={tmp_path / 'warm.json'}", "--stage", f"cold={tmp_path / 'cold.json'}"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        compare.main()
    assert exc.value.code == 2
    assert "--allow-mixed-warmup" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [*argv, "--allow-mixed-warmup"])
    compare.main()
    assert "warm -> cold" in capsys.readouterr().out


@pytest.mark.parametrize(
    "first, second, refused",
    [
        # Review of PR #38: a pre-0.15 fork cold run stored only warmup_s 0.0.
        ({"warmup_s": 0.0}, {"warmup": "two", "warmup_s": 2.0, "warmup_frequencies": [250.0, 750.0]}, True),
        ({"warmup_s": 0.0}, {"warmup": "none", "warmup_s": None, "warmup_frequencies": []}, False),
        (
            {"warmup": "custom", "warmup_s": 1.0, "warmup_frequencies": [100.0]},
            {"warmup": "custom", "warmup_s": 9.0, "warmup_frequencies": [20000.0]},
            True,
        ),
        # Review of PR #38 (2nd): two legacy warmed runs may have used any warm-up list.
        ({"warmup_s": 2.0}, {"warmup_s": 2.5}, True),
        # sweep 1 against a later sweep of the same cold worker; later sweeps compare with each other
        ({"warmup": "none", "repeat_in_worker": 1}, {"warmup": "none", "repeat_in_worker": 2}, True),
        ({"warmup": "none", "repeat_in_worker": 2}, {"warmup": "none", "repeat_in_worker": 3}, False),
        ({"warmup_s": 2.0}, {"warmup": "two", "warmup_s": 2.0, "warmup_frequencies": [250.0, 750.0]}, True),
    ],
)
def test_cli_compares_only_equal_warmup_conditions(tmp_path, monkeypatch, capsys, first, second, refused):
    base = {
        **run([1]),
        "wall_s": 1.0,
        "commit": "test",
        "backend": "cpu",
        "memory_mb": {"before_sweep": None, "peak_sweep": None},
        "frequencies": [],
    }
    (tmp_path / "a.json").write_text(json.dumps({**base, **first}))
    (tmp_path / "b.json").write_text(json.dumps({**base, **second}))
    argv = ["compare", "--stage", f"A={tmp_path / 'a.json'}", "--stage", f"B={tmp_path / 'b.json'}"]
    monkeypatch.setattr(sys, "argv", argv)
    if refused:
        with pytest.raises(SystemExit) as exc:
            compare.main()
        assert exc.value.code == 2 and "--allow-mixed-warmup" in capsys.readouterr().err
        monkeypatch.setattr(sys, "argv", [*argv, "--allow-mixed-warmup"])
    compare.main()
    assert "A -> B" in capsys.readouterr().out


def test_benchmark_records_the_ordered_warmup_list(tmp_path):
    args = argparse.Namespace(
        label="custom",
        backend="cpu",
        precision="float32",
        request=None,
        mesh="test.msh",
        threads="2",
        frequencies=[100.0],
        warmup="custom",
        warmup_used=[20000.0, 100.0],
    )
    out = tmp_path / "run.json"
    benchmark.write_run(out, args, "test", 0.5, 3.0, 1, 2.0, [benchmark_result(100.0)], None, None)
    record = json.loads(out.read_text())
    assert record["warmup"] == "custom" and record["warmup_frequencies"] == [20000.0, 100.0]
    assert compare.warmup_condition(record) == ("custom", (20000.0, 100.0), True)


def weighted_request(tmp_path):
    request = {
        "frequencies_hz": [10000.0, 20000.0],
        "outputs": [
            {"id": "polar", "quantity": "exterior_pressure", "options": {"excitation_weights_sweep": [[1], [-1]]}},
            {"id": "plain", "quantity": "exterior_pressure", "options": {"excitation_weights": [1]}},
        ],
    }
    path = tmp_path / "req.json"
    path.write_text(json.dumps(request))
    return path


@pytest.mark.parametrize(
    "frequencies, rows",
    [([20000.0], [[-1]]), ([20000.0, 20000.0], [[-1], [-1]]), ([20000.0, 10000.0], [[-1], [1]])],
)
def test_system_request_selects_the_sweep_weights_of_each_frequency(tmp_path, frequencies, rows):
    # Review of PR #38 (Mac kit 75): replacing only frequencies_hz kept both weight rows.
    request = benchmark.system_request(weighted_request(tmp_path), "cpu", "float64", frequencies)
    assert request["frequencies_hz"] == frequencies
    assert request["outputs"][0]["options"]["excitation_weights_sweep"] == rows
    assert request["outputs"][1]["options"] == {"excitation_weights": [1]}
    assert request["solver_options"] == {"bem_backend": "cpu", "precision": "float64"}


def test_system_request_refuses_a_frequency_without_sweep_weights(tmp_path):
    with pytest.raises(ValueError, match="not in the request's own sweep"):
        benchmark.system_request(weighted_request(tmp_path), "cpu", "float64", [15000.0])


def neighbour_request(tmp_path, frequencies):
    request = {
        "frequencies_hz": frequencies,
        "outputs": [
            {"id": "polar", "quantity": "exterior_pressure", "options": {"excitation_weights_sweep": [[1], [-1]]}}
        ],
    }
    path = tmp_path / "near.json"
    path.write_text(json.dumps(request))
    return path


def test_system_request_matches_exactly_before_tolerance(tmp_path):
    # Review of PR #38 (2nd round): 20000 Hz took the row of 19999.99 Hz.
    path = neighbour_request(tmp_path, [19999.99, 20000.0])
    rows = benchmark.system_request(path, "cpu", "float32", [20000.0])["outputs"][0]["options"]
    assert rows["excitation_weights_sweep"] == [[-1]]
    with pytest.raises(ValueError, match="different excitation weights"):
        benchmark.system_request(path, "cpu", "float32", [19999.995])  # both within Float32 rounding


def test_system_request_keeps_positions_of_the_unchanged_sweep(tmp_path):
    path = neighbour_request(tmp_path, [20000.0, 20000.0])
    request = benchmark.system_request(path, "cpu", "float32", [20000.0, 20000.0])
    assert request["outputs"][0]["options"]["excitation_weights_sweep"] == [[1], [-1]]
    with pytest.raises(ValueError, match="different excitation weights"):
        benchmark.system_request(path, "cpu", "float32", [20000.0])


def test_default_warmup_takes_the_weight_rows_of_its_sweep_slots(tmp_path, monkeypatch):
    # Review of PR #38 (3rd round): a full sweep that repeats a frequency failed in the warm-up.
    sweep = [10000.0, 20000.0, 20000.0, 30000.0]
    request = {
        "frequencies_hz": sweep,
        "outputs": [
            {
                "id": "polar",
                "quantity": "exterior_pressure",
                "options": {"excitation_weights_sweep": [[1], [2], [3], [4]]},
            }
        ],
    }
    (tmp_path / "req.json").write_text(json.dumps(request))
    submitted = []

    class StubWorker:
        def __init__(self, **kwargs):
            self._process = SimpleNamespace(pid=0)
            self._worker_info = {}

        def ensure_started(self):
            pass

        def submit(self, path):
            submitted.append(json.loads(Path(path).read_text()))
            raise SystemExit("stop after the first request")

        def terminate(self):
            pass

    monkeypatch.setattr(benchmark, "EngineWorker", StubWorker)
    monkeypatch.setattr(
        benchmark, "engine_paths", lambda backend: SimpleNamespace(root=str(tmp_path), system_solver="s", project="p")
    )
    argv = ["bench", "--request", str(tmp_path / "req.json"), "--backend", "cpu", "--out", str(tmp_path / "run.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--frequencies", *map(str, sweep)])
    with pytest.raises(SystemExit, match="stop after the first request"):
        benchmark.main()
    (warmup,) = submitted
    assert warmup["frequencies_hz"] == [20000.0, 30000.0]  # slots 1 and 3
    assert warmup["outputs"][0]["options"]["excitation_weights_sweep"] == [[2], [4]]


class _FakeWorker:
    """In-process stand-in for EngineWorker that answers each request from its own file."""

    terminate_error = None
    seen_paths = []

    def __init__(self, **kwargs):
        self._process = SimpleNamespace(pid=os.getpid())
        self._worker_info = {}

    def ensure_started(self):
        pass

    def submit(self, path):
        # The real worker reads the file from the solver directory: a relative path would fail.
        _FakeWorker.seen_paths.append(path)
        request = json.loads(Path(path).read_text())
        for frequency in request["frequencies_hz"]:
            yield {"type": "result", "result": benchmark_result(frequency)}

    def terminate(self):
        if _FakeWorker.terminate_error is not None:
            raise _FakeWorker.terminate_error


def _run_benchmark_main(monkeypatch, out, repeats):
    monkeypatch.setattr(benchmark, "EngineWorker", _FakeWorker)
    monkeypatch.setattr(
        benchmark, "engine_paths", lambda backend: SimpleNamespace(root=".", source_solver=Path("s.jl"), project="p")
    )
    monkeypatch.setattr(benchmark.PeakMemory, "_reader", lambda self: lambda: None)
    argv = ["benchmark_worker.py", "--mesh", "probe.msh", "--backend", "cpu", "--frequencies", "2000", "3000"]
    argv += ["--repeats", str(repeats), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    benchmark.main()


def test_relative_out_is_sent_to_the_worker_as_an_absolute_path(tmp_path, monkeypatch):
    # PR #30 review: the worker starts in the solver directory, so request paths must be absolute.
    monkeypatch.chdir(tmp_path)
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []
    _run_benchmark_main(monkeypatch, Path("rel") / "run.json", repeats=2)
    assert _FakeWorker.seen_paths and all(Path(p).is_absolute() for p in _FakeWorker.seen_paths)
    assert sorted(p.name for p in (tmp_path / "rel").glob("*.json")) == ["run_r1.json", "run_r2.json"]


def test_finished_sweeps_survive_a_teardown_timeout(tmp_path, monkeypatch):
    # PR #30 review: a second wait timeout after kill() used to lose every finished sweep.
    _FakeWorker.terminate_error = benchmark.subprocess.TimeoutExpired("julia", 2.0)
    _FakeWorker.seen_paths = []
    try:
        with pytest.raises(benchmark.subprocess.TimeoutExpired):
            _run_benchmark_main(monkeypatch, tmp_path / "run.json", repeats=2)
    finally:
        _FakeWorker.terminate_error = None
    for repeat in (1, 2):
        record = json.loads((tmp_path / f"run_r{repeat}.json").read_text())
        assert record["repeat_in_worker"] == repeat and len(record["frequencies"]) == 2
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("repeats", [1, 2])
def test_used_output_set_is_refused_before_any_sweep(tmp_path, monkeypatch, repeats):
    # PR #41 review: a failed rerun under the same --out overwrote r1 but kept the old r2.
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []
    out = tmp_path / "run.json"
    _run_benchmark_main(monkeypatch, out, repeats=repeats)
    before = {p.name: p.read_text() for p in tmp_path.glob("*.json")}
    _FakeWorker.seen_paths = []
    with pytest.raises(SystemExit, match="already exists"):
        _run_benchmark_main(monkeypatch, out, repeats=repeats)
    assert _FakeWorker.seen_paths == []
    assert {p.name: p.read_text() for p in tmp_path.glob("*.json")} == before


def test_concurrent_run_with_the_same_out_is_refused(tmp_path, monkeypatch):
    # PR #41 review: two runs started together with one --out could interleave their sweeps. The
    # request directory is reserved atomically; the losing run stops before its first submit.
    import subprocess
    import textwrap

    out = tmp_path / "run.json"
    barrier = tmp_path / "go"
    script = textwrap.dedent(
        f"""
        import sys, time, json, os
        from pathlib import Path
        from types import SimpleNamespace
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        import pytest
        import test_benchmark_tools as t
        mp = pytest.MonkeyPatch()
        def ensure_started(self):
            # Both runs past their reservation before either submits (or 3 s if one stopped).
            Path({str(tmp_path)!r}, f"started_{{os.getpid()}}").write_text("")
            deadline = time.monotonic() + 3.0
            while len(list(Path({str(tmp_path)!r}).glob("started_*"))) < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
        t._FakeWorker.ensure_started = ensure_started
        while not Path({str(barrier)!r}).exists():
            time.sleep(0.005)
        try:
            t._run_benchmark_main(mp, Path({str(out)!r}), repeats=2)
        except SystemExit as exit:
            print("REFUSED", exit)
            sys.exit(3)
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    processes = [
        subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, text=True) for _ in range(2)
    ]
    barrier.write_text("")
    codes = sorted(process.wait(timeout=60) for process in processes)
    assert codes == [0, 3]
    records = [json.loads((tmp_path / f"run_r{i}.json").read_text()) for i in (1, 2)]
    assert [r["repeat_in_worker"] for r in records] == [1, 2]


def test_existing_request_directory_refuses_before_any_sweep(tmp_path, monkeypatch):
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []
    (tmp_path / "run.requests").mkdir()
    with pytest.raises(SystemExit, match="another run uses this --out"):
        _run_benchmark_main(monkeypatch, tmp_path / "run.json", repeats=2)
    assert _FakeWorker.seen_paths == [] and not list(tmp_path.glob("*.json"))


def test_overlapping_result_names_of_different_outs_are_refused(tmp_path, monkeypatch):
    # PR #38 review: B (--out run_r1.json) is between its reservation and its first submit when A
    # (--out run.json --repeats 2) starts; A would write run_r1.json, which B then overwrote.
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []
    refused = []

    def start_a_inside_b(self):
        if refused:  # A itself
            return
        refused.append("pending")
        with pytest.raises(SystemExit, match="already exists"):
            _run_benchmark_main(monkeypatch, tmp_path / "run.json", repeats=2)
        refused[0] = "refused"
        assert not (tmp_path / "run_r2.json").exists() and not (tmp_path / "run.requests").exists()

    monkeypatch.setattr(_FakeWorker, "ensure_started", start_a_inside_b)
    _run_benchmark_main(monkeypatch, tmp_path / "run_r1.json", repeats=1)  # B
    assert refused == ["refused"]
    record = json.loads((tmp_path / "run_r1.json").read_text())
    assert record["repeat_in_worker"] == 1 and sorted(p.name for p in tmp_path.glob("*.json")) == ["run_r1.json"]


def test_failed_run_releases_its_unwritten_reservations(tmp_path, monkeypatch):
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []

    def fail(self, path):
        raise RuntimeError("worker died")
        yield

    monkeypatch.setattr(_FakeWorker, "submit", fail)
    with pytest.raises(RuntimeError, match="worker died"):
        _run_benchmark_main(monkeypatch, tmp_path / "run.json", repeats=2)
    assert not list(tmp_path.glob("run_r*.json"))


def test_reserve_outputs_is_exclusive_and_cleans_up(tmp_path):
    # The race the exists() pre-check cannot close: the second reservation of a name fails.
    scratch = tmp_path / "run.requests"
    scratch.mkdir()
    (tmp_path / "run_r2.json").write_text("")  # reserved meanwhile by another run
    with pytest.raises(SystemExit, match="reserved by another run"):
        benchmark.reserve_outputs([tmp_path / "run_r1.json", tmp_path / "run_r2.json"], scratch)
    assert not (tmp_path / "run_r1.json").exists() and not scratch.exists()
    assert (tmp_path / "run_r2.json").exists()  # the other run's reservation is left alone


def test_finished_result_named_like_the_temporary_file_survives(tmp_path, monkeypatch):
    # PR #46 review 1: B's finished --out run.json.partial was A's temporary file, then moved away.
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []
    _run_benchmark_main(monkeypatch, tmp_path / "run.json.partial", repeats=1)  # B
    finished_b = (tmp_path / "run.json.partial").read_text()
    _run_benchmark_main(monkeypatch, tmp_path / "run.json", repeats=1)  # A
    assert (tmp_path / "run.json.partial").read_text() == finished_b
    assert json.loads((tmp_path / "run.json").read_text())["outputs"]
    assert not list(tmp_path.glob(".run.json.*.partial"))


def test_request_file_of_another_run_is_not_replaced(tmp_path, monkeypatch):
    # PR #46 review 2: B finished --out run.requests/sweep_1.json while A (--out run.json) was
    # reserved but before its first submit; A then overwrote it with a request.
    _FakeWorker.terminate_error, _FakeWorker.seen_paths = None, []
    finished = {}

    def b_finishes_inside_a(self):
        if finished:
            return
        finished["b"] = True
        _run_benchmark_main(monkeypatch, tmp_path / "run.requests" / "sweep_1.json", repeats=1)
        finished["content"] = (tmp_path / "run.requests" / "sweep_1.json").read_text()

    monkeypatch.setattr(_FakeWorker, "ensure_started", b_finishes_inside_a)
    monkeypatch.setattr(benchmark, "warmup_frequencies", lambda freqs, requested=None: [])
    with pytest.raises(SystemExit, match="belongs to another run"):
        _run_benchmark_main(monkeypatch, tmp_path / "run.json", repeats=1)  # A
    assert (tmp_path / "run.requests" / "sweep_1.json").read_text() == finished["content"]
    assert "outputs" in json.loads(finished["content"])
    assert not (tmp_path / "run.json").exists()


def test_failed_reservation_takes_back_its_placeholders(tmp_path, monkeypatch):
    # PR #46 review 3: an OSError other than FileExistsError (here ENOSPC) left them behind.
    import errno

    real_open, calls = os.open, []

    def open_once_then_full(path, flags, *args):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(path, flags, *args)

    scratch = tmp_path / "run.requests"
    scratch.mkdir()
    monkeypatch.setattr(benchmark.os, "open", open_once_then_full)
    with pytest.raises(OSError, match="No space"):
        benchmark.reserve_outputs([tmp_path / "run_r1.json", tmp_path / "run_r2.json"], scratch)
    assert not (tmp_path / "run_r1.json").exists() and not scratch.exists()
