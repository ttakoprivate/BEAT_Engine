import array
import base64
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("step6_summary", ROOT / "scripts" / "mac_kit" / "step6_summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(values, shape):
    floats = array.array("d")
    for z in values:
        floats.extend((z.real, z.imag))
    return [base64.b64encode(floats.tobytes()).decode(), shape]


# Polar: 2 excitations x 4 points; current: 2 excitations (1-D, judged value by value).
POLAR = [1.0, 0.5j, 0.05, 0.001, 2.0, -1.0, 0.0, 0.3]
CURRENT = [0.2 + 0.1j, -0.4j]


def run(tmp, name, f, polar=POLAR, current=CURRENT, precision="float64", solver=None, peak=1000.0):
    diag = {} if solver is None else {"coupled_bem_solver": solver}
    record = {
        "precision": precision,
        "wall_s": 1.0,
        "memory_mb": {"before_sweep": 10.0, "peak_sweep": peak},
        "frequencies": [{"freq_hz": f, "requested_freq_hz": f, "diagnostics": diag}],
        "outputs": {
            f"polar_pressure:p1@0:{f!r}": pack(polar, [2, 4]),
            f"voice_coil_current:c1@0:{f!r}": pack(current, [2]),
        },
    }
    (tmp / f"{name}_{f:g}.json").write_text(json.dumps(record))


def full(tmp, freqs=(10000.0, 20000.0), **hmat):
    for f in freqs:
        run(tmp, "ref64", f, solver="dense", peak=10000.0)
        run(tmp, "dense32", f, precision="float32", solver="dense", peak=6000.0)
        run(tmp, "hmat", f, **{"solver": "hmatrix", "peak": 1800.0, **hmat})


def code(tmp, *extra):
    return load().main([str(tmp), *extra])


def test_identical_runs_accept_with_bound_and_zero_tolerance(tmp_path):
    full(tmp_path)
    assert code(tmp_path, "--complex-bound", "1e-3", "--zero-abs-tolerance", "polar_pressure=1e-6") == 0


def test_without_complex_bound_or_zero_tolerance_is_undecided(tmp_path):
    full(tmp_path)
    assert code(tmp_path, "--zero-abs-tolerance", "polar_pressure=1e-6") == 2
    assert code(tmp_path, "--complex-bound", "1e-3") == 2  # exact reference zero without tolerance


def test_phase_error_at_zero_db_fails_the_complex_bound(tmp_path):
    rotated = list(POLAR)
    rotated[0] = 1j  # 1 Pa against 1 Pa at 90 degrees: 0 dB level difference, complex error 141 %
    full(tmp_path, polar=rotated)
    assert code(tmp_path, "--complex-bound", "1e-2", "--zero-abs-tolerance", "polar_pressure=1e-6") == 1


def test_level_errors_main_band_and_nulls(tmp_path):
    loud = list(POLAR)
    loud[1] = 0.5j * 10 ** (0.2 / 20)  # within 20 dB of the curve maximum: 0.2 dB > 0.1 dB
    full(tmp_path, polar=loud)
    assert code(tmp_path, "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1e-6") == 1
    null = list(POLAR)
    null[3] = 0.001 * 10 ** (0.5 / 20)  # deep null (-60 dB): 0.5 dB is allowed there
    full(tmp_path, polar=null)
    assert code(tmp_path, "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1e-6") == 0


def test_one_dimensional_output_is_judged_value_by_value(tmp_path):
    current = [CURRENT[0], -0.4j * 10 ** (0.2 / 20)]  # the smaller excitation is its own maximum
    full(tmp_path, current=current)
    assert code(tmp_path, "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1e-6") == 1


def test_memory_ratio_against_the_smaller_dense_peak(tmp_path):
    full(tmp_path, peak=2200.0)  # 37 % of the Float32 dense peak, 22 % of the Float64 one
    assert code(tmp_path, "--complex-bound", "1e-3", "--zero-abs-tolerance", "polar_pressure=1e-6") == 1


def test_wrong_solver_precision_missing_run_or_frequency_fail(tmp_path):
    full(tmp_path, solver="dense")
    assert code(tmp_path, "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1") == 1
    for f in (10000.0, 20000.0):
        run(tmp_path, "hmat", f, solver="hmatrix", precision="float32", peak=1800.0)
    assert code(tmp_path, "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1") == 1
    (tmp_path / "hmat_20000.json").unlink()
    assert code(tmp_path, "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1") == 1


def test_only_ten_kilohertz_is_limited(tmp_path):
    full(tmp_path, freqs=(10000.0,))
    args = ("--frequencies", "10000", "--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1")
    assert code(tmp_path, *args) == 1


def test_missing_output_shape_change_and_non_finite_fail(tmp_path):
    full(tmp_path)
    path = tmp_path / "hmat_10000.json"
    record = json.loads(path.read_text())
    key = next(k for k in record["outputs"] if k.startswith("voice"))
    good = dict(record["outputs"])
    del record["outputs"][key]
    path.write_text(json.dumps(record))
    args = ("--complex-bound", "1", "--zero-abs-tolerance", "polar_pressure=1")
    assert code(tmp_path, *args) == 1
    record["outputs"] = dict(good)
    record["outputs"][key] = pack(CURRENT, [1, 2])
    path.write_text(json.dumps(record))
    assert code(tmp_path, *args) == 1
    record["outputs"][key] = pack([float("nan"), CURRENT[1]], [2])
    path.write_text(json.dumps(record))
    assert code(tmp_path, *args) == 1
