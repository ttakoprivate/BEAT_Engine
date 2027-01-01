import array
import base64
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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


METHOD = {"metric": "phys_footprint", "scope": "worker_process", "peak_kind": "sampled_within_sweep"}
REQUEST = {
    "excitation_port_ids": ["e1", "e2"],
    "outputs": [{"id": "p1", "quantity": "polar_pressure"}, {"id": "c1", "quantity": "voice_coil_current"}],
}


def run(
    tmp,
    name,
    f,
    polar=POLAR,
    current=CURRENT,
    precision="float64",
    solver=None,
    peak=1000.0,
    backend="cpu",
    commit="af4db57",
    current_shape=(2,),
    polar_shape=(2, 4),
    effective=None,
    extra=None,
):
    # effective: (bem_backend, precision) in the row diagnostics; default as requested, () omits them.
    effective = (backend, precision) if effective is None else effective
    diag = dict(zip(("bem_backend", "precision"), effective))
    if solver is not None:
        diag["coupled_bem_solver"] = solver
    record = {
        "commit": commit,
        "backend": backend,
        "precision": precision,
        "case": "/kit/results/x/h343_request.json",
        "wall_s": 1.0,
        "memory_mb": {"before_sweep": 10.0, "peak_sweep": peak},
        "memory_measurement": dict(METHOD),
        "frequencies": [{"freq_hz": f, "requested_freq_hz": f, "diagnostics": diag}],
        "outputs": {
            f"polar_pressure:p1@0:{f!r}": pack(polar, list(polar_shape)),
            f"voice_coil_current:c1@0:{f!r}": pack(current, list(current_shape)),
            **{f"{name}@0:{f!r}": pack(values, list(shape)) for name, (values, shape) in (extra or {}).items()},
        },
    }
    (tmp / f"{name}_{f:g}.json").write_text(json.dumps(record))
    return tmp / f"{name}_{f:g}.json"


def full(tmp, freqs=(10000.0, 20000.0), dense32=None, ref64=None, **hmat):
    for f in freqs:
        run(tmp, "ref64", f, **{"solver": "dense", "peak": 10000.0, **(ref64 or {})})
        run(
            tmp,
            "dense32",
            f,
            **{"precision": "float32", "solver": "dense", "peak": 6000.0, "backend": "metal", **(dense32 or {})},
        )
        run(tmp, "hmat", f, **{"solver": "hmatrix", "peak": 1800.0, **hmat})


def code(tmp, *extra, request=REQUEST):
    args = [str(tmp), *extra]
    if request is not None:
        (tmp / "request.json").write_text(json.dumps(request))
        args += ["--request", str(tmp / "request.json")]
    return load().main(args)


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


# Regression tests for the ChatGPT review of af4db57 (PR #33).
OK = ("--complex-bound", "1e-3", "--zero-abs-tolerance", "polar_pressure=1e-6")


def test_memory_needs_both_dense_peaks_and_one_method(tmp_path):
    full(tmp_path, dense32={"peak": None})  # 1800 / 10000 = 18 %, but the Float32 peak is missing
    assert code(tmp_path, *OK) == 2
    full(tmp_path, dense32={"peak": float("inf")})
    assert code(tmp_path, *OK) == 2
    full(tmp_path, dense32={"peak": None}, peak=4000.0)  # already 40 % of the available dense peak
    assert code(tmp_path, *OK) == 1
    full(tmp_path)
    path = tmp_path / "dense32_10000.json"
    record = json.loads(path.read_text())
    record["memory_measurement"]["metric"] = "resident_set"
    path.write_text(json.dumps(record))
    assert code(tmp_path, *OK) == 2


def test_all_three_runs_share_frequency_commit_case_backend_and_precision(tmp_path):
    full(tmp_path, dense32={"backend": "cpu", "precision": "float64", "solver": "hmatrix"})
    assert code(tmp_path, *OK) == 1
    full(tmp_path)
    run(
        tmp_path,
        "dense32",
        10000.0,
        precision="float32",
        solver="dense",
        peak=6000.0,
        backend="metal",
        commit="0000000",
    )
    assert code(tmp_path, *OK) == 1
    full(tmp_path)
    path = run(tmp_path, "dense32", 10000.0, precision="float32", solver="dense", peak=6000.0, backend="metal")
    record = json.loads(path.read_text())
    record["frequencies"][0]["requested_freq_hz"] = 123.0
    path.write_text(json.dumps(record))
    assert code(tmp_path, *OK) == 1
    full(tmp_path)
    assert code(tmp_path, *OK, "--commit", "af4db57") == 0
    assert code(tmp_path, *OK, "--commit", "1234567") == 1


def test_zero_points_or_missing_requested_output_never_accept(tmp_path):
    full(tmp_path, ref64={"polar": [], "polar_shape": (2, 0)}, polar=[], polar_shape=(2, 0))
    assert code(tmp_path, *OK) == 1
    full(tmp_path)
    for name in ("ref64", "hmat"):
        for f in (10000.0, 20000.0):
            path = tmp_path / f"{name}_{f:g}.json"
            record = json.loads(path.read_text())
            record["outputs"] = {k: v for k, v in record["outputs"].items() if not k.startswith("voice")}
            path.write_text(json.dumps(record))
    assert code(tmp_path, *OK) == 1
    full(tmp_path)
    assert code(tmp_path, *OK, request=None) == 2  # completeness not established without the request
    assert code(tmp_path, *OK, request={**REQUEST, "excitation_port_ids": ["e1", "e2", "e3"]}) == 1


def test_exceeded_complex_bound_wins_over_undecided_zero_point(tmp_path):
    rotated = list(POLAR)
    rotated[4] = 2j  # 0 dB, complex error 1.414; the same curve has an exact zero reference (index 6)
    full(tmp_path, polar=rotated)
    assert code(tmp_path, "--complex-bound", "1e-2") == 1
    assert code(tmp_path, "--complex-bound", "1e-2", "--zero-abs-tolerance", "polar_pressure=0") == 1


def test_coil_current_with_several_transducers(tmp_path):
    current = [0.2 + 0.1j, -0.4j, 0.3, 0.01j]  # [excitation, transducer]
    full(tmp_path, ref64={"current": current, "current_shape": (2, 2)}, current=current, current_shape=(2, 2))
    assert code(tmp_path, *OK) == 0
    louder = list(current)
    louder[2] = 0.3 * 10 ** (0.2 / 20)  # excitation 2, transducer 1: 0.2 dB within 20 dB of that curve
    full(tmp_path, ref64={"current": current, "current_shape": (2, 2)}, current=louder, current_shape=(2, 2))
    assert code(tmp_path, *OK) == 1


# The Mac kit scripts are POSIX shell for macOS; on Windows runners `bash` can be the WSL launcher
# without a distribution, so the runner tail is exercised on Linux and macOS only.
@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="POSIX bash for the Mac kit not available"
)
@pytest.mark.parametrize("failed, bound, expected", [(0, True, 0), (0, False, 2), (1, True, 1)])
def test_runner_passes_the_summary_exit_code(tmp_path, failed, bound, expected):
    full(tmp_path)
    (tmp_path / "h343_request.json").write_text(json.dumps(REQUEST))
    script = (ROOT / "scripts" / "mac_kit" / "73_step6_hmatrix_h343.sh").read_text(encoding="utf-8")
    tail = script[script.index('echo "--- összegzés') :]
    wt = tmp_path / "wt"
    (wt / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts" / "mac_kit", wt / "scripts" / "mac_kit")
    prelude = (
        f'git() {{ :; }}\nRES="{tmp_path}"; WT="{wt}"; B=/nonexistent; SHA=af4db57; FAILED={failed}\n'
        f'FREQS="10000 20000"; cd "$RES"\n'
    )
    env = {"PATH": "/usr/bin:/bin", "ZERO_ABS": "polar_pressure=1e-6"}
    if bound:
        env["COMPLEX_BOUND"] = "1e-3"
    done = subprocess.run(["bash", "-c", prelude + tail], env=env, capture_output=True, text=True)
    assert done.returncode == expected, done.stdout + done.stderr


# Regression tests for the ChatGPT review of 5a39c27 (PR #33).
def test_effective_backend_and_precision_come_from_the_row_diagnostics(tmp_path):
    full(tmp_path, dense32={"effective": ("cpu", "float64")})  # header metal/float32, ran cpu/float64
    assert code(tmp_path, *OK) == 1
    full(tmp_path, effective=("cpu", "float32"))  # H-matrix run effectively in Float32
    assert code(tmp_path, *OK) == 1
    for role in ("ref64", "hmat", "dense32"):
        full(tmp_path, **({"effective": ()} if role == "hmat" else {role: {"effective": ()}}))
        assert code(tmp_path, *OK) == 1, role  # missing evidence never accepts


POINTS = [[0.0, 0.0, 1.0], [0.0, 0.5, 1.0], [0.5, 0.0, 1.0]]
FIELD = [1.0, 0.5j, 0.2, -0.3, 0.1j, 0.8]  # 2 excitations x 3 points


def exterior(tmp, options, values, shape, ref_values=None, ref_shape=None, output_id="far"):
    name = f"exterior_pressure:{output_id}"
    ref = {name: (ref_values or values, ref_shape or shape)}
    full(tmp, ref64={"extra": ref}, extra={name: (values, shape)})
    return code(tmp, *OK, request=exterior_request(options, output_id))


def exterior_request(options, output_id="far"):
    return {
        **REQUEST,
        "frequencies_hz": [10000.0, 20000.0],
        "outputs": REQUEST["outputs"]
        + [{"id": output_id, "quantity": "exterior_pressure", "options": {"points_m": POINTS, **options}}],
    }


def test_exterior_pressure_checks_excitation_and_observation_axes(tmp_path):
    assert exterior(tmp_path, {}, FIELD, (2, 3)) == 0
    assert exterior(tmp_path, {}, FIELD[:2], (2, 1)) == 1  # three points requested, one returned
    assert exterior(tmp_path, {}, FIELD[:3], (1, 3)) == 1  # two excitations requested, one returned


def test_weighted_exterior_pressure_has_only_the_observation_axis(tmp_path):
    weights = {"excitation_weights": [{"real": 1.0}, {"real": 0.5}]}
    assert exterior(tmp_path, weights, [0.3, 0.3, 0.3], (3,)) == 0
    assert exterior(tmp_path, weights, [0.3, 0.3], (2,)) == 1
    # An empty selected row means per-excitation pressures [excitation, observation], as in the driver.
    assert exterior(tmp_path, {"excitation_weights": []}, [0.3, 0.3, 0.3], (3,)) == 1
    assert exterior(tmp_path, {"excitation_weights_sweep": [[], []]}, [0.3, 0.3, 0.3], (3,)) == 1
    assert exterior(tmp_path, {"excitation_weights_sweep": [[], []]}, FIELD, (2, 3)) == 0


def test_weight_sweep_shape_is_taken_per_frequency(tmp_path):
    name = "exterior_pressure:far"
    unweighted, weighted = {name: (FIELD, (2, 3))}, {name: ([0.3, 0.3, 0.3], (3,))}
    full(tmp_path, freqs=(10000.0,), ref64={"extra": unweighted}, extra=unweighted)
    full(tmp_path, freqs=(20000.0,), ref64={"extra": weighted}, extra=weighted)
    mixed = {"excitation_weights_sweep": [[], [{"real": 1.0}, {"real": 0.5}]]}
    assert code(tmp_path, *OK, request=exterior_request(mixed)) == 0
    swapped = {"excitation_weights_sweep": [[{"real": 1.0}, {"real": 0.5}], []]}
    assert code(tmp_path, *OK, request=exterior_request(swapped)) == 1
    no_freqs = {**exterior_request(mixed)}
    del no_freqs["frequencies_hz"]
    assert code(tmp_path, *OK, request=no_freqs) == 1  # sweep row cannot be told: never accepts


def test_weight_row_prefers_exact_frequency_and_refuses_ambiguous_rows(tmp_path):
    name = "exterior_pressure:far"
    weights = [{"real": 1.0}, {"real": 0.0}]
    near = {
        **exterior_request({"excitation_weights_sweep": [[], weights, []]}),
        "frequencies_hz": [10000.0, 20000.00001, 20000.0],
    }
    unweighted, weighted = {name: (FIELD, (2, 3))}, {name: ([0.3, 0.3, 0.3], (3,))}
    full(tmp_path, freqs=(10000.0, 20000.0), ref64={"extra": unweighted}, extra=unweighted)
    assert code(tmp_path, *OK, request=near) == 0  # 20000 Hz is the exact third position: [excitation, observation]
    full(tmp_path, freqs=(20000.0,), ref64={"extra": weighted}, extra=weighted)
    assert code(tmp_path, *OK, request=near) == 1  # the close neighbour's weighted row is not the driver's
    other = [{"real": 0.0}, {"real": 1.0}]
    repeated = {
        **exterior_request({"excitation_weights_sweep": [[], weights, other]}),
        "frequencies_hz": [10000.0, 20000.0, 20000.0],
    }
    assert code(tmp_path, *OK, request=repeated) == 1  # two different rows for 20000 Hz: never accepted


def test_output_id_containing_at_sign(tmp_path):
    assert exterior(tmp_path, {}, FIELD, (2, 3), output_id="probe@far") == 0
    worse = list(FIELD)
    worse[0] = 1.0 * 10 ** (0.2 / 20)
    assert exterior(tmp_path, {}, worse, (2, 3), ref_values=FIELD, output_id="probe@far") == 1


@pytest.mark.parametrize("tolerance", ["nan", "inf", "-1", "x", ""])
def test_zero_tolerance_must_be_finite_and_non_negative(tmp_path, tolerance):
    full(tmp_path)
    with pytest.raises(SystemExit) as error:
        code(tmp_path, "--complex-bound", "1e-3", "--zero-abs-tolerance", f"polar_pressure={tolerance}")
    assert error.value.code == 1  # usage error: NOT ACCEPTED, never 0 and never UNDECIDED (2)


def test_nan_zero_tolerance_cannot_accept_through_evaluate(tmp_path):
    full(tmp_path)
    report = load().evaluate(tmp_path, [10000.0, 20000.0], 1e-3, {"polar_pressure": float("nan")}, REQUEST)
    assert report["failures"]
