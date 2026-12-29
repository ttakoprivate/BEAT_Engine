import array
import base64
import importlib.util
import json
from pathlib import Path

import pytest


def load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "mac_kit" / "bme15k_check.py"
    spec = importlib.util.spec_from_file_location("bme15k_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load()
KEY = "exterior_pressure:polar_v@0:15000.0"
IDENT = {"unit": "Pa", "axes": ["excitation", "point"], "excitation_port_ids": ["p1", "p2"]}


def wire(values, shape):
    floats = array.array("d", (x for v in values for x in (complex(v).real, complex(v).imag)))
    return [base64.b64encode(floats.tobytes()).decode(), shape, IDENT]


def bench(values, backend="cpu", precision="float64", freq=15000.0):
    return {
        "backend": backend,
        "precision": precision,
        "frequencies": [{"requested_freq_hz": freq, "diagnostics": {"bem_backend": backend, "precision": precision}}],
        "outputs": {KEY: wire(values, [2, 3])},
    }


def neutral(values, ports=("p1", "p2")):
    return {
        "outputs": {
            "exterior_pressure:polar_v": {
                "values": [[complex(v).real, complex(v).imag] for v in values],
                "shape": [2, 3],
                "unit": "Pa",
                "axes": ["excitation", "point"],
                "excitation_port_ids": list(ports),
            }
        }
    }


REF = [10, 1, 0.01, 8, 2j, 0.02]


def run(tmp_path, capsys, ref, **cands):
    paths = []
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    for name, data in cands.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
        paths.append(f"{name}={tmp_path / f'{name}.json'}")
    code = check.main([str(tmp_path / "ref.json"), *paths])
    return code, capsys.readouterr().out


def test_identical_candidate_passes(tmp_path, capsys):
    code, out = run(tmp_path, capsys, bench(REF), same=bench(REF, "metal", "float32"))
    assert code == 0 and "same: PASS" in out


def test_deep_outlier_fails_and_names_the_point(tmp_path, capsys):
    bad = list(REF)
    bad[2] = 0.01 * 10 ** (4.1 / 20)  # 4.1 dB at a point 60 dB below the peak
    code, out = run(tmp_path, capsys, bench(REF), bme=neutral(bad))
    assert code == 3 and "bme: FAIL" in out
    assert "worst point 2 (-60.0 dB re peak)" in out and "4.100 dB" in out


def test_disagreement_names_the_deviating_side(tmp_path, capsys):
    bme = list(REF)
    bme[5] = 0.02 * 10 ** (4.1 / 20)
    code, out = run(tmp_path, capsys, bench(REF), bme=neutral(bme), stock=neutral(REF))
    assert code == 3
    line = next(x for x in out.splitlines() if "[p2] bme vs stock" in x)
    assert "4.100 dB at point 2" in line and "(4.100 dB), stock 2.000000e-02+0.000000e+00j (0.000 dB)" in line


def test_neutral_ports_are_paired_by_id(tmp_path, capsys):
    swapped = REF[3:] + REF[:3]
    code, out = run(tmp_path, capsys, bench(REF), stock=neutral(swapped, ports=("p2", "p1")))
    assert code == 0, out


@pytest.mark.parametrize(
    "ref, message",
    [
        (bench(REF, "metal", "float32"), "expected cpu:float64"),
        (bench(REF, freq=10000.0), "expected 15000 Hz"),
    ],
)
def test_reference_must_be_cpu_float64_at_the_frequency(tmp_path, capsys, ref, message):
    code, out = run(tmp_path, capsys, ref, c=bench(REF))
    assert code == 1 and message in out


def test_missing_or_mismatched_outputs_are_errors(tmp_path, capsys):
    other = neutral(REF)
    other["outputs"]["exterior_pressure:polar_h"] = other["outputs"].pop("exterior_pressure:polar_v")
    code, out = run(tmp_path, capsys, bench(REF), c=other)
    assert code == 1 and "differ from the reference" in out
    code, out = run(tmp_path, capsys, bench(REF), c=neutral(REF, ports=("p1", "p3")))
    assert code == 1 and "excitation ports" in out


# Review of #43 (ChatGPT, 29.12.2026), counterexamples as regressions.


def one_row(values, ports=("p1",), ident=True):
    entry = {"values": [[complex(v).real, complex(v).imag] for v in values], "shape": [1, len(values)]}
    if ident:
        entry.update({"unit": "Pa", "axes": ["excitation", "point"], "excitation_port_ids": list(ports)})
    return {"outputs": {"exterior_pressure:polar_v": entry}}


def bench_row(values, backend="cpu", precision="float64", rows=None):
    run = bench([0] * 6, backend, precision)
    floats = array.array("d", (x for v in values for x in (complex(v).real, complex(v).imag)))
    ident = dict(IDENT, excitation_port_ids=["p1"])
    run["outputs"][KEY] = [base64.b64encode(floats.tobytes()).decode(), [1, len(values)], ident]
    if rows is not None:
        run["frequencies"][0]["diagnostics"] = {"bem_backend": rows[0], "precision": rows[1]}
    return run


def test_error_at_an_exact_zero_reference_is_open_not_pass(tmp_path, capsys):
    code, out = run(tmp_path, capsys, bench_row([1, 0]), c=one_row([1, 100j]))
    assert code == 2 and "c: OPEN" in out
    assert "exact-zero reference: max |error| 1.000e+02 Pa at point 1" in out


def test_exact_zero_row_reproduced_exactly_passes(tmp_path, capsys):
    code, out = run(tmp_path, capsys, bench_row([0, 0]), c=one_row([0, 0]))
    assert code == 0 and "c: PASS" in out


def test_control_solved_on_another_path_is_unsuitable(tmp_path, capsys):
    (tmp_path / "ref.json").write_text(json.dumps(bench_row([1, 2])))
    (tmp_path / "mf.json").write_text(json.dumps(bench_row([1, 2], "metal", "float32", rows=("cpu", "float64"))))
    code = check.main([str(tmp_path / "ref.json"), f"mf={tmp_path / 'mf.json'}", "--role", "mf=metal:float32"])
    out = capsys.readouterr().out
    assert code == 1 and "unsuitable for its role" in out


def test_candidates_with_and_without_identity_are_paired_by_row(tmp_path, capsys):
    ctrl = bench_row([1, 2], "metal", "float32")
    code, out = run(tmp_path, capsys, bench_row([1, 2]), ctrl=ctrl, bare=one_row([1, 2], ident=False))
    assert code == 0, out
    assert "[p1 / #1, unverified] ctrl vs bare: 0.000 dB" in out


def test_one_sided_zero_is_the_disagreement_point(tmp_path, capsys):
    code, out = run(tmp_path, capsys, bench_row([1, 1]), bme=one_row([1, 0]), stock=one_row([1, 1]))
    assert code == 3
    line = next(x for x in out.splitlines() if "bme vs stock" in x)
    assert "inf dB at point 1" in line and "bme 0.000000e+00+0.000000e+00j (inf dB)" in line
    assert "stock 1.000000e+00+0.000000e+00j (0.000 dB)" in line


def test_kit_warms_up_only_at_the_measured_frequency():
    kit = (Path(__file__).resolve().parents[1] / "scripts" / "mac_kit" / "76_bme15k_float64_h343.sh").read_text()
    assert '--frequencies "$FREQ" --warmup-frequencies "$FREQ"' in kit
    assert "--role memory-fork-f32=metal:float32" in kit
