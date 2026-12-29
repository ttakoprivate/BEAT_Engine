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
    assert "4.100 dB at point 2" in line and "bme 4.100 dB, stock 0.000 dB" in line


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
