"""scripts/mac_kit/u015_check.py: the PR #38 Mac acceptance must not pass without a measured point."""

import array
import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mac_kit" / "u015_check.py"
spec = importlib.util.spec_from_file_location("u015_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def wire(values, shape, ports=None):
    floats = array.array("d", (p for v in values for p in (complex(v).real, complex(v).imag)))
    entry = [base64.b64encode(floats.tobytes()).decode(), shape]
    if ports is not None:
        entry.append({"axes": ["excitation", "observation"], "unit": "Pa", "excitation_port_ids": ports})
    return entry


def verdict(tmp_path, monkeypatch, capsys, ref, cand, request=None):
    (tmp_path / "ref.json").write_text(json.dumps({"outputs": ref}))
    (tmp_path / "cand.json").write_text(json.dumps({"outputs": cand}))
    argv = ["u015_check", str(tmp_path / "ref.json"), str(tmp_path / "cand.json")]
    if request is not None:
        (tmp_path / "req.json").write_text(json.dumps(request))
        argv += ["--request", str(tmp_path / "req.json")]
    monkeypatch.setattr(sys, "argv", argv)
    return check.main(), capsys.readouterr().out


KEY = "exterior_pressure:polar@0:20000.0"


def test_empty_outputs_and_empty_rows_fail(tmp_path, monkeypatch, capsys):
    assert verdict(tmp_path, monkeypatch, capsys, {}, {})[0] == 1
    empty = {KEY: ["", [1, 0]]}
    code, out = verdict(tmp_path, monkeypatch, capsys, empty, empty)
    assert code == 1 and "no nonzero reference point" in out


def test_requested_output_missing_from_both_runs_fails(tmp_path, monkeypatch, capsys):
    runs = {KEY: wire([1, 2], [1, 2], ["L"])}
    request = {
        "excitation_port_ids": ["L"],
        "outputs": [{"id": "polar", "quantity": "exterior_pressure"}, {"id": "near", "quantity": "exterior_pressure"}],
    }
    code, out = verdict(tmp_path, monkeypatch, capsys, runs, runs, request)
    assert code == 1 and "exterior_pressure:near" in out
    request["outputs"].pop()
    assert verdict(tmp_path, monkeypatch, capsys, runs, runs, request)[0] == 0


def test_reports_each_excitation_and_zero_reference_errors(tmp_path, monkeypatch, capsys):
    ref = {KEY: wire([1, 0, 2, 4], [2, 2], ["L", "R"])}
    cand = {KEY: wire([1, 1e-3, 2, 4j], [2, 2], ["L", "R"])}
    code, out = verdict(tmp_path, monkeypatch, capsys, ref, cand)
    lines = [line for line in out.splitlines() if line.startswith("exterior_pressure")]
    assert code == 1 and len(lines) == 2
    assert "[L]" in lines[0] and "points 1 + 1 zero refs" in lines[0] and "1.000e-03" in lines[0] and "ok" in lines[0]
    assert "[R]" in lines[1] and "1.414e+00" in lines[1] and "FAIL" in lines[1]


def test_output_without_any_row_fails(tmp_path, monkeypatch, capsys):
    # Review of PR #38 (Mac kit 75, 2nd round): shape [0, 1] passed.
    empty = {KEY: ["", [0, 1]]}
    code, out = verdict(tmp_path, monkeypatch, capsys, empty, empty)
    assert code == 1 and "no row" in out


def test_excitation_missing_from_both_runs_fails(tmp_path, monkeypatch, capsys):
    runs = {KEY: wire([1, 2], [1, 2], ["L"])}
    request = {"excitation_port_ids": ["L", "R"], "outputs": [{"id": "polar", "quantity": "exterior_pressure"}]}
    code, out = verdict(tmp_path, monkeypatch, capsys, runs, runs, request)
    assert code == 1 and "the request asks for ['L', 'R']" in out
    both = {KEY: wire([1, 2, 3, 4], [2, 2], ["L", "R"])}
    assert verdict(tmp_path, monkeypatch, capsys, both, both, request)[0] == 0


def test_requested_output_missing_at_one_frequency_fails(tmp_path, monkeypatch, capsys):
    other = "exterior_pressure:near@0:20000.0"
    runs = {
        KEY: wire([1, 2], [1, 2], ["L"]),
        other: wire([1, 2], [1, 2], ["L"]),
        "exterior_pressure:polar@1:10000.0": wire([1, 2], [1, 2], ["L"]),
    }
    request = {
        "excitation_port_ids": ["L"],
        "outputs": [{"id": "polar", "quantity": "exterior_pressure"}, {"id": "near", "quantity": "exterior_pressure"}],
    }
    code, out = verdict(tmp_path, monkeypatch, capsys, runs, runs, request)
    assert code == 1 and "exterior_pressure:near missing at 1:10000.0" in out


def record(backend, precision, solved=None, commit="abc1234", freq=20000.0):
    solved_backend, solved_precision = solved or (backend, precision)
    return {
        "commit": commit,
        "case": "h343_request.json",
        "backend": backend,
        "precision": precision,
        "frequencies": [
            {
                "requested_freq_hz": freq,
                "diagnostics": {"bem_backend": solved_backend, "precision": solved_precision},
            }
        ],
        "outputs": {KEY: wire([1, 2, 3, 4], [2, 2], ["L", "R"])},
    }


def roles_verdict(tmp_path, monkeypatch, capsys, ref, cand):
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    (tmp_path / "cand.json").write_text(json.dumps(cand))
    argv = ["u015_check", str(tmp_path / "ref.json"), str(tmp_path / "cand.json")]
    argv += ["--roles", "cpu:float64,metal:float32", "--frequency", "20000"]
    monkeypatch.setattr(sys, "argv", argv)
    return check.main(), capsys.readouterr().out


@pytest.mark.parametrize(
    "candidate, message",
    [
        (record("metal", "float32"), None),
        (record("metal", "float32", solved=("cpu", "float64")), "solved as cpu:float64"),  # review case 2
        (record("cpu", "float64"), "candidate run is cpu:float64"),  # review case 3
        (record("metal", "float32", commit="other00"), "commit differs"),
        (record("metal", "float32", freq=10000.0), "expected 20000 Hz"),
        ({**record("metal", "float32"), "frequencies": []}, "no frequency rows"),
    ],
)
def test_roles_mode_checks_provenance(tmp_path, monkeypatch, capsys, candidate, message):
    # Review of PR #38 (3rd round): identical values passed whatever had actually run.
    code, out = roles_verdict(tmp_path, monkeypatch, capsys, record("cpu", "float64"), candidate)
    if message is None:
        assert code == 0 and "PASS" in out
    else:
        assert code == 1 and message in out
