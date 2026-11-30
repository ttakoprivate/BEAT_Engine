import importlib.util
import json
import struct
import zipfile
from pathlib import Path


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


acceptance = load_script("acceptance_from_runs")


def _npy(values, shape):
    header = repr({"descr": "<c16", "fortran_order": False, "shape": tuple(shape)}).encode("latin1")
    pad = 64 - (10 + len(header) + 1) % 64
    header += b" " * pad + b"\n"
    body = b"".join(struct.pack("<dd", complex(v).real, complex(v).imag) for v in values)
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + body


def write_run(root: Path, frequencies):
    """frequencies: {freq_hz: {output_id: (shape, flat_values)}} as a worker output folder."""
    folder = root / "frequencies"
    folder.mkdir(parents=True)
    for index, (freq, outputs) in enumerate(sorted(frequencies.items())):
        stem = f"{index:06d}"
        quantities = []
        with zipfile.ZipFile(folder / f"{stem}.npz", "w") as archive:
            for k, (qid, (shape, flat)) in enumerate(outputs.items()):
                key = f"q{k:04d}"
                archive.writestr(key + ".npy", _npy(flat, shape))
                quantities.append({"id": qid, "key": key, "unit": "Pa", "shape": list(shape)})
        meta = {"arrays_file": f"{stem}.npz", "freq_hz": freq, "quantities": quantities}
        (folder / f"{stem}.json").write_text(json.dumps(meta))
    return root


def test_reads_npz_and_passes_identical_runs(tmp_path):
    data = {1000.0: {"p": ((2, 3), [1, 0.5j, 0.1, 2, 1, 0.2])}}
    ref = write_run(tmp_path / "ref", data)
    cand = write_run(tmp_path / "cand", data)
    assert acceptance.main([str(cand), str(ref)]) == 0


def test_incomplete_candidate_fails(tmp_path):
    # REVIEW-27-628d6e4 P1: reference has p, q at 1 and 2 kHz, candidate only p at 1 kHz
    full = {"p": ((1, 2), [1, 2]), "q": ((1, 2), [1, 3])}
    ref = write_run(tmp_path / "ref", {1000.0: full, 2000.0: full})
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((1, 2), [1, 2])}})
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert sum(r["status"] == "missing" for r in rows) == 3
    assert acceptance.main([str(cand), str(ref)]) == 1


def test_empty_comparison_fails():
    assert acceptance.exit_code([]) == 1


def test_non_finite_candidate_fails(tmp_path):
    ref = write_run(tmp_path / "ref", {1000.0: {"p": ((1, 1), [1])}})
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((1, 1), [float("nan")])}})
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert rows[0]["status"] == "non-finite or empty"
    assert acceptance.main([str(cand), str(ref)]) == 1


def test_one_row_per_excitation(tmp_path):
    # candidate [1, -1] against [1, 1] as two excitations: complex errors 0 and 2 separately
    ref = write_run(tmp_path / "ref", {1000.0: {"p": ((2, 1), [1, 1])}})
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((2, 1), [1, -1])}})
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert [r["max_relative"] for r in rows] == [0.0, 2.0]
    assert [r["excitation"] for r in rows] == [0, 1]


def test_reference_zero_is_undecided_without_tolerance(tmp_path):
    ref = write_run(tmp_path / "ref", {1000.0: {"p": ((1, 2), [1, 0])}})
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((1, 2), [1, 10])}})
    assert acceptance.main([str(cand), str(ref)]) == 2
    assert acceptance.main([str(cand), str(ref), "--zero-abs-tolerance", "1e-3"]) == 1
    assert acceptance.main([str(cand), str(ref), "--zero-abs-tolerance", "20"]) == 0
