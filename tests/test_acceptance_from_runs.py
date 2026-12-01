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


def write_run(root: Path, frequencies, ports=None, unit="Pa", axes=None, metadata=None, target_id=None,
              quantity=None, precision="float64"):
    """frequencies: {freq_hz: {output_id: (shape, flat_values)}} as a worker output folder."""
    folder = root / "frequencies"
    folder.mkdir(parents=True)
    items = sorted(frequencies.items()) if isinstance(frequencies, dict) else list(frequencies)
    for index, (freq, outputs) in enumerate(items):
        stem = f"{index:06d}"
        quantities = []
        with zipfile.ZipFile(folder / f"{stem}.npz", "w") as archive:
            for k, (qid, (shape, flat)) in enumerate(outputs.items()):
                key = f"q{k:04d}"
                archive.writestr(key + ".npy", _npy(flat, shape))
                q = {"id": qid, "key": key, "unit": unit[qid] if isinstance(unit, dict) else unit,
                     "shape": list(shape)}
                if axes is not None:
                    q["axes"] = axes
                if metadata is not None:
                    q["metadata"] = metadata
                if target_id is not None:
                    q["target_id"] = target_id
                if quantity is not None:
                    q["quantity"] = quantity
                quantities.append(q)
        meta = {"arrays_file": f"{stem}.npz", "freq_hz": freq, "quantities": quantities}
        if ports is not None:
            meta["excitation_port_ids"] = ports
        if precision is not None:
            meta["diagnostics"] = {"precision": precision}
        (folder / f"{stem}.json").write_text(json.dumps(meta))
    return root


def write_request(path: Path, output_id, options, quantity="exterior_pressure", precision="float64",
                  frequencies=(1000.0,)):
    request = {"schema_version": 1, "frequencies_hz": list(frequencies), "excitation_port_ids": ["E"],
               "outputs": [{"id": output_id, "quantity": quantity, "target_ids": [], "options": options}],
               "solver_options": {"precision": precision}}
    path.write_text(json.dumps(request))
    return path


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
    assert [r["curve"] for r in rows] == ["excitation[0]", "excitation[1]"]



def test_reference_zero_is_undecided_without_tolerance(tmp_path):
    ref = write_run(tmp_path / "ref", {1000.0: {"p": ((1, 2), [1, 0])}})
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((1, 2), [1, 10])}})
    assert acceptance.main([str(cand), str(ref)]) == 2
    assert acceptance.main([str(cand), str(ref), "--zero-abs-tolerance", "Pa=1e-3"]) == 1
    assert acceptance.main([str(cand), str(ref), "--zero-abs-tolerance", "Pa=20"]) == 0


def test_excitations_matched_by_port_id(tmp_path):
    # REVIEW-27-42216ad P1: same array, ports in another order -> compared per port, not per index
    data = {1000.0: {"p": ((2, 1), [1, 2])}}
    ref = write_run(tmp_path / "ref", data, ports=["L", "R"])
    swapped = write_run(tmp_path / "swapped", data, ports=["R", "L"])
    rows = acceptance.evaluate(acceptance._load(swapped), acceptance._load(ref))
    assert [r["curve"] for r in rows] == ["L", "R"]
    assert [r["max_relative"] for r in rows] == [1.0, 0.5]
    assert acceptance.main([str(swapped), str(ref)]) == 1
    # same values in the right order pass; other port sets are not compared
    reordered = write_run(tmp_path / "reordered", {1000.0: {"p": ((2, 1), [2, 1])}}, ports=["R", "L"])
    assert acceptance.main([str(reordered), str(ref)]) == 0
    other = write_run(tmp_path / "other", data, ports=["L", "X"])
    assert acceptance.evaluate(acceptance._load(other), acceptance._load(ref))[0]["status"].startswith("excitation ports")
    unknown = write_run(tmp_path / "unknown", data)
    assert acceptance.main([str(unknown), str(ref)]) == 1


def test_unit_axes_and_metadata_must_match(tmp_path):
    data = {1000.0: {"p": ((1, 2), [1, 2])}}
    ref = write_run(tmp_path / "ref", data, unit="Pa")
    kpa = write_run(tmp_path / "kpa", data, unit="kPa")
    assert acceptance.evaluate(acceptance._load(kpa), acceptance._load(ref))[0]["status"].startswith("unit")
    assert acceptance.main([str(kpa), str(ref)]) == 1
    ref_m = write_run(tmp_path / "ref_m", data, metadata={"source_ids": ["a", "b"]})
    cand_m = write_run(tmp_path / "cand_m", data, metadata={"source_ids": ["b", "a"]})
    assert acceptance.main([str(cand_m), str(ref_m)]) == 1


def test_each_source_curve_has_its_own_maximum(tmp_path):
    # REVIEW-27-42216ad P2: [excitation, radiation_source, observation]; weak source [1, 1] Pa,
    # strong [100, 100] Pa, sum [101, 101] Pa; +0.5 dB at the weak source's maximum must fail
    axes = ["excitation", "radiation_source", "observation"]
    up = 10 ** (0.5 / 20)
    points = {"points_m": [[1, 0, 0], [2, 0, 0]]}
    ref = write_run(tmp_path / "ref", {1000.0: {"r": ((1, 3, 2), [1, 1, 100, 100, 101, 101])}},
                    ports=["E"], axes=axes, metadata=points)
    cand = write_run(tmp_path / "cand", {1000.0: {"r": ((1, 3, 2), [up, 1, 100, 100, 100 + up, 101])}},
                     ports=["E"], axes=axes, metadata=points)
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert [r["curve"] for r in rows] == ["E,radiation_source[0]", "E,radiation_source[1]",
                                          "E,radiation_source[2]"]
    assert [r["status"] for r in rows] == ["fail", "pass", "pass"]
    assert abs(rows[0]["main_db"] - 0.5) < 1e-9
    assert acceptance.main([str(cand), str(ref)]) == 1


def test_synthesized_output_checks_the_port_set(tmp_path):
    # REVIEW-27-7d7a8f6: an output without an excitation axis (weighted superposition) belongs to
    # its port set: same numbers from [L, X] instead of [L, R] must not pass
    data = {1000.0: {"exterior_pressure": ((2,), [1, 2])}}
    meta = {"synthesized_excitation_count": 2}
    ref = write_run(tmp_path / "ref", data, ports=["L", "R"], axes=["observation"], metadata=meta)
    same = write_run(tmp_path / "same", data, ports=["L", "R"], axes=["observation"], metadata=meta)
    other = write_run(tmp_path / "other", data, ports=["L", "X"], axes=["observation"], metadata=meta)
    swapped = write_run(tmp_path / "swapped", data, ports=["R", "L"], axes=["observation"], metadata=meta)
    req = write_request(tmp_path / "req.json", "exterior_pressure", {"points_m": [[1, 0, 0], [2, 0, 0]],
                        "excitation_weights": [{"real": 1}, {"real": 1}]})
    assert acceptance.main([str(same), str(ref)]) == 2       # identity of the synthesis not shown
    assert acceptance.main([str(same), str(ref), "--candidate-request", str(req),
                            "--reference-request", str(req)]) == 0
    assert acceptance.main([str(other), str(ref)]) == 1
    assert acceptance.main([str(swapped), str(ref)]) == 1


def test_frequency_response_uses_its_own_maximum(tmp_path):
    # REVIEW-27-19b782d P1: at observation 0 the 1 Pa at 1 kHz is the maximum of its frequency
    # response; +0.5 dB there passes the polar (-40 dB in the arc) but must fail the response
    up = 10 ** (0.5 / 20)
    ref = write_run(tmp_path / "ref", {1000.0: {"p": ((1, 2), [1, 100])}, 2000.0: {"p": ((1, 2), [0.8, 90])}},
                    ports=["E"])
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((1, 2), [up, 100])}, 2000.0: {"p": ((1, 2), [0.8, 90])}},
                     ports=["E"])
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    polar = [r["status"] for r in rows if r["kind"] == "polar"]
    response = {r["curve"]: r["status"] for r in rows if r["kind"] == "response"}
    assert polar == ["pass", "pass"]
    assert response == {"E@0": "fail", "E@1": "pass"}
    assert acceptance.main([str(cand), str(ref)]) == 1
    assert acceptance.main([str(cand), str(ref), "--curves", "polar"]) == 0


def test_repeated_frequency_is_checked_per_sweep_point(tmp_path):
    # REVIEW-27-19b782d P2: two sweep points at 1 kHz; the failing first one must not be overwritten
    ref = write_run(tmp_path / "ref", [(1000.0, {"p": ((1, 1), [1])}), (1000.0, {"p": ((1, 1), [1])})], ports=["E"])
    cand = write_run(tmp_path / "cand", [(1000.0, {"p": ((1, 1), [2])}), (1000.0, {"p": ((1, 1), [1])})], ports=["E"])
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref), kinds=("polar",))
    assert [(r["sweep_index"], r["max_relative"]) for r in rows] == [(0, 1.0), (1, 0.0)]
    assert acceptance.main([str(cand), str(ref)]) == 1
    # different sweep sequences with a repeated frequency are not paired
    other = write_run(tmp_path / "other", [(1000.0, {"p": ((1, 1), [1])}), (2000.0, {"p": ((1, 1), [1])})],
                      ports=["E"])
    rows = acceptance.evaluate(acceptance._load(other), acceptance._load(ref))
    assert rows[0]["status"] == "repeated frequencies with different sweep grids"
    assert acceptance.main([str(other), str(ref)]) == 1


def test_response_refuses_a_changing_point_layout(tmp_path):
    # REVIEW-27-a0fbb0a P1: points A, B at 1 kHz but B, A at 2 kHz; a series by array position would
    # join different places, so the frequency response of that output is not evaluated
    up = 10 ** (0.5 / 20)
    ab = {"points_m": [[10, 0, 0], [0, 10, 0]]}
    ba = {"points_m": [[0, 10, 0], [10, 0, 0]]}
    ref = tmp_path / "ref"
    cand = tmp_path / "cand"
    for root, first in ((ref, 1), (cand, up)):
        write_run(root / "f1", {1000.0: {"r": ((1, 2), [first, 100])}}, ports=["E"], metadata=ab)
        write_run(root / "f2", {2000.0: {"r": ((1, 2), [90, 0.8])}}, ports=["E"], metadata=ba)
        (root / "frequencies").mkdir()
        (root / "f1" / "frequencies" / "000000.json").rename(root / "frequencies" / "000000.json")
        (root / "f1" / "frequencies" / "000000.npz").rename(root / "frequencies" / "000000.npz")
        meta = json.loads((root / "f2" / "frequencies" / "000000.json").read_text())
        meta["arrays_file"] = "000001.npz"
        (root / "frequencies" / "000001.json").write_text(json.dumps(meta))
        (root / "f2" / "frequencies" / "000000.npz").rename(root / "frequencies" / "000001.npz")
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert [r["status"] for r in rows if r["kind"] == "response"] == ["point layout changes over the sweep"]
    assert acceptance.main([str(cand), str(ref)]) == 1


def test_json_report_is_strict(tmp_path):
    # REVIEW-27-a0fbb0a P2: response rows carry null for the frequency, infinite levels a string
    data = {1000.0: {"p": ((1, 2), [1, 2])}, 2000.0: {"p": ((1, 2), [1, 2])}}
    ref = write_run(tmp_path / "ref", data, ports=["E"])
    same = write_run(tmp_path / "same", data, ports=["E"])
    out = tmp_path / "report.json"
    assert acceptance.main([str(same), str(ref), "--json", str(out)]) == 0
    rows = json.loads(out.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert any(r["kind"] == "response" and r["freq_hz"] is None for r in rows)
    zero = write_run(tmp_path / "zero", {1000.0: {"p": ((1, 2), [0, 2])}, 2000.0: {"p": ((1, 2), [1, 2])}},
                     ports=["E"])
    assert acceptance.main([str(zero), str(ref), "--json", str(out)]) == 1
    rows = json.loads(out.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert any(r.get("main_db") == "inf" for r in rows)


def test_target_and_quantity_must_match(tmp_path):
    # REVIEW-27-11a3dd8: same output id and values, but another observation target
    data = {1000.0: {"pressure": ((1, 2), [1, 100])}, 2000.0: {"pressure": ((1, 2), [0.8, 90])}}
    common = {"ports": ["E"], "axes": ["excitation", "observation"], "quantity": "exterior_pressure"}
    ref = write_run(tmp_path / "ref", data, target_id="domain:A", **common)
    same = write_run(tmp_path / "same", data, target_id="domain:A", **common)
    other = write_run(tmp_path / "other", data, target_id="domain:B", **common)
    req = write_request(tmp_path / "req.json", "pressure", {"points_m": [[1, 0, 0], [2, 0, 0]]},
                        frequencies=(1000.0, 2000.0))
    short = write_request(tmp_path / "short.json", "pressure", {"points_m": [[1, 0, 0], [2, 0, 0]]})
    # a frequency the request does not contain: the run does not belong to that request
    assert acceptance.main([str(same), str(ref), "--candidate-request", str(short),
                            "--reference-request", str(req)]) == 1
    assert acceptance.main([str(same), str(ref), "--candidate-request", str(req),
                            "--reference-request", str(req)]) == 0
    rows = acceptance.evaluate(acceptance._load(other), acceptance._load(ref))
    assert all(r["status"].startswith("target") for r in rows)
    assert acceptance.main([str(other), str(ref)]) == 1
    velocity = write_run(tmp_path / "velocity", data, target_id="domain:A", **{**common, "quantity": "velocity"})
    assert acceptance.main([str(velocity), str(ref)]) == 1


def test_metadata_numbers_compare_at_float32_precision(tmp_path):
    # real h343 runs (#20): represented_area_m2 written in Float32 by one run, Float64 by the other
    data = {1000.0: {"v": ((1, 2), [1, 2])}}
    ref = write_run(tmp_path / "ref", data, ports=["E"], metadata={"represented_area_m2": [0.001757157267576635]})
    f32 = write_run(tmp_path / "f32", data, ports=["E"], metadata={"represented_area_m2": [0.0017571575]})
    off = write_run(tmp_path / "off", data, ports=["E"], metadata={"represented_area_m2": [0.0018]})
    assert acceptance.main([str(f32), str(ref)]) == 0
    assert acceptance.main([str(off), str(ref)]) == 1


def test_response_refuses_a_target_change_over_the_sweep(tmp_path):
    # REVIEW-27-a334c0b P1: targets A, B, A at 1, 1.5, 2 kHz under one output id
    up = 10 ** (0.5 / 20)
    ref, cand = tmp_path / "ref", tmp_path / "cand"
    steps = [(1000.0, "A", [1, 100], [up, 100]), (1500.0, "B", [100, 90], [100, 90]), (2000.0, "A", [0.8, 90], [0.8, 90])]
    for i, (f, target, r, c) in enumerate(steps):
        for root, values in ((ref, r), (cand, c)):
            part = write_run(root / f"part{i}", {f: {"p": ((1, 2), values)}}, ports=["E"], target_id=target)
            (root / "frequencies").mkdir(exist_ok=True)
            meta = json.loads((part / "frequencies" / "000000.json").read_text())
            meta["arrays_file"] = f"{i:06d}.npz"
            (root / "frequencies" / f"{i:06d}.json").write_text(json.dumps(meta))
            (part / "frequencies" / "000000.npz").rename(root / "frequencies" / f"{i:06d}.npz")
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert [r["status"] for r in rows if r["kind"] == "response"] == ["point layout changes over the sweep"]
    assert acceptance.main([str(cand), str(ref)]) == 1


def test_integer_metadata_compare_exactly(tmp_path):
    # REVIEW-27-a334c0b P2: interface offsets / counts are discrete partition data
    data = {1000.0: {"n": ((1, 4), [1, 1, 1, 1])}}
    ref = write_run(tmp_path / "ref", data, ports=["E"],
                    metadata={"interface_offsets": [0, 300000], "interface_counts": [300000, 300006]})
    moved = write_run(tmp_path / "moved", data, ports=["E"],
                      metadata={"interface_offsets": [0, 300003], "interface_counts": [300003, 300003]})
    same = write_run(tmp_path / "same", data, ports=["E"],
                     metadata={"interface_offsets": [0, 300000], "interface_counts": [300000, 300006]})
    assert acceptance.main([str(moved), str(ref)]) == 1
    assert acceptance.main([str(same), str(ref)]) == 0
    floaty = write_run(tmp_path / "floaty", data, ports=["E"],
                       metadata={"interface_offsets": [0.0, 300000.0], "interface_counts": [300000, 300006]})
    assert acceptance.main([str(floaty), str(ref)]) == 1


def test_coordinates_written_as_integers_are_physical(tmp_path):
    # REVIEW-27-66f166c: points_m [[10,0,0],...] and [[10.0,0.0,0.0],...] are the same points
    data = {1000.0: {"r": ((1, 2), [1, 100])}, 2000.0: {"r": ((1, 2), [0.8, 90])}}
    ref = write_run(tmp_path / "ref", data, ports=["E"], metadata={"points_m": [[10, 0, 0], [0, 10, 0]]})
    cand = write_run(tmp_path / "cand", data, ports=["E"],
                     metadata={"points_m": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]})
    assert acceptance.main([str(cand), str(ref)]) == 0
    moved = write_run(tmp_path / "moved", data, ports=["E"], metadata={"points_m": [[10, 0, 0], [0, 11, 0]]})
    assert acceptance.main([str(moved), str(ref)]) == 1
    assert acceptance._is_discrete("interface_offsets") and acceptance._is_discrete("physical_driver_orbit_counts")
    assert not acceptance._is_discrete("points_m") and not acceptance._is_discrete("represented_area_m2")


def test_close_points_swapped_over_the_sweep_are_refused(tmp_path):
    # REVIEW-27-bab4ae8: A = 10 m, B = 10.00006103515625 m (64 Float32 steps apart), order A,B at
    # 1 kHz and B,A at 2 kHz: a swap, not the same layout
    up = 10 ** (0.5 / 20)
    a, b = [10, 0, 0], [10.00006103515625, 0, 0]
    ref, cand = tmp_path / "ref", tmp_path / "cand"
    steps = [(1000.0, [a, b], [1, 100], [up, 100]), (2000.0, [b, a], [90, 0.8], [90, 0.8])]
    for i, (f, points, r, c) in enumerate(steps):
        for root, values in ((ref, r), (cand, c)):
            part = write_run(root / f"part{i}", {f: {"p": ((1, 2), values)}}, ports=["E"],
                             metadata={"points_m": points})
            (root / "frequencies").mkdir(exist_ok=True)
            meta = json.loads((part / "frequencies" / "000000.json").read_text())
            meta["arrays_file"] = f"{i:06d}.npz"
            (root / "frequencies" / f"{i:06d}.json").write_text(json.dumps(meta))
            (part / "frequencies" / "000000.npz").rename(root / "frequencies" / f"{i:06d}.npz")
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref))
    assert [r["status"] for r in rows if r["kind"] == "response"] == ["point layout changes over the sweep"]
    assert acceptance.main([str(cand), str(ref)]) == 1
    # across the two runs a location is exact too: B written for A in the candidate is refused
    near = write_run(tmp_path / "near", {1000.0: {"p": ((1, 2), [1, 100])}}, ports=["E"], metadata={"points_m": [b, a]})
    same = write_run(tmp_path / "same", {1000.0: {"p": ((1, 2), [1, 100])}}, ports=["E"], metadata={"points_m": [a, b]})
    assert acceptance.main([str(near), str(same)]) == 1


# REVIEW-27-80d5edb (Codex on #27, reproduced by ChatGPT in #25 on 521cb16): comparison identity


def test_observation_points_need_matching_requests(tmp_path):
    # same 1 Pa, but the candidate observed at (11,0,0) m instead of (10,0,0) m; the driver writes
    # no points_m for exterior_pressure
    data = {1000.0: {"pressure": ((1, 1), [1])}}
    common = {"ports": ["E"], "axes": ["excitation", "observation"], "metadata": {}}
    ref = write_run(tmp_path / "ref", data, **common)
    cand = write_run(tmp_path / "cand", data, **common)
    req10 = write_request(tmp_path / "r10.json", "pressure", {"points_m": [[10, 0, 0]]})
    req11 = write_request(tmp_path / "r11.json", "pressure", {"points_m": [[11, 0, 0]]})
    req10f = write_request(tmp_path / "r10f.json", "pressure", {"points_m": [[10.0, 0.0, 0.0]]})
    assert acceptance.main([str(cand), str(ref)]) == 2
    assert acceptance.main([str(cand), str(ref), "--candidate-request", str(req11),
                            "--reference-request", str(req10)]) == 1
    assert acceptance.main([str(cand), str(ref), "--candidate-request", str(req10f),
                            "--reference-request", str(req10)]) == 0
    other = write_request(tmp_path / "other.json", "other", {"points_m": [[10, 0, 0]]})
    assert acceptance.main([str(cand), str(ref), "--candidate-request", str(other),
                            "--reference-request", str(req10)]) == 1


def test_synthesis_weights_must_match(tmp_path):
    data = {1000.0: {"pressure": ((1,), [1])}, 2000.0: {"pressure": ((1,), [1])}}
    common = {"ports": ["L", "R"], "axes": ["observation"], "metadata": {"points_m": [[1, 0, 0]],
              "synthesized_excitation_count": 2}}
    ref = write_run(tmp_path / "ref", data, **common)
    cand = write_run(tmp_path / "cand", data, **common)
    freqs = (1000.0, 2000.0)
    w10 = write_request(tmp_path / "w10.json", "pressure",
                        {"excitation_weights": [{"real": 1}, {"real": 0}]}, frequencies=freqs)
    w01 = write_request(tmp_path / "w01.json", "pressure",
                        {"excitation_weights": [{"real": 0}, {"real": 1}]}, frequencies=freqs)
    assert acceptance.main([str(cand), str(ref)]) == 2
    assert acceptance.main([str(cand), str(ref), "--candidate-request", str(w01),
                            "--reference-request", str(w10)]) == 1
    assert acceptance.main([str(cand), str(ref), "--candidate-request", str(w10),
                            "--reference-request", str(w10)]) == 0
    # per-frequency weights: equal at 1 kHz, different at 2 kHz -> only the 2 kHz row fails
    s_ref = write_request(tmp_path / "s_ref.json", "pressure", {"excitation_weights_sweep": [
        [{"real": 1}, {"real": 0}], [{"real": 1}, {"real": 0}]]}, frequencies=freqs)
    s_cand = write_request(tmp_path / "s_cand.json", "pressure", {"excitation_weights_sweep": [
        [{"real": 1}, {"real": 0}], [{"real": 0}, {"imag": 1}]]}, frequencies=freqs)
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref), kinds=("polar",),
                               candidate_request=json.loads(s_cand.read_text()),
                               reference_request=json.loads(s_ref.read_text()))
    assert sorted((r["freq_hz"], r["status"]) for r in rows) == [
        (1000.0, "pass"), (2000.0, "excitation weights differ at this frequency")]


def test_reference_must_be_float64(tmp_path):
    data = {1000.0: {"p": ((1, 1), [1])}}
    f32_ref = write_run(tmp_path / "f32_ref", data, ports=["E"], precision="float32")
    f32_cand = write_run(tmp_path / "f32_cand", data, ports=["E"], precision="float32")
    assert acceptance.main([str(f32_cand), str(f32_ref)]) == 1
    unknown = write_run(tmp_path / "unknown", data, ports=["E"], precision=None)
    assert acceptance.main([str(f32_cand), str(unknown)]) == 2
    req64 = write_request(tmp_path / "req64.json", "p", {})
    req32 = write_request(tmp_path / "req32.json", "p", {}, precision="float32")
    assert acceptance.main([str(f32_cand), str(unknown), "--reference-request", str(req64)]) == 0
    assert acceptance.main([str(f32_cand), str(unknown), "--reference-request", str(req32)]) == 1
    # the diagnostics of the run decide over the request
    assert acceptance.main([str(f32_cand), str(f32_ref), "--reference-request", str(req64)]) == 1


def test_zero_tolerance_per_output_or_unit(tmp_path):
    # exact reference zeros: 0.008 Pa and 0.005 A off; a pressure tolerance must not release the current
    units = {"p": "Pa", "i": "A"}
    ref = write_run(tmp_path / "ref", {1000.0: {"p": ((1, 2), [1, 0]), "i": ((1, 2), [1, 0])}},
                    ports=["E"], unit=units)
    cand = write_run(tmp_path / "cand", {1000.0: {"p": ((1, 2), [1, 0.008]), "i": ((1, 2), [1, 0.005])}},
                     ports=["E"], unit=units)
    run = [str(cand), str(ref)]
    assert acceptance.main(run) == 2
    assert acceptance.main(run + ["--zero-abs-tolerance", "Pa=0.01"]) == 2
    assert acceptance.main(run + ["--zero-abs-tolerance", "Pa=0.01", "--zero-abs-tolerance", "A=1e-3"]) == 1
    assert acceptance.main(run + ["--zero-abs-tolerance", "Pa=0.01", "--zero-abs-tolerance", "i=0.01"]) == 0
    for bad in ("0.01", "Pa=", "=1", "Pa=-1", "Pa=nan"):
        try:
            acceptance.main(run + ["--zero-abs-tolerance", bad])
        except SystemExit as exit_:
            assert exit_.code == 2
        else:
            raise AssertionError(bad)


def test_weights_follow_the_request_position_not_the_files_present(tmp_path):
    # REVIEW-31-bac0af3: weights equal at 1 kHz, (0,1) vs (1,0) at 2 kHz; with the 1 kHz files
    # removed the isolated 2 kHz result must still fail, not be read as request position 0
    common = {"ports": ["L", "R"], "axes": ["observation"], "metadata": {"points_m": [[10, 0, 0]],
              "synthesized_excitation_count": 2}}
    both = {1000.0: {"pressure": ((1,), [1])}, 2000.0: {"pressure": ((1,), [1])}}
    freqs = (1000.0, 2000.0)
    ref_req = write_request(tmp_path / "ref.json", "pressure", {"excitation_weights_sweep": [
        [{"real": 1}, {"real": 0}], [{"real": 1}, {"real": 0}]]}, frequencies=freqs)
    cand_req = write_request(tmp_path / "cand.json", "pressure", {"excitation_weights_sweep": [
        [{"real": 1}, {"real": 0}], [{"real": 0}, {"real": 1}]]}, frequencies=freqs)
    reqs = ["--candidate-request", str(cand_req), "--reference-request", str(ref_req)]
    for name, runs in (("full", both), ("only2k", {2000.0: both[2000.0]})):
        ref = write_run(tmp_path / f"ref_{name}", runs, **common)
        cand = write_run(tmp_path / f"cand_{name}", runs, **common)
        if name == "only2k":   # the worker keeps the request position in the file name
            for run in (ref, cand):
                for suffix in (".json", ".npz"):
                    (run / "frequencies" / f"000000{suffix}").rename(run / "frequencies" / f"000001{suffix}")
                meta = json.loads((run / "frequencies" / "000001.json").read_text())
                meta["arrays_file"] = "000001.npz"
                (run / "frequencies" / "000001.json").write_text(json.dumps(meta))
        assert acceptance.main([str(cand), str(ref)] + reqs) == 1, name
    # renumbered file 000000 holding 2 kHz: matched by frequency, still fails
    ref = write_run(tmp_path / "ref_renum", {2000.0: both[2000.0]}, **common)
    cand = write_run(tmp_path / "cand_renum", {2000.0: both[2000.0]}, **common)
    assert acceptance.main([str(cand), str(ref)] + reqs) == 1


def test_repeated_request_frequency_needs_a_unique_occurrence(tmp_path):
    common = {"ports": ["L", "R"], "axes": ["observation"], "metadata": {"points_m": [[10, 0, 0]],
              "synthesized_excitation_count": 2}}
    weights = {"excitation_weights_sweep": [[{"real": 1}, {"real": 0}], [{"real": 0}, {"real": 1}]]}
    req = write_request(tmp_path / "req.json", "pressure", weights, frequencies=(1000.0, 1000.0))
    reqs = ["--candidate-request", str(req), "--reference-request", str(req)]
    point = {"pressure": ((1,), [1])}
    complete = [(1000.0, point), (1000.0, point)]
    ref = write_run(tmp_path / "ref", complete, **common)
    cand = write_run(tmp_path / "cand", complete, **common)
    assert acceptance.main([str(cand), str(ref)] + reqs) == 0
    # one of the two occurrences alone: which weights it used is not shown
    ref1 = write_run(tmp_path / "ref1", [(1000.0, point)], **common)
    cand1 = write_run(tmp_path / "cand1", [(1000.0, point)], **common)
    rows = acceptance.evaluate(acceptance._load(cand1), acceptance._load(ref1),
                               candidate_request=json.loads(req.read_text()),
                               reference_request=json.loads(req.read_text()))
    assert any("several request positions" in r["status"] for r in rows)
    assert acceptance.main([str(cand1), str(ref1)] + reqs) == 1


def test_float32_written_frequency_maps_to_the_request(tmp_path):
    # REVIEW-31-9a1a3a9: the Float32 worker writes 1000.1235 Hz for a requested 1000.123456789 Hz
    requested = 1000.123456789
    written = float(f"{acceptance._float32(requested):.8g}")
    common = {"ports": ["E"], "axes": ["excitation", "observation"], "metadata": {}}
    point = {"pressure": ((1, 1), [1])}
    req = write_request(tmp_path / "req.json", "pressure", {"points_m": [[10, 0, 0]]}, frequencies=(requested,))
    reqs = ["--candidate-request", str(req), "--reference-request", str(req)]
    ref = write_run(tmp_path / "ref", {requested: point}, **common)
    cand32 = write_run(tmp_path / "cand32", {written: point}, **common, precision="float32")
    assert written != requested
    assert acceptance.main([str(cand32), str(ref)] + reqs) == 0
    # Float32 rounding applies only to a run computed in Float32 (REVIEW-31-de0f93d)
    ref_rounded = write_run(tmp_path / "ref_rounded", {written: point}, **common)
    assert acceptance.main([str(cand32), str(ref_rounded)] + reqs) == 1
    cand_rounded_32 = write_run(tmp_path / "c32b", {written: point}, **common, precision="float32")
    assert acceptance.main([str(cand_rounded_32), str(cand32), "--reference-request", str(req),
                            "--candidate-request", str(req)]) == 1   # Float32 reference: not float64
    # a frequency that is not the requested one even in Float32 still fails
    off = write_run(tmp_path / "off", {requested + 0.01: point}, **common, precision="float32")
    assert acceptance.main([str(off), str(ref)] + reqs) == 1
    # two requested frequencies that collide in Float32: in a complete run the file names (sweep
    # indices) decide; an incomplete run is ambiguous (test_ambiguous_float32_match_...)
    twin = requested + 1e-5
    assert acceptance._float32(twin) == acceptance._float32(requested)
    req2 = write_request(tmp_path / "req2.json", "pressure", {"points_m": [[10, 0, 0]]},
                         frequencies=(requested, twin))
    ref2 = write_run(tmp_path / "ref2", [(requested, point), (twin, point)], **common)
    cand2 = write_run(tmp_path / "cand2", [(written, point), (written, point)], **common, precision="float32")
    assert acceptance.main([str(cand2), str(ref2), "--candidate-request", str(req2),
                            "--reference-request", str(req2)]) == 0


def test_ambiguous_float32_match_is_rejected_before_pairing(tmp_path):
    # REVIEW-31-de0f93d: [1000, 1000.00001] Hz both round to 1000 in Float32; candidate only
    # 000001 (Float32, weights R), reference only 000000 (Float64, weights L), 1 Pa each
    freqs = (1000.0, 1000.00001)
    req = write_request(tmp_path / "req.json", "pressure", {"excitation_weights_sweep": [
        [{"real": 1}, {"real": 0}], [{"real": 0}, {"real": 1}]]}, frequencies=freqs)
    reqs = ["--candidate-request", str(req), "--reference-request", str(req)]
    common = {"ports": ["L", "R"], "axes": ["observation"], "metadata": {"points_m": [[10, 0, 0]],
              "synthesized_excitation_count": 2}}
    point = {"pressure": ((1,), [1])}
    ref = write_run(tmp_path / "ref", [(1000.0, point)], **common)
    cand = write_run(tmp_path / "cand", [(1000.0, point)], **common, precision="float32")
    folder = cand / "frequencies"
    for suffix in (".json", ".npz"):
        (folder / f"000000{suffix}").rename(folder / f"000001{suffix}")
    meta = json.loads((folder / "000001.json").read_text())
    meta["arrays_file"] = "000001.npz"
    (folder / "000001.json").write_text(json.dumps(meta))
    rows = acceptance.evaluate(acceptance._load(cand), acceptance._load(ref),
                               candidate_request=json.loads(req.read_text()),
                               reference_request=json.loads(req.read_text()))
    assert any(r["status"].startswith("candidate:") and "several" in r["status"] for r in rows)
    assert not any(r["status"] == "pass" for r in rows)
    assert acceptance.main([str(cand), str(ref)] + reqs) == 1
    # the complete Float32 run proves its positions by the file names and passes
    full = [(1000.0, point), (1000.00001, point)]
    ref_full = write_run(tmp_path / "ref_full", full, **common)
    cand_full = write_run(tmp_path / "cand_full", [(1000.0, point), (1000.0, point)], **common,
                          precision="float32")
    assert acceptance.main([str(cand_full), str(ref_full)] + reqs) == 0
