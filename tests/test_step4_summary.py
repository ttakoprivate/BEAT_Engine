import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("step4_summary", ROOT / "scripts" / "mac_kit" / "step4_summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SEEDS = (101, 102, 103, 104)


def write(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def manifest(f, excitations=2, drivers=1, seeds=SEEDS):
    return {
        "kind": "manifest",
        "frequency_hz": f,
        "excitations": excitations,
        "seeds": list(seeds),
        "drivers": {"diaphragm_velocity": drivers, "voice_coil_current": drivers},
    }


def entry(f, k, output, d, seed, ratio=1.0, reference=1.0):
    return {
        "kind": "entry",
        "frequency_hz": f,
        "excitation": k,
        "output": output,
        "driver": d,
        "seed": seed,
        "ratio": ratio,
        "inconclusive": False,
        "true_assembly_relative": 1e-7,
        "total_relative_vs_float64": None if reference == 0 else 2e-7,
        "total_abs_vs_float64": 3e-9,
    }


def complete(frequencies=(10000.0, 20000.0), ratio=1.0):
    rows = []
    for f in frequencies:
        rows.append(manifest(f))
        for k in (1, 2):
            for output in ("diaphragm_velocity", "voice_coil_current"):
                for s in SEEDS:
                    rows.append(entry(f, k, output, 1, s, ratio))
    return rows


def timings(f, on_wall=10.5, repeats=3):
    rows = []
    for repeat in range(1, repeats + 1):
        for on in (False, True):
            for sweep in (1, 2):
                rows.append(
                    {
                        "frequency_hz": f,
                        "repeat": repeat,
                        "sweep": sweep,
                        "indicator": on,
                        "wall_s": on_wall if on else 10.0,
                        "peak_footprint_MiB": 100.0,
                        "footprint_growth_MiB": 1.0,
                        "model64_s": 0.1 * on,
                        "reference_s": 0.1 * on,
                        "capture_s": 0.1 * on,
                        "indicator_s": 0.1 * on,
                        "solve_s": 5.0,
                        "not_computed": [],
                    }
                )
    return rows


def run_dir(
    tmp_path,
    accuracy_rows,
    timing_frequencies=(10000.0, 20000.0),
    on_wall=10.5,
    requested=(10000.0, 20000.0),
    repeats=3,
):
    if requested is not None:
        (tmp_path / "h343_request.json").write_text(
            json.dumps({"frequencies_hz": list(requested), "excitation_port_ids": ["a", "b"]})
        )
    write(tmp_path / "accuracy.jsonl", accuracy_rows)
    for f in timing_frequencies:
        write(tmp_path / f"timing_{f:.0f}.jsonl", timings(f, on_wall, repeats))
    return tmp_path


def test_complete_run_passes(tmp_path, capsys):
    assert load().main([str(run_dir(tmp_path, complete()))]) == 0
    assert "(full): accuracy PASS, cost PASS" in capsys.readouterr().out


def test_review_counterexample_single_entry_fails(tmp_path):
    # One accuracy row at 10 kHz and timings at 10 kHz only: previously PASS/PASS with exit 0.
    rows = [manifest(10000.0, excitations=1, seeds=(101,)), entry(10000.0, 1, "voice_coil_current", 1, 101)]
    assert load().main([str(run_dir(tmp_path, rows, timing_frequencies=(10000.0,)))]) == 1


def test_empty_directory_fails(tmp_path):
    assert load().main([str(tmp_path)]) == 1


def test_missing_and_duplicate_entries_fail(tmp_path):
    rows = complete()
    assert load().main([str(run_dir(tmp_path, rows[:-1]))]) == 1
    assert load().main([str(run_dir(tmp_path, rows + rows[-1:]))]) == 1


def test_ratio_outside_factor_three_fails(tmp_path):
    assert load().main([str(run_dir(tmp_path, complete(ratio=3.5)))]) == 1


def test_cost_over_budget_fails(tmp_path):
    assert load().main([str(run_dir(tmp_path, complete(), on_wall=12.5))]) == 1


def test_limited_run_is_labelled_and_fails(tmp_path, capsys):
    directory = run_dir(tmp_path, complete(frequencies=(10000.0,)), timing_frequencies=(10000.0,))
    assert load().main([str(directory), "--frequencies", "10000"]) == 1
    assert "limited: 10000 Hz" in capsys.readouterr().out


def test_exact_zero_reference_reports_absolute_error_with_unit(tmp_path, capsys):
    rows = complete()
    rows[1] = entry(10000.0, 1, "diaphragm_velocity", 1, 101, reference=0)
    load().main([str(run_dir(tmp_path, rows))])
    assert "exact-zero references 1, max abs error 3.000e-09 m/s" in capsys.readouterr().out


def test_ten_kilohertz_only_request_is_not_full(tmp_path, capsys):
    # Review 6134160389, case 1: complete 10-kHz data with a 10-kHz-only request.
    directory = run_dir(tmp_path, complete(frequencies=(10000.0,)), timing_frequencies=(10000.0,), requested=(10000.0,))
    assert load().main([str(directory)]) == 1
    assert "full needs 10000 and 20000 Hz" in capsys.readouterr().out


def test_missing_request_is_not_full(tmp_path, capsys):
    directory = run_dir(tmp_path, complete(frequencies=(10000.0,)), timing_frequencies=(10000.0,), requested=None)
    assert load().main([str(directory), "--frequencies", "10000"]) == 1
    assert "no captured request" in capsys.readouterr().out


def test_single_pair_fails_even_with_repeats_one(tmp_path):
    # Review 6134160389, case 2a: one on/off pair and --repeats 1.
    directory = run_dir(tmp_path, complete(), repeats=1)
    assert load().main([str(directory)]) == 1
    assert load().main([str(directory), "--repeats", "1"]) == 1


def test_one_pair_written_three_times_fails(tmp_path):
    # Review 6134160389, case 2b: the rows of one pair copied three times.
    directory = run_dir(tmp_path, complete())
    for f in (10000.0, 20000.0):
        write(directory / f"timing_{f:.0f}.jsonl", timings(f, repeats=1) * 3)
    assert load().main([str(directory)]) == 1
