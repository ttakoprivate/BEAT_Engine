"""hmat_memlog_report.py: the per-phase memory table of the H-matrix solver (issue #47)."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mac_kit" / "hmat_memlog_report.py"


def _rec(phase, t, fp, **extra):
    return {"phase": phase, "t": t, "footprint_mb": fp, "rss_mb": fp, "julia_live_mb": 10.0, "maxrss_mb": fp, **extra}


def test_report_lists_phases_deltas_and_peak(tmp_path):
    memlog = [
        _rec("frequency_start", 100.0, 1000.0, bem_vertices=12),
        _rec("precond_Z_allocated", 101.5, 5000.0, Z_GB=4.0, S2=16000),
        _rec("precond_Z_factored", 103.0, 4800.0),
    ]
    run = {
        "frequencies": [
            {"freq_hz": 20000.0, "coupled_bem_solver_diagnostics": {"solver": "hmatrix", "memlog": memlog}}
        ],
        "memory_mb": {"before_sweep": 900.0, "peak_sweep": 5100.0},
        "warmup_memory": {"before_mb": 500.0, "peak_mb": 5200.0, "swap_mb": 0.0},
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run))
    log = tmp_path / "worker.log"
    log.write_text(
        "noise\n[hmat-mem] frequency_start footprint=800.0MB rss=790.0MB julia_live=9.0MB (k = 1.0,)\n"
        "[hmat-mem] H_A_done footprint=950.5MB rss=940.0MB julia_live=9.5MB\n"
    )
    out = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--log", str(log)], capture_output=True, text=True, check=True
    ).stdout
    assert "2 [hmat-mem] lines" in out
    assert "+150" in out  # 800 -> 950.5 MB in the log
    assert "+4000" in out and "-200" in out  # deltas between the JSON phases
    assert "Z_GB=4.0" in out and "S2=16000" in out
    assert "largest recorded footprint: 5000 MB at precond_Z_allocated" in out
    assert "peak_sweep 5100.0 MB" in out and "peak 5200.0 MB" in out


def test_report_says_when_no_records(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"frequencies": [{"freq_hz": 1.0, "coupled_bem_solver_diagnostics": {}}]}))
    out = subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, check=True).stdout
    assert "no memlog records" in out
