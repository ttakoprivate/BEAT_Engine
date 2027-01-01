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


def _report(tmp_path, memlog):
    path = tmp_path / "run.json"
    path.write_text(
        json.dumps({"frequencies": [{"freq_hz": 20000.0, "coupled_bem_solver_diagnostics": {"memlog": memlog}}]})
    )
    return subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, check=True).stdout


def _row(out, phase):
    return next(line for line in out.splitlines() if line.strip().startswith(phase))


def test_device_counters_missing_null_zero_and_failed_stay_distinct(tmp_path):
    # PR #50 review, point 1: an absent key, a measured 0, JSON null, the CPU path and a failed query
    # must not print the same cell, and null must not crash the report.
    memlog = [
        _rec("absent_key", 1.0, 100.0),
        _rec(
            "measured_zero",
            2.0,
            100.0,
            device_backend="metal",
            device_allocated_mb=0.0,
            device_allocated_status="ok",
            device_reserved_mb=None,
            device_reserved_status="unavailable",
        ),
        _rec(
            "json_null",
            3.0,
            100.0,
            device_backend="cuda",
            device_allocated_mb=None,
            device_allocated_status="unavailable",
            device_reserved_mb=9.0,
            device_reserved_status="ok",
        ),
        _rec(
            "cpu_path",
            4.0,
            100.0,
            device_backend="cpu",
            device_allocated_mb=None,
            device_allocated_status="not_applicable",
            device_reserved_mb=None,
            device_reserved_status="not_applicable",
        ),
        _rec(
            "query_failed",
            5.0,
            100.0,
            device_backend="metal",
            device_allocated_mb=None,
            device_allocated_status="failed: ErrorException",
            device_reserved_mb=None,
            device_reserved_status="unavailable",
        ),
        _rec("bare_null", 6.0, None, device_allocated_mb=None),
    ]
    out = _report(tmp_path, memlog)
    cells = {
        p: _row(out, p).split()[-3:-1] for p in ("absent_key", "measured_zero", "json_null", "cpu_path", "query_failed")
    }
    assert cells["absent_key"] == ["absent", "absent"]
    assert cells["measured_zero"] == ["0", "unavail"]
    assert cells["json_null"] == ["unavail", "9"]
    assert cells["cpu_path"] == ["n/a", "n/a"]
    assert cells["query_failed"] == ["failed", "unavail"]
    assert "null" in _row(out, "bare_null")  # footprint null and device null without a TypeError
    assert "query/action failed: device_allocated_status=failed: ErrorException" in out


def test_release_status_is_reported(tmp_path):
    # PR #50 review, point 3: full GC and the pool reclaim outcome are separate fields of the record.
    memlog = [
        _rec("released_after_H_A", 1.0, 100.0, gc="full", pool_reclaim="not_supported"),
        _rec("released_after_H_C", 2.0, 100.0, gc="full", pool_reclaim="failed: boom"),
        _rec("released_after_preconditioner", 3.0, 100.0, gc="off", pool_reclaim="off"),
    ]
    out = _report(tmp_path, memlog)
    assert "gc=full pool_reclaim=not_supported" in _row(out, "released_after_H_A")
    assert "gc=full pool_reclaim=failed: boom" in _row(out, "released_after_H_C")
    assert "gc=off pool_reclaim=off" in _row(out, "released_after_preconditioner")
    assert "query/action failed: pool_reclaim=failed: boom" in out


def test_older_logger_device_status_is_read(tmp_path):
    # PR #52 review on d8ce1ae: the 2bd6218 logger wrote `device_status` and the placeholder
    # device_allocated_mb=0.0 for the CPU path, a missing package and a failed query. Only a real
    # measurement ("ok") may print 0.
    memlog = [
        _rec("old_cpu", 1.0, 100.0, device_allocated_mb=0.0, device_status="not_applicable"),
        _rec("old_unavailable", 2.0, 100.0, device_allocated_mb=0.0, device_status="unavailable"),
        _rec("old_failed", 3.0, 100.0, device_allocated_mb=0.0, device_status="failed: forced"),
        _rec("old_zero", 4.0, 100.0, device_allocated_mb=0.0, device_status="ok"),
        _rec("old_measured", 5.0, 100.0, device_allocated_mb=12.0, device_status="ok"),
    ]
    out = _report(tmp_path, memlog)
    used = {
        p: _row(out, p).split()[-3] for p in ("old_cpu", "old_unavailable", "old_failed", "old_zero", "old_measured")
    }
    assert used == {
        "old_cpu": "n/a",
        "old_unavailable": "unavail",
        "old_failed": "failed",
        "old_zero": "0",
        "old_measured": "12",
    }
    assert "query/action failed: device_status=failed: forced" in out
