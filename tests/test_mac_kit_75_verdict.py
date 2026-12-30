"""Mac kit 75 end to end with stubs: a failing numerical check must fail the kit (PR #38 review).

The kit sources `_common.sh` from its own directory (on the owner's Mac it holds paths and
helpers). Here a stub `_common.sh` defines the paths and shell functions for git, caffeinate and
sysctl, and a stub Python writes prepared run files instead of solving; the real
`u015_check.py` judges them.
"""

import array
import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "scripts" / "mac_kit" / "75_upstream015_direct_h343.sh"

COMMON = r"""
KIT="$STUB_KIT"; FORK="$STUB_FORK"; JULIA=/usr/bin/true
die() { echo "DIE $*"; exit 3; }
git() {
  case "$*" in
    *"worktree add"*) mkdir -p "$WT"; ln -s "$STUB_REPO/scripts" "$WT/scripts" ;;
    *"rev-parse"*) echo abc1234 ;;
  esac
  return 0
}
caffeinate() { :; }
sysctl() { echo 2; }
"""

# Stub interpreter: `-c` and `-m beat_engine instantiate` succeed; benchmark_worker copies the
# prepared run for its label (ref64 / f32) and frequency to --out.
PYTHON = r"""#!/usr/bin/env bash
if [ "$1" = "-c" ] || [ "$1" = "-m" ]; then echo stub; exit 0; fi
out=""; label=""; freq=""
while [ $# -gt 0 ]; do
  case "$1" in --out) out="$2"; shift ;; --label) label="$2"; shift ;; --frequencies) freq="$2"; shift ;; esac
  shift
done
cp "$STUB_RUNS/${label#u015 }_$freq.json" "$out"
"""


def wire(values):
    floats = array.array("d", (p for v in values for p in (complex(v).real, complex(v).imag)))
    meta = {"axes": ["excitation", "observation"], "unit": "Pa", "excitation_port_ids": ["L"]}
    return [base64.b64encode(floats.tobytes()).decode(), [1, len(values)], meta]


def run_record(backend, precision, values, freq):
    return {
        "commit": "abc1234",
        "case": "REQ",
        "backend": backend,
        "precision": precision,
        "frequencies": [{"requested_freq_hz": freq, "diagnostics": {"bem_backend": backend, "precision": precision}}],
        "outputs": {f"exterior_pressure:polar@0:{freq!r}": wire(values)},
    }


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
@pytest.mark.parametrize("candidate, verdict", [(1.0, 0), (1.08, 1)])
def test_kit_exit_follows_the_checker(tmp_path, candidate, verdict):
    kit_dir, fork, runs, kit_home = tmp_path / "kit", tmp_path / "fork", tmp_path / "runs", tmp_path / "home"
    for d in (kit_dir, fork / "venv" / "bin", runs, kit_home):
        d.mkdir(parents=True)
    shutil.copy(KIT, kit_dir / KIT.name)
    (kit_dir / "_common.sh").write_text(COMMON)
    python = fork / "venv" / "bin" / "python"
    python.write_text(PYTHON)
    python.chmod(0o755)
    request = {"excitation_port_ids": ["L"], "outputs": [{"id": "polar", "quantity": "exterior_pressure"}]}
    (tmp_path / "req.json").write_text(json.dumps(request))
    for name, backend, precision, value in (("ref64", "cpu", "float64", 1.0), ("f32", "metal", "float32", candidate)):
        record = run_record(backend, precision, [value], 20000.0)
        record["case"] = str(tmp_path / "req.json")
        (runs / f"{name}_20000.json").write_text(json.dumps(record))
    env = {
        "PATH": "/usr/bin:/bin",
        "STUB_KIT": str(kit_home),
        "STUB_FORK": str(fork),
        "STUB_REPO": str(ROOT),
        "STUB_RUNS": str(runs),
        "REQ": str(tmp_path / "req.json"),
        "FREQS": "20000",
    }
    done = subprocess.run(["bash", str(kit_dir / KIT.name)], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == verdict, done.stdout + done.stderr
    assert f"ítélet={verdict}" in done.stdout
    assert ("FAIL" in done.stdout) == bool(verdict)
