"""Kit 76 warm-up switch (PR #53 review on 66571d8): the default call must work with older workers."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "mac_kit" / "76_hmatrix_memlog_mac.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="POSIX bash for the Mac kit not available"
)


def _warmup_block():
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("WARG=()")
    end = text.index("esac", start) + len("esac")
    return text[start:end]


def _run(tmp_path, warmup, worker_knows_flag):
    wt = tmp_path / "wt"
    (wt / "scripts").mkdir(parents=True, exist_ok=True)
    parser = 'parser.add_argument("--warmup-frequencies")\n' if worker_knows_flag else 'parser.add_argument("--out")\n'
    (wt / "scripts" / "benchmark_worker.py").write_text(parser, encoding="utf-8")
    prelude = (
        'die() { echo "DIE: $*"; exit 3; }\n'
        f'WT="{wt.as_posix()}"; BRANCH=test; SHA=abc\n'
        + ("" if warmup is None else f"WARMUP={warmup}\n")
    )
    tail = '\necho "ARGS:${WARG[*]+${WARG[*]}}"\n'
    return subprocess.run(["bash", "-c", prelude + _warmup_block() + tail], capture_output=True, text=True)


@pytest.mark.parametrize("warmup", [None, 2])
@pytest.mark.parametrize("knows", [False, True])
def test_default_warmup_passes_no_flag(tmp_path, warmup, knows):
    done = _run(tmp_path, warmup, knows)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "ARGS:"


@pytest.mark.parametrize("warmup", [0, 1])
def test_explicit_warmup_needs_a_worker_that_knows_the_flag(tmp_path, warmup):
    ok = _run(tmp_path, warmup, True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert ok.stdout.split() == ["ARGS:--warmup-frequencies", str(warmup)]
    old = _run(tmp_path, warmup, False)
    assert old.returncode == 3 and "DIE:" in old.stdout


@pytest.mark.parametrize("warmup", ["3", "x", "-1"])
def test_invalid_warmup_stops_before_any_run(tmp_path, warmup):
    done = _run(tmp_path, warmup, True)
    assert done.returncode == 3 and "DIE:" in done.stdout
