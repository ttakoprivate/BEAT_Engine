"""Print the H-matrix solver diagnostics of step-6 benchmark runs (informative, no verdict).

Usage: python3 step6_hmat_diag.py RUN.json [RUN.json ...]

Per run: warm-up time, warm-up peak and machine swap (warm-up and sweep). Per frequency: wall time,
peak sweep memory ("not measured" when absent, never 0 MB), the solver's build report (operator, H(A), H(C)
and preconditioner seconds, storage ratios, tolerance, device, entry type, batch) and the range of
GMRES iterations of the coupled solve and of the exterior replay solve. Only numbers; no outputs.
"""

import json
import sys
from pathlib import Path


def _mb(value):
    """Megabytes as text; a missing value is "not measured", never 0 MB."""
    return "not measured" if not isinstance(value, (int, float)) else f"{value:.0f} MB"


def main(paths):
    for name in paths:
        path = Path(name)
        if not path.is_file():
            continue
        run = json.loads(path.read_text())
        peak = (run.get("memory_mb") or {}).get("peak_sweep")
        warm = run.get("warmup_memory") or {}
        swap = run.get("sweep_swap_mb") or {}
        print(
            f"{path.name}: warm-up {run.get('warmup_s', 0) or 0:.1f} s, peak {_mb(warm.get('peak_mb'))},"
            f" swap {_mb((warm.get('swap_mb') or {}).get('start'))} -> {_mb((warm.get('swap_mb') or {}).get('peak'))}"
            f" | sweep swap {_mb(swap.get('start'))} -> {_mb(swap.get('peak'))}"
        )
        for fr in run.get("frequencies") or []:
            h = fr.get("coupled_bem_solver_diagnostics") or {}
            build = h.get("build") or {}
            its = h.get("gmres_iterations") or []
            ext = h.get("exterior_gmres_iterations") or []
            shown = {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in build.items()}
            print(
                f"{path.name} {fr.get('freq_hz')} Hz: wall {run.get('wall_s', 0):.1f} s, peak {_mb(peak)}"
                f" | build {shown}"
                f" | GMRES its {min(its) if its else '-'}..{max(its) if its else '-'} ({len(its)} rhs)"
                f" | exterior its {min(ext) if ext else '-'}..{max(ext) if ext else '-'} ({len(ext)} rhs)"
            )
            split = {
                k: h[k]
                for k in ("gmres_apply_s", "gmres_precond_s", "exterior_gmres_apply_s", "exterior_gmres_precond_s")
                if isinstance(h.get(k), (int, float))
            }
            if split:
                print("    GMRES time split (s): " + ", ".join(f"{k} {v:.1f}" for k, v in split.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
