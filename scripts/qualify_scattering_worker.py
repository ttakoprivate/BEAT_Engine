"""Exercise the public scattering worker against the research panel or another closed mesh."""

import argparse
import base64
import cmath
import copy
import json
import math
import struct
from pathlib import Path

from beat_engine import EngineWorker, engine_paths


def qualify(args):
    paths = engine_paths(args.backend)
    request = json.loads((paths.root / "beat_contract/example-scattering-request.json").read_text())
    system = request["compiled_system"]
    system["meshes"][0].update(file=str(args.mesh.resolve()), scale_to_m=args.scale)
    # Preserve independent columns with a changed amplitude, origin and oblique direction.
    oblique = copy.deepcopy(system["components"][0])
    oblique.update(id="oblique")
    oblique["parameters"].update(direction=[2**-0.5, 0, -(2**-0.5)], amplitude_pa=0.7, phase_origin_m=[0, 0, 0.2])
    system["components"].append(oblique)
    system["excitation_ports"].append(dict(system["excitation_ports"][0], id="second", component_id="oblique"))
    request["excitation_port_ids"].append("second")
    request["frequencies_hz"] = args.frequencies
    worker = EngineWorker(
        julia_executable=args.julia,
        julia_threads=args.threads,
        julia_project=paths.project,
        solver_script=paths.system_solver,
    )
    results = {}
    try:
        for precision in args.precisions:
            for positive in (False, True):
                request["solver_options"].update(
                    bem_backend=args.backend,
                    precision=precision,
                    phasor_convention="exp(+i omega t)" if positive else "exp(-i omega t)",
                )
                events = list(worker.submit(request))
                assert events[-1]["type"] == "completed", events[-1]
                records = [event["result"] for event in events if event["type"] == "result"]
                assert [r["freq_hz"] for r in records] == request["frequencies_hz"]
                for record in records:
                    assert record["excitation_port_ids"] == request["excitation_port_ids"]
                    assert record["diagnostics"]["factorization_count"] == 1
                    hz = record["freq_hz"]
                    values = []
                    for output in record["quantities"]:
                        wire = output["values"]
                        assert wire["shape"] == [2, 3] and output["axes"] == ["excitation", "observation"]
                        assert output["unit"] == "Pa"
                        code = "<ff" if precision == "float32" else "<dd"
                        values.append(
                            [
                                complex(*pair)
                                for pair in struct.iter_unpack(code, base64.b64decode(wire["content_base64"]))
                            ]
                        )
                    scattered, total = values
                    for j, wave in enumerate(system["components"]):
                        params = wave["parameters"]
                        for i, point in enumerate(request["outputs"][0]["options"]["points_m"]):
                            distance = math.fsum(
                                (x - o) * d
                                for x, o, d in zip(point, params["phase_origin_m"], params["direction"], strict=True)
                            )
                            incident = params["amplitude_pa"] * cmath.exp(
                                ((-1 if positive else 1) * 2j * math.pi * hz / 343) * distance
                            )
                            assert abs(total[3 * j + i] - scattered[3 * j + i] - incident) < 2e-5
                    key = f"{precision}/{hz}"
                    if positive:
                        reference = [complex(*p).conjugate() for p in results[key]]
                        assert max(abs(a - b) for a, b in zip(scattered, reference, strict=True)) < 2e-4
                    else:
                        results[key] = [[p.real, p.imag] for p in scattered]
                    print(args.backend, precision, hz, positive, scattered[0], flush=True)
    finally:
        worker.terminate()
    if args.output:
        args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Gmsh surface with porous patch tag 2")
    parser.add_argument("--scale", type=float, default=1, help="mesh units to metres")
    parser.add_argument("--backend", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--precisions", nargs="+", choices=["float32", "float64"], default=["float32", "float64"])
    parser.add_argument("--frequencies", nargs="+", type=float, default=[350, 1000, 2500])
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    qualify(parser.parse_args())
