"""Compare a wall-mounted porous pyramid with its explicit full-space mirror."""

import argparse
import base64
import copy
import json
import math
import struct
import tempfile
from pathlib import Path

from beat_engine import EngineWorker, engine_paths


def mesh(path, mirrored):
    vertices = [(-0.12, 0, -0.1), (0.12, 0, -0.1), (0.12, 0, 0.1), (-0.12, 0, 0.1), (0.02, 0.08, 0.01)]
    faces = [(i, 5, i % 4 + 1) for i in range(1, 5)]
    if mirrored:
        vertices.append((0.02, -0.08, 0.01))
        faces += [(c, 6, a) for a, _, c in faces]
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", str(len(vertices))]
    lines += [f"{i} {x} {y} {z}" for i, (x, y, z) in enumerate(vertices, 1)]
    lines += ["$EndNodes", "$Elements", str(len(faces))]
    lines += [f"{i} 2 2 {1 + i % 2} {1 + i % 2} {a} {b} {c}" for i, (a, b, c) in enumerate(faces, 1)]
    path.write_text("\n".join(lines + ["$EndElements", ""]), encoding="ascii")


def qualify(backend, julia):
    paths = engine_paths(backend)
    request = json.loads((paths.root / "beat_contract/example-scattering-request.json").read_text())
    request["frequencies_hz"] = [700]
    request["solver_options"].update(bem_backend=backend, precision="float64", quadrature_order=6, singular_order=6)
    system = request["compiled_system"]
    ports = system["excitation_ports"]
    waves = system["components"]
    points = [[0.3, 0.8, 0.2], [-0.5, 0.25, 0.1]]
    for output in request["outputs"]:
        output["options"]["points_m"] = points
    request["outputs"].append(dict(id="power", quantity="exterior_absorbed_power", target_ids=[], options={}))
    # Independent incident and reflected columns add coherently for the oblique check.
    for name in ["reflected", "grazing"]:
        wave = copy.deepcopy(waves[0])
        wave["id"] = name
        waves.append(wave)
        ports.append(dict(ports[0], id=name, component_id=name))
        request["excitation_port_ids"].append(name)
    for wave, dy in zip(waves, [-0.8, 0.8, 0], strict=True):
        wave["parameters"].update(
            direction=[0.6 if dy else 1.0, dy, 0], phase_origin_m=[0.04, dy * 0.03, 0], amplitude_pa=1
        )
    worker = EngineWorker(
        julia_executable=julia, julia_threads=2, julia_project=paths.project, solver_script=paths.system_solver
    )

    def solve(directory, mirrored):
        path = directory / ("full.msh" if mirrored else "wall.msh")
        mesh(path, mirrored)
        system["meshes"][0].update(file=str(path), scale_to_m=1)
        request["solver_options"]["symmetry"] = "off" if mirrored else "ground"
        events = list(worker.submit(request))
        assert events[-1]["type"] == "completed", events[-1]
        record = next(e["result"] for e in events if e["type"] == "result")
        return {
            q["id"]: [complex(*v) for v in struct.iter_unpack("<dd", base64.b64decode(q["values"]["content_base64"]))]
            for q in record["quantities"]
        }

    try:
        with tempfile.TemporaryDirectory() as directory:
            half = solve(Path(directory), False)
            full = solve(Path(directory), True)
            for quantity in ("scattered", "total"):
                for i in range(len(points)):
                    a = half[quantity][i]
                    b = full[quantity][i] + full[quantity][i + len(points)]
                    assert abs(a - b) < 3e-4 * max(abs(b), 1e-6), (quantity, a, b)
            # At grazing incidence the two coherent waves are identical. Twice
            # the amplitude gives four times the full-body watts, half on each side.
            assert half["power"][2].real > 0
            assert math.isclose(half["power"][2].real, 2 * full["power"][2].real, rel_tol=3e-4), (half, full)
            system["boundaries"] = []
            assert solve(Path(directory), False)["power"] == [0j] * 3
            print(backend, "mirrored pressure, physical absorbed watts and rigid control passed", flush=True)
    finally:
        worker.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--julia", default="julia")
    args = parser.parse_args()
    qualify(args.backend, args.julia)
