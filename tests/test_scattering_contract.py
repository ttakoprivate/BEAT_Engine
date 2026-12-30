import json
from pathlib import Path

import pytest

from beat_engine.beat_contract import validate_solve_request
from beat_engine.beat_contract.worker import WorkerCompatibilityError, negotiate_submission

ROOT = Path(__file__).resolve().parents[1] / "src/beat_engine/beat_contract"


def request():
    return json.loads((ROOT / "example-scattering-request.json").read_text())


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("components", 0, "parameters", "direction"), [0, 0, 2]),
        (("components", 0, "parameters", "amplitude_pa"), 0),
        (("boundaries", 0, "parameters", "wall_impedance", "thickness_m"), -1),
        (("excitation_ports", 0, "kind"), "voltage"),
        (("boundaries", 0, "kind"), "moving"),
    ],
)
def test_invalid_scattering_system(path, value):
    payload = request()
    parent = payload["compiled_system"]
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(ValueError):
        validate_solve_request(payload)


def test_absorbed_power_requires_capability_and_no_receiver_arguments():
    payload = request()
    power = {"id": "absorbed", "quantity": "exterior_absorbed_power", "options": {}, "target_ids": []}
    payload["outputs"].append(power)
    info = json.loads((ROOT / "worker-v1.json").read_text())
    info["backends"] = {"cpu": {"available": True}}
    negotiate_submission(info, payload, "solve")
    info["optional_output_quantities"].remove("exterior_absorbed_power")
    with pytest.raises(WorkerCompatibilityError, match="absorbed power"):
        negotiate_submission(info, payload, "solve")
    for key, value in (("target_ids", ["boundary:patch"]), ("options", {"points_m": [[0, 0, 1]]})):
        with pytest.raises(ValueError, match="empty"):
            validate_solve_request(payload | {"outputs": [power | {key: value}]})


def test_scattering_requires_advertised_backend_and_explicit_pressure():
    payload = request()
    info = json.loads((ROOT / "worker-v1.json").read_text())
    info["backends"] = {"cpu": {"available": True}}
    negotiate_submission(info, payload, "solve")
    del info["exterior_scattering_v1"]
    with pytest.raises(WorkerCompatibilityError, match="scattering"):
        negotiate_submission(info, payload, "solve")
    payload["outputs"][0]["quantity"] = "exterior_pressure"
    with pytest.raises(ValueError, match="explicit"):
        validate_solve_request(payload)


def test_wall_scattering_requires_compatible_worker():
    payload = request()
    payload["solver_options"]["symmetry"] = "ground"
    info = json.loads((ROOT / "worker-v1.json").read_text())
    info["backends"] = {"cpu": {"available": True}}
    negotiate_submission(info, payload, "solve")
    del info["ground_scattering_v1"]
    with pytest.raises(WorkerCompatibilityError, match="wall scattering"):
        negotiate_submission(info, payload, "solve")
    payload["solver_options"]["symmetry"] = "xy"
    with pytest.raises(ValueError, match="off or ground"):
        validate_solve_request(payload)
