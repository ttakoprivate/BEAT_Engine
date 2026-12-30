"""Compatibility rejection must happen before a worker receives a job."""

import copy
import json
import sys
from pathlib import Path

import pytest

from beat_engine import EngineWorker as BeatEngineWorkerProcess
from beat_engine.beat_contract.worker import (
    WorkerCompatibilityError,
    negotiate_submission,
    validate_worker_ready,
)

CONTRACT = Path(__file__).resolve().parents[1] / "src/beat_engine/beat_contract"


@pytest.fixture
def ready():
    info = json.loads((CONTRACT / "worker-v1.json").read_text())
    info["backends"] = {"cpu": {"available": True}, "cuda": {"available": False, "reason": "no device"}}
    return info


@pytest.fixture
def payload():
    return json.loads((CONTRACT / "example-exterior-request.json").read_text())


def enable_wall_loss(payload):
    system = payload["compiled_system"]
    system["regions"][0]["kind"] = "bounded_air"
    wall = copy.deepcopy(system["boundaries"][0])
    wall.update(id="boundary:wall", kind="rigid", parameters={"thermoviscous_wall_losses": "thin_boundary_layer"})
    wall["group"]["tag"] = 3
    system["boundaries"].append(wall)
    return wall


@pytest.mark.parametrize("capability", ["fem_wall_loss_models", "fem_wall_loss_scopes"])
@pytest.mark.parametrize("advertised", [None, [], ["future_value"]])
def test_thermoviscous_model_requires_explicit_capability(ready, payload, advertised, capability):
    wall = enable_wall_loss(payload)
    if advertised is None:
        ready.pop(capability)
    else:
        ready[capability] = advertised
    with pytest.raises(WorkerCompatibilityError, match="thermoviscous wall loss model"):
        negotiate_submission(ready, payload, "solve")
    wall["parameters"]["thermoviscous_wall_losses"] = "off"
    negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize("capability", ["fem_wall_loss_models", "fem_wall_loss_scopes"])
def test_thermoviscous_capability_accepts_enabled_model_and_rejects_invalid_handshake(ready, payload, capability):
    enable_wall_loss(payload)
    negotiate_submission(ready, payload, "solve")
    ready[capability] = "thin_boundary_layer"
    with pytest.raises(WorkerCompatibilityError, match=f"invalid {capability}"):
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize("capability", ["fem_wall_loss_models", "fem_wall_loss_scopes"])
def test_thermoviscous_incompatible_request_never_reaches_worker(tmp_path, ready, payload, capability):
    ready.pop(capability)
    enable_wall_loss(payload)
    worker, received = fake_worker(tmp_path, ready)
    path = tmp_path / "thermoviscous.json"
    path.write_text(json.dumps(payload))
    try:
        with pytest.raises(WorkerCompatibilityError, match="thermoviscous wall loss model"):
            worker.submit(path)
        assert not received.exists()
    finally:
        worker.terminate()


def test_selects_current_formats_and_accepts_future_advertised_versions(ready, payload):
    ready["contracts"]["system_result"].append(3)
    ready["future_extension"] = True
    assert negotiate_submission(ready, payload, "solve") == {"protocol_version": 1, "result_schema_version": 2}
    field = {"binary_array_schema_version": 1, "bem_backend": "cpu", "precision": "float32"}
    assert negotiate_submission(ready, field, "bem_field") == {"protocol_version": 1, "field_array_schema_version": 1}


@pytest.mark.parametrize("backend", ["cpu", "cuda", "rocm", "metal"])
def test_gradient_field_requires_explicit_backend_capability(ready, backend):
    ready["backends"][backend] = {"available": True}
    field = {
        "binary_array_schema_version": 1,
        "bem_backend": backend,
        "precision": "float64",
        "field_quantity": "pressure_gradient_v1",
    }
    with pytest.raises(WorkerCompatibilityError, match="field quantity"):
        negotiate_submission(ready, field, "bem_field")
    ready["field_quantities"] = {backend: ["pressure", "pressure_gradient_v1"]}
    assert negotiate_submission(ready, field, "bem_field")["field_array_schema_version"] == 1


@pytest.mark.parametrize("capabilities", [None, [], "pressure_gradient_v1", {"cpu": "pressure_gradient_v1"}])
def test_gradient_field_rejects_malformed_capabilities(ready, capabilities):
    ready["field_quantities"] = capabilities
    field = {
        "binary_array_schema_version": 1,
        "bem_backend": "cpu",
        "precision": "float64",
        "field_quantity": "pressure_gradient_v1",
    }
    with pytest.raises(WorkerCompatibilityError, match="invalid field_quantities"):
        negotiate_submission(ready, field, "bem_field")
    ready["field_quantities"] = {"cpu": ["pressure", "pressure_gradient_v1"]}
    assert negotiate_submission(ready, field, "bem_field")["field_array_schema_version"] == 1
    field["field_quantity"] = "future_gradient"
    with pytest.raises(WorkerCompatibilityError, match="field quantity"):
        negotiate_submission(ready, field, "bem_field")


def test_axial_source_requires_explicit_worker_capability(ready, payload):
    source = payload["compiled_system"]["components"][0]
    payload["compiled_system"]["contract_version"] = 2
    source["parameters"] = {"motion_profile": "rigid_translation", "motion_axis": [0, 0, 1]}
    old_ready = copy.deepcopy(ready)
    old_ready.pop("exterior_source_profiles")
    old_ready["contracts"]["compiled_system"] = [1]
    with pytest.raises(WorkerCompatibilityError, match="compiled_system version 2"):
        negotiate_submission(old_ready, payload, "solve")
    old_ready["contracts"]["compiled_system"] = [1, 2]
    with pytest.raises(WorkerCompatibilityError, match="source profile"):
        negotiate_submission(old_ready, payload, "solve")
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    payload["compiled_system"]["contract_version"] = 1
    source["parameters"] = {}
    old_ready["contracts"]["compiled_system"] = [1]
    assert negotiate_submission(old_ready, payload, "solve")["result_schema_version"] == 2


@pytest.mark.parametrize(
    "profiles",
    [
        "not_a_list_but_contains_rigid_translation",
        None,
        {},
        ("rigid_translation",),
        [""],
        [" "],
        ["rigid_translation", 1],
        ["rigid_translation", True],
    ],
)
def test_rejects_malformed_source_profile_announcements(ready, payload, profiles):
    payload["compiled_system"]["contract_version"] = 2
    payload["compiled_system"]["components"][0]["parameters"] = {
        "motion_profile": "rigid_translation",
        "motion_axis": [0, 0, 1],
    }
    ready["exterior_source_profiles"] = profiles
    with pytest.raises(WorkerCompatibilityError, match="exterior_source_profiles"):
        negotiate_submission(ready, payload, "solve")


def test_missing_profiles_preserves_old_worker_normal_fallback(ready, payload):
    ready.pop("exterior_source_profiles")
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    ready["exterior_source_profiles"] = []
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2


@pytest.mark.parametrize("kind", ["interior_fem", "coupled_fem_bem_lem"])
def test_rigid_ideal_source_negotiates_fem_boundary_support(ready, payload, kind):
    system = payload["compiled_system"]
    system["contract_version"] = 2
    system["components"][0]["parameters"] = {"motion_profile": "rigid_translation", "motion_axis": [1, 2, 3]}
    if kind == "interior_fem":
        system["regions"][0]["kind"] = "bounded_air"
    else:
        interior = copy.deepcopy(system["regions"][0])
        interior.update(id="region:interior", kind="bounded_air")
        system["regions"].append(interior)
        system["boundaries"][0]["region_id"] = interior["id"]
    if kind == "interior_fem":
        with pytest.raises(WorkerCompatibilityError, match="exterior or coupled"):
            negotiate_submission(ready, payload, "solve")
    else:
        assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
        ready.pop("coupled_source_profiles")
        with pytest.raises(WorkerCompatibilityError, match="restart the worker"):
            negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize("profiles", [None, {}, "rigid_translation", [1], [""]])
@pytest.mark.parametrize("capability", ["coupled_exterior_source_profiles", "coupled_source_profiles"])
def test_rejects_malformed_coupled_source_profiles(ready, profiles, capability):
    ready[capability] = profiles
    with pytest.raises(WorkerCompatibilityError, match=capability):
        validate_worker_ready(ready)


def test_coupled_exterior_axial_source_requires_worker_capability(ready, payload):
    system = payload["compiled_system"]
    system["contract_version"] = 2
    system["components"][0]["parameters"] = {"motion_profile": "rigid_translation", "motion_axis": [0, 0, 1]}
    interior = copy.deepcopy(system["regions"][0])
    interior.update(id="region:interior", kind="bounded_air")
    system["regions"].append(interior)
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    ready.pop("coupled_exterior_source_profiles")
    with pytest.raises(WorkerCompatibilityError, match="restart the worker"):
        negotiate_submission(ready, payload, "solve")
    system["components"][0]["parameters"] = {}
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2


@pytest.mark.parametrize("version", [None, True, 1.0, 2, "1"])
def test_rejects_incompatible_protocol_versions(ready, version):
    ready["protocol"]["version"] = version
    with pytest.raises(WorkerCompatibilityError, match="protocol version"):
        validate_worker_ready(ready)


@pytest.mark.parametrize("contract", ["system_request", "compiled_system", "system_result"])
def test_rejects_incompatible_contracts(ready, payload, contract):
    ready["contracts"][contract] = [99]
    with pytest.raises(WorkerCompatibilityError, match=contract):
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize(
    "capability,value,match",
    [
        ("operations", [], "operation"),
        ("precisions", ["float64"], "precision"),
        ("solve_kinds", [], "solve kind"),
        ("cancellation", "unsupported", "cancellation"),
    ],
)
def test_rejects_missing_capabilities(ready, payload, capability, value, match):
    ready[capability] = value
    payload["cancel_path"] = "cancel"
    with pytest.raises(WorkerCompatibilityError, match=match):
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize("backend,match", [("cuda", "no device"), ("metal", "not advertised")])
def test_rejects_unavailable_backend_without_fallback(ready, payload, backend, match):
    payload["solver_options"]["bem_backend"] = backend
    with pytest.raises(WorkerCompatibilityError, match=match):
        negotiate_submission(ready, payload, "solve")


def fake_worker(tmp_path, info):
    """Stub worker; it echoes an explicitly requested phasor convention like the engine does."""
    script = tmp_path / "worker.py"
    received = tmp_path / "received.jsonl"
    script.write_text(
        f"""
import json, pathlib, sys
print(json.dumps({info!r}), flush=True)
for line in sys.stdin:
    with pathlib.Path({str(received)!r}).open('a') as stream:
        stream.write(line)
    result = json.loads('{{"schema_version": 2}}')
    phasor = json.loads(line).get("phasor_convention")
    if phasor is not None:
        result["diagnostics"] = {{"phasor_convention": phasor}}
    print(json.dumps({{"type": "result", "result": result}}), flush=True)
    print(json.dumps({{"type": "completed"}}), flush=True)
""",
        encoding="utf-8",
    )
    worker = BeatEngineWorkerProcess(
        julia_executable=sys.executable, solver_script=script, julia_threads=1, julia_project=None
    )
    return worker, received


def test_incompatible_request_never_reaches_worker_and_compatible_job_reuses_it(tmp_path, ready, payload):
    worker, received = fake_worker(tmp_path, ready)
    path = tmp_path / "payload.json"
    bad = copy.deepcopy(payload)
    bad["solver_options"]["bem_backend"] = "cuda"
    path.write_text(json.dumps(bad))
    try:
        with pytest.raises(WorkerCompatibilityError, match="no device"):
            worker.submit(path)
        assert not received.exists()
        process = worker._process
        path.write_text(json.dumps(payload))
        assert list(worker.submit(path))[-1]["type"] == "completed"
        assert worker._process is process
        command = json.loads(received.read_text())
        assert command["protocol_version"] == 1
        assert command["result_schema_version"] == 2
        snapshot = worker.worker_info
        snapshot["operations"].clear()
        assert worker.worker_info["operations"] == ["solve", "bem_field"]
    finally:
        worker.terminate()
    assert worker.worker_info is None


def test_bare_ready_cannot_accept_physical_requests(tmp_path, payload):
    worker, received = fake_worker(tmp_path, {"type": "ready"})
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(payload))
    try:
        with pytest.raises(WorkerCompatibilityError, match="missing versioned handshake"):
            worker.submit(path)
        assert not received.exists()
    finally:
        worker.terminate()


def test_invalid_handshake_is_discarded_and_restart_renegotiates(tmp_path, ready, payload):
    bad = copy.deepcopy(ready)
    bad["protocol"]["version"] = 99
    worker, received = fake_worker(tmp_path, bad)
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(payload))
    try:
        with pytest.raises(WorkerCompatibilityError):
            worker.submit(path)
        assert worker._process is None
        assert worker.worker_info is None
        assert not received.exists()
        fake_worker(tmp_path, ready)  # Replace the executable's announcement.
        assert list(worker.submit(path))[-1]["type"] == "completed"
    finally:
        worker.terminate()


def test_abandoned_stream_discards_process_and_handshake(tmp_path, ready, payload):
    worker, _ = fake_worker(tmp_path, ready)
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(payload))
    try:
        stream = worker.submit(path)
        assert next(stream)["type"] == "result"
        process = worker._process
        stream.close()
        assert process.poll() is not None
        assert worker.worker_info is None
        assert list(worker.submit(path))[-1]["type"] == "completed"
        assert worker._process is not process
    finally:
        worker.terminate()


def test_response_version_mismatch_discards_process(tmp_path, ready, payload):
    worker, _ = fake_worker(tmp_path, ready)
    script = worker.solver_script
    script.write_text(script.read_text().replace('"schema_version": 2', '"schema_version": 1'))
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(payload))
    try:
        with pytest.raises(WorkerCompatibilityError, match="selected system_result"):
            list(worker.submit(path))
        assert worker._process is None
    finally:
        worker.terminate()


def test_interface_velocity_requires_advertised_output(ready, payload):
    payload["outputs"][0]["quantity"] = "interface_average_normal_velocity"
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    ready.pop("optional_output_quantities")
    with pytest.raises(WorkerCompatibilityError, match="interface-average velocity"):
        negotiate_submission(ready, payload, "solve")


def test_reclamation_requires_advertisement_but_no_result_contract(ready):
    with pytest.raises(WorkerCompatibilityError, match="unavailable"):
        negotiate_submission(ready, {}, "reclaim")
    ready["operations"].append("reclaim")
    assert negotiate_submission(ready, {}, "reclaim") == {"protocol_version": 1}


def test_interface_radiation_requires_advertised_output(ready, payload):
    payload["outputs"][0]["quantity"] = "interface_radiated_pressure"
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    ready["optional_output_quantities"].remove("interface_radiated_pressure")
    with pytest.raises(WorkerCompatibilityError, match="interface radiation"):
        negotiate_submission(ready, payload, "solve")


def test_impedance_matrix_requires_advertised_output(ready, payload):
    payload["outputs"] = [{"id": "z", "quantity": "radiation_impedance_matrix", "target_ids": [], "options": {}}]
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    for missing_list in (False, True):
        old_ready = copy.deepcopy(ready)
        if missing_list:
            old_ready.pop("optional_output_quantities")
        else:
            old_ready["optional_output_quantities"].remove("radiation_impedance_matrix")
        with pytest.raises(WorkerCompatibilityError, match="radiation_impedance_matrix"):
            negotiate_submission(old_ready, payload, "solve")
    payload["outputs"] = []
    assert negotiate_submission(old_ready, payload, "solve")["result_schema_version"] == 2


@pytest.mark.parametrize("capabilities", ["radiation_impedance_matrix", None, {}, [1], [""]])
def test_rejects_malformed_optional_output_announcements(ready, capabilities):
    ready["optional_output_quantities"] = capabilities
    with pytest.raises(WorkerCompatibilityError, match="optional_output_quantities"):
        validate_worker_ready(ready)


def exterior_transducer_payload(payload):
    payload["compiled_system"]["contract_version"] = 3
    payload["compiled_system"]["components"][0]["kind"] = "electrodynamic_transducer"
    payload["compiled_system"]["excitation_ports"][0]["kind"] = "voltage"
    payload["solver_options"]["precision"] = "float64"
    return payload


def test_exterior_transducers_require_kind_capability_even_with_v3(ready, payload):
    exterior_transducer_payload(payload)
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    for kinds in (None, ["ideal_velocity_source"], []):
        old = copy.deepcopy(ready)
        if kinds is None:
            old.pop("exterior_component_kinds")
        else:
            old["exterior_component_kinds"] = kinds
        with pytest.raises(WorkerCompatibilityError, match="electrodynamic_transducer"):
            negotiate_submission(old, payload, "solve")
    old = copy.deepcopy(ready)
    old["contracts"]["compiled_system"] = [1, 2]
    with pytest.raises(WorkerCompatibilityError, match="compiled_system version 3"):
        negotiate_submission(old, payload, "solve")


def test_undriven_exterior_transducer_also_requires_capability(ready, payload):
    driver = copy.deepcopy(payload["compiled_system"]["components"][0])
    driver.update(id="undriven", kind="electrodynamic_transducer")
    payload["compiled_system"]["components"].append(driver)
    payload["compiled_system"]["contract_version"] = 3
    payload["solver_options"]["precision"] = "float64"
    ready.pop("exterior_component_kinds")
    with pytest.raises(WorkerCompatibilityError, match="electrodynamic_transducer"):
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize("kinds", [None, {}, "ideal_velocity_source", [1], [""], [" "]])
def test_invalid_exterior_kind_advertisement(ready, kinds):
    ready["exterior_component_kinds"] = kinds
    with pytest.raises(WorkerCompatibilityError, match="exterior_component_kinds"):
        validate_worker_ready(ready)


def test_missing_exterior_kinds_keeps_ideal_sources_compatible(ready, payload):
    ready.pop("exterior_component_kinds")
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2


FORCED = {"switch": "BLAB_FORCE_FLOAT64", "precision": "float64", "backend_fallbacks": {"metal": "cpu"}}


@pytest.mark.parametrize("metal", [None, {"available": False, "reason": "no Apple GPU"}, {"available": True}])
@pytest.mark.parametrize("quantity", ["pressure", "pressure_gradient_v1"])
def test_forced_float64_negotiates_effective_backend_for_metal_fields(ready, metal, quantity):
    # #34 review point 2: with BLAB_FORCE_FLOAT64 the worker runs Metal requests on the CPU,
    # so negotiation must use the CPU announcement, whatever Metal reports.
    if metal is not None:
        ready["backends"]["metal"] = metal
    ready["field_quantities"] = {b: ["pressure", "pressure_gradient_v1"] for b in ("cpu", "cuda", "rocm")}
    field = {
        "binary_array_schema_version": 1,
        "bem_backend": "metal",
        "precision": "float32",
        "field_quantity": quantity,
    }
    if metal is None or not metal["available"] or quantity != "pressure":
        with pytest.raises(WorkerCompatibilityError):
            negotiate_submission(ready, field, "bem_field")
    ready["force_float64"] = copy.deepcopy(FORCED)
    assert negotiate_submission(ready, field, "bem_field")["field_array_schema_version"] == 1
    ready["backends"]["cpu"] = {"available": False, "reason": "cpu disabled"}
    with pytest.raises(WorkerCompatibilityError, match="cpu disabled"):
        negotiate_submission(ready, field, "bem_field")


def test_forced_float64_negotiates_effective_backend_for_solves(ready, payload):
    payload["solver_options"]["bem_backend"] = "metal"
    with pytest.raises(WorkerCompatibilityError, match="not advertised"):
        negotiate_submission(ready, payload, "solve")
    ready["force_float64"] = copy.deepcopy(FORCED)
    negotiate_submission(ready, payload, "solve")
    payload["solver_options"]["bem_backend"] = "cuda"
    with pytest.raises(WorkerCompatibilityError, match="no device"):
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize(
    "announcement",
    [
        True,
        {},
        {"precision": "float32"},
        {"precision": "float64", "backend_fallbacks": ["cpu"]},
        {"precision": "float64", "backend_fallbacks": {"metal": 1}},
    ],
)
def test_rejects_malformed_force_float64_announcement(ready, announcement):
    ready["force_float64"] = announcement
    with pytest.raises(WorkerCompatibilityError, match="force_float64"):
        validate_worker_ready(ready)


def continuous_rom_payload(payload):
    exterior_transducer_payload(payload)
    payload["compiled_system"]["regions"].append(
        {**copy.deepcopy(payload["compiled_system"]["regions"][0]), "id": "rom-air", "kind": "bounded_air"}
    )
    payload["solver_options"]["continuous_speaker_rom"] = {
        "band_hz": [20.0, 250.0],
        "max_rank": 64,
        "max_training": 8,
        "validation_count": 3,
    }
    payload["solver_options"]["phasor_convention"] = "exp(+i omega t)"
    return payload


def test_continuous_rom_requires_advertised_version(ready, payload):
    continuous_rom_payload(payload)
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2
    for versions in (None, [], [2]):
        old = copy.deepcopy(ready)
        if versions is None:
            old.pop("continuous_speaker_rom_versions")
        else:
            old["continuous_speaker_rom_versions"] = versions
        with pytest.raises(WorkerCompatibilityError, match="continuous_speaker_rom version 1"):
            negotiate_submission(old, payload, "solve")


def test_missing_rom_capability_keeps_ordinary_requests(ready, payload):
    ready.pop("continuous_speaker_rom_versions")
    assert negotiate_submission(ready, payload, "solve")["result_schema_version"] == 2


@pytest.mark.parametrize("versions", [None, {}, "1", [True], [1.0], [0], [-1], [1, "2"]])
def test_rejects_malformed_continuous_rom_announcements(ready, payload, versions):
    ready["continuous_speaker_rom_versions"] = versions
    with pytest.raises(WorkerCompatibilityError, match="continuous_speaker_rom_versions"):
        validate_worker_ready(ready)
    with pytest.raises(WorkerCompatibilityError, match="continuous_speaker_rom_versions"):
        negotiate_submission(ready, continuous_rom_payload(copy.deepcopy(payload)), "solve")


def test_unsupported_continuous_rom_request_never_reaches_worker(tmp_path, ready, payload):
    old = copy.deepcopy(ready)
    old.pop("continuous_speaker_rom_versions")
    worker, received = fake_worker(tmp_path, old)
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(continuous_rom_payload(copy.deepcopy(payload))))
    try:
        with pytest.raises(WorkerCompatibilityError, match="continuous_speaker_rom version 1"):
            worker.submit(path)
        assert not received.exists()
        path.write_text(json.dumps(payload))
        assert list(worker.submit(path))[-1]["type"] == "completed"
    finally:
        worker.terminate()


def uncoupled_rom_payload(payload, kind):
    payload["solver_options"]["continuous_speaker_rom"] = {
        "band_hz": [20.0, 250.0],
        "max_rank": 64,
        "max_training": 8,
        "validation_count": 3,
    }
    if kind == "interior_fem":
        payload["compiled_system"]["regions"][0]["kind"] = "bounded_air"
    return payload


@pytest.mark.parametrize("kind", ["exterior_bem", "interior_fem"])
def test_continuous_rom_requires_coupled_solve(ready, payload, kind):
    assert 1 in ready["continuous_speaker_rom_versions"]
    with pytest.raises(WorkerCompatibilityError, match=f"requires a coupled_fem_bem_lem solve, not '{kind}'"):
        negotiate_submission(ready, uncoupled_rom_payload(payload, kind), "solve")


@pytest.mark.parametrize("kind", ["exterior_bem", "interior_fem"])
def test_uncoupled_continuous_rom_request_never_reaches_worker(tmp_path, ready, payload, kind):
    worker, received = fake_worker(tmp_path, ready)
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(uncoupled_rom_payload(copy.deepcopy(payload), kind)))
    try:
        with pytest.raises(WorkerCompatibilityError, match="requires a coupled_fem_bem_lem solve"):
            worker.submit(path)
        assert not received.exists()
        path.write_text(json.dumps(continuous_rom_payload(copy.deepcopy(payload))))
        assert list(worker.submit(path))[-1]["type"] == "completed"
        command = json.loads(received.read_text())
        assert command["operation"] == "solve"
    finally:
        worker.terminate()


@pytest.mark.parametrize("convention", [None, "exp(-i omega t)"])
def test_continuous_rom_requires_positive_phasor(ready, payload, convention):
    assert "exp(-i omega t)" in ready["phasor_conventions"]
    continuous_rom_payload(payload)
    if convention is None:
        payload["solver_options"].pop("phasor_convention")
    else:
        payload["solver_options"]["phasor_convention"] = convention
    with pytest.raises(WorkerCompatibilityError, match=r"requires phasor convention 'exp\(\+i omega t\)'"):
        negotiate_submission(ready, payload, "solve")


def test_ordinary_requests_keep_negative_phasor_default(ready, payload):
    command = negotiate_submission(ready, payload, "solve")
    assert "phasor_convention" not in command
    assert "phasor_convention" not in payload["solver_options"]


@pytest.mark.parametrize("convention", [None, "exp(-i omega t)"])
def test_negative_phasor_rom_request_never_reaches_worker(tmp_path, ready, payload, convention):
    worker, received = fake_worker(tmp_path, ready)
    rom = continuous_rom_payload(copy.deepcopy(payload))
    if convention is None:
        rom["solver_options"].pop("phasor_convention")
    else:
        rom["solver_options"]["phasor_convention"] = convention
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(rom))
    try:
        with pytest.raises(WorkerCompatibilityError, match="requires phasor convention"):
            worker.submit(path)
        assert not received.exists()
        path.write_text(json.dumps(continuous_rom_payload(copy.deepcopy(payload))))
        assert list(worker.submit(path))[-1]["type"] == "completed"
        command = json.loads(received.read_text())
        assert command["phasor_convention"] == "exp(+i omega t)"
    finally:
        worker.terminate()


JCA_RIGID = {
    "model": "jca",
    "frame": "rigid",
    "porosity": 0.98,
    "flow_resistivity_pa_s_per_m2": 25000.0,
    "tortuosity": 1.02,
    "viscous_characteristic_length_m": 9.0e-5,
    "thermal_characteristic_length_m": 1.8e-4,
}
MATERIAL_CAPABILITIES = {"fem_region_material_models": "jca", "fem_region_material_frames": "rigid"}


def enable_porous_region(payload):
    region = payload["compiled_system"]["regions"][0]
    region["kind"] = "bounded_air"
    region["loss_model"] = copy.deepcopy(JCA_RIGID)
    return region


@pytest.mark.parametrize("capability", sorted(MATERIAL_CAPABILITIES))
@pytest.mark.parametrize("advertised", [None, [], ["air"], ["future_value"]])
def test_porous_material_requires_explicit_capability(ready, payload, capability, advertised):
    region = enable_porous_region(payload)
    if advertised is None:
        ready.pop(capability)
    else:
        ready[capability] = advertised
    with pytest.raises(WorkerCompatibilityError, match="region material"):
        negotiate_submission(ready, payload, "solve")
    region["loss_model"] = {"model": "air", "bulk_loss_factor": 0.1}
    negotiate_submission(ready, payload, "solve")


def test_air_materials_need_no_material_capability(ready, payload):
    for capability in MATERIAL_CAPABILITIES:
        ready.pop(capability)
    region = enable_porous_region(payload)
    for loss_model in ({}, {"bulk_loss_factor": 0.1}, {"model": "air"}):
        region["loss_model"] = loss_model
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize("capability", sorted(MATERIAL_CAPABILITIES))
def test_porous_capability_accepts_advertised_values_and_rejects_invalid_handshake(ready, payload, capability):
    enable_porous_region(payload)
    negotiate_submission(ready, payload, "solve")
    ready[capability] = MATERIAL_CAPABILITIES[capability]
    with pytest.raises(WorkerCompatibilityError, match=f"invalid {capability}"):
        negotiate_submission(ready, payload, "solve")


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "jcal", "static_thermal_permeability_m2": 2.0e-9},
        {"frame": "limp", "frame_density_kg_per_m3": 30.0},
    ],
)
def test_jcal_and_limp_need_their_own_capability_values(ready, payload, changes):
    region = enable_porous_region(payload)
    region["loss_model"].update(changes)
    negotiate_submission(ready, payload, "solve")
    ready["fem_region_material_models"] = ["air", "jca"]
    ready["fem_region_material_frames"] = ["rigid"]
    with pytest.raises(WorkerCompatibilityError, match="region material"):
        negotiate_submission(ready, payload, "solve")


def enable_coupled_porous_region(payload, backend):
    system = payload["compiled_system"]
    interior = copy.deepcopy(system["regions"][0])
    interior.update(id="region:fill", kind="bounded_air", loss_model=copy.deepcopy(JCA_RIGID))
    system["regions"].append(interior)
    payload["solver_options"]["bem_backend"] = backend
    return interior


@pytest.mark.parametrize("backend", ["rocm", "metal"])
def test_backend_can_withhold_porous_region_materials(ready, payload, backend):
    ready["backends"][backend] = {"available": True, "fem_region_material_models": ["air"]}
    interior = enable_coupled_porous_region(payload, backend)
    with pytest.raises(WorkerCompatibilityError, match=f"not qualified for backend {backend!r}"):
        negotiate_submission(ready, payload, "solve")
    interior["loss_model"] = {"model": "air", "bulk_loss_factor": 0.1}
    negotiate_submission(ready, payload, "solve")


def test_withheld_material_names_the_backends_the_worker_announces_for_it(ready, payload):
    # The suggestion comes from the worker's per-backend announcement, not from a client-side list.
    ready["backends"]["rocm"] = {"available": True, "fem_region_material_models": ["air"]}
    ready["backends"]["cuda"] = {"available": True, "fem_region_material_models": ["air"]}
    enable_coupled_porous_region(payload, "rocm")
    with pytest.raises(WorkerCompatibilityError, match=r"qualified on: cpu\.$"):
        negotiate_submission(ready, payload, "solve")
    ready["backends"]["cuda"] = {"available": True}
    with pytest.raises(WorkerCompatibilityError, match=r"qualified on: cpu, cuda\.$"):
        negotiate_submission(ready, payload, "solve")


def test_backend_without_material_list_falls_back_to_worker_list(ready, payload):
    ready["backends"]["cuda"] = {"available": True}
    enable_coupled_porous_region(payload, "cuda")
    negotiate_submission(ready, payload, "solve")


def test_interior_porous_solve_checks_the_cpu_backend_only(ready, payload):
    ready["backends"]["metal"] = {"available": True, "fem_region_material_models": ["air"]}
    enable_porous_region(payload)
    payload["solver_options"]["bem_backend"] = "metal"
    negotiate_submission(ready, payload, "solve")


def test_invalid_per_backend_material_list_is_rejected(ready, payload):
    ready["backends"]["cpu"]["fem_region_material_models"] = "jca"
    with pytest.raises(WorkerCompatibilityError, match="invalid cpu fem_region_material_models"):
        negotiate_submission(ready, payload, "solve")
