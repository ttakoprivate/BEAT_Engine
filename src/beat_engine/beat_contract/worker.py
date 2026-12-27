"""Engine-owned worker negotiation, independent of application models."""

from __future__ import annotations

from . import SYSTEM_RESULT_VERSION, SYSTEM_SOLVE_REQUEST_VERSION, region_material_model, validate_solve_request

WORKER_PROTOCOL_VERSION = 1
FIELD_ARRAY_VERSION = 1
CONTINUOUS_SPEAKER_ROM_VERSION = 1


class WorkerCompatibilityError(RuntimeError):
    """The running engine cannot satisfy the client's wire requirements."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WorkerCompatibilityError(f"Incompatible BEAT worker: {message}")


def validate_worker_ready(info: dict) -> None:
    _require(info.get("type") == "ready", "expected a ready announcement.")
    protocol = info.get("protocol")
    _require(isinstance(protocol, dict), "missing versioned handshake; update the engine worker.")
    _require(protocol.get("name") == "beat-worker", "unknown worker protocol.")
    _require(
        type(protocol.get("version")) is int and protocol["version"] == WORKER_PROTOCOL_VERSION,
        f"worker protocol version must be {WORKER_PROTOCOL_VERSION}.",
    )
    engine = info.get("engine")
    _require(
        isinstance(engine, dict)
        and engine.get("name") == "BEAT Engine"
        and isinstance(engine.get("version"), str)
        and bool(engine["version"]),
        "missing engine identity/version.",
    )
    contracts = info.get("contracts")
    _require(isinstance(contracts, dict), "missing contract versions.")
    for name in ("system_request", "compiled_system", "system_result", "field_array"):
        versions = contracts.get(name)
        _require(
            isinstance(versions, list)
            and bool(versions)
            and all(type(value) is int and value > 0 for value in versions),
            f"invalid {name} versions.",
        )
    for name in ("operations", "precisions", "solve_kinds"):
        values = info.get(name)
        _require(
            isinstance(values, list) and all(isinstance(value, str) and value for value in values),
            f"invalid {name} capabilities.",
        )
    if "exterior_component_kinds" in info:
        kinds = info["exterior_component_kinds"]
        _require(
            isinstance(kinds, list) and all(isinstance(kind, str) and bool(kind.strip()) for kind in kinds),
            "invalid exterior_component_kinds capabilities; expected a list of non-empty strings.",
        )
    for name in ("exterior_source_profiles", "coupled_exterior_source_profiles", "coupled_source_profiles"):
        if name in info:
            profiles = info[name]
            _require(
                isinstance(profiles, list)
                and all(isinstance(profile, str) and bool(profile.strip()) for profile in profiles),
                f"invalid {name} capabilities; expected a list of non-empty strings.",
            )
    for name in (
        "fem_wall_loss_models",
        "fem_wall_loss_scopes",
        "fem_region_material_models",
        "fem_region_material_frames",
    ):
        if name in info:
            values = info[name]
            _require(
                isinstance(values, list) and all(isinstance(value, str) and bool(value.strip()) for value in values),
                f"invalid {name} capabilities; expected a list of non-empty strings.",
            )
    if "continuous_speaker_rom_versions" in info:
        versions = info["continuous_speaker_rom_versions"]
        _require(
            isinstance(versions, list) and all(type(value) is int and value > 0 for value in versions),
            "invalid continuous_speaker_rom_versions capabilities; expected a list of positive integers.",
        )
    if "optional_output_quantities" in info:
        quantities = info["optional_output_quantities"]
        _require(
            isinstance(quantities, list)
            and all(isinstance(quantity, str) and bool(quantity.strip()) for quantity in quantities),
            "invalid optional_output_quantities capabilities; expected a list of non-empty strings.",
        )
    if "force_float64" in info:
        forced = info["force_float64"]
        _require(
            isinstance(forced, dict)
            and forced.get("precision") == "float64"
            and isinstance(forced.get("backend_fallbacks", {}), dict)
            and all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in forced.get("backend_fallbacks", {}).items()
            ),
            "invalid force_float64 announcement.",
        )
    backends = info.get("backends")
    _require(isinstance(backends, dict) and bool(backends), "missing backend availability.")
    for name, backend in backends.items():
        _require(isinstance(backend, dict) and type(backend.get("available")) is bool, f"invalid {name} availability.")
        _require(isinstance(backend.get("reason", ""), str), f"invalid {name} availability reason.")
        if "fem_region_material_models" in backend:
            models = backend["fem_region_material_models"]
            _require(
                isinstance(models, list) and all(isinstance(model, str) and bool(model.strip()) for model in models),
                f"invalid {name} fem_region_material_models capabilities; expected a list of non-empty strings.",
            )


def negotiate_submission(info: dict, request: dict, operation: str) -> dict:
    """Select the client's supported formats or fail before writing a command."""
    validate_worker_ready(info)
    # BLAB_FORCE_FLOAT64 on the worker (#26): it runs FP64 and substitutes backends without FP64
    # (Metal -> CPU), so the effective backend and precision are what must be available.
    forced = info.get("force_float64")
    fallbacks = forced.get("backend_fallbacks", {}) if forced is not None else {}
    _require(operation in info["operations"], f"operation {operation!r} is unavailable.")
    contracts = info["contracts"]
    command = {"protocol_version": WORKER_PROTOCOL_VERSION}
    if operation == "reclaim":
        return command
    if operation == "solve":
        validate_solve_request(request)
        if any(c["kind"] == "incident_plane_wave" for c in request["compiled_system"]["components"]):
            backend = request["solver_options"].get("bem_backend", "cpu")
            _require(
                backend in info.get("exterior_scattering_v1", []), f"exterior scattering v1 is unavailable on {backend}"
            )
            if request["solver_options"].get("symmetry") == "ground":
                _require(
                    backend in info.get("ground_scattering_v1", []), f"wall scattering is unavailable on {backend}"
                )
        if any(o["quantity"] == "exterior_absorbed_power" for o in request["outputs"]):
            _require(
                "exterior_absorbed_power" in info.get("optional_output_quantities", []),
                "exterior absorbed power is unavailable; update BEAT Engine.",
            )
        if any("mesh_data" in mesh for mesh in request["compiled_system"]["meshes"]):
            _require(1 in contracts.get("mesh_data", []), "mesh_data version 1 is unavailable; update BEAT Engine.")
        for name, version in (
            ("system_request", SYSTEM_SOLVE_REQUEST_VERSION),
            ("compiled_system", request["compiled_system"]["contract_version"]),
            ("system_result", SYSTEM_RESULT_VERSION),
        ):
            _require(version in contracts[name], f"{name} version {version} is unavailable.")
        command["result_schema_version"] = SYSTEM_RESULT_VERSION
        if any(output["quantity"] == "interface_average_normal_velocity" for output in request["outputs"]):
            _require(
                "interface_average_normal_velocity" in info.get("optional_output_quantities", []),
                "interface-average velocity output is unavailable; update BEAT Engine.",
            )
        if any(output["quantity"] == "interface_radiated_pressure" for output in request["outputs"]):
            _require(
                "interface_radiated_pressure" in info.get("optional_output_quantities", []),
                "interface radiation output is unavailable; update BEAT Engine.",
            )
        if any(output["quantity"] == "radiation_impedance_matrix" for output in request["outputs"]):
            _require(
                "radiation_impedance_matrix" in info.get("optional_output_quantities", []),
                "radiation_impedance_matrix output is unavailable; update BEAT Engine.",
            )
        for boundary in request["compiled_system"]["boundaries"]:
            model = boundary["parameters"].get("thermoviscous_wall_losses", "off")
            if model != "off":
                _require(
                    "boundary" in info.get("fem_wall_loss_scopes", []),
                    "thermoviscous wall loss model requires boundary assignment support; update BEAT Engine.",
                )
                _require(
                    model in info.get("fem_wall_loss_models", []),
                    f"thermoviscous wall loss model {model!r} is unavailable; update BEAT Engine.",
                )
        for region in request["compiled_system"]["regions"]:
            loss_model = region["loss_model"]
            model = region_material_model(loss_model)
            if model == "air":
                continue
            _require(
                model in info.get("fem_region_material_models", []),
                f"region material model {model!r} is unavailable; update BEAT Engine.",
            )
            _require(
                loss_model["frame"] in info.get("fem_region_material_frames", []),
                f"region material frame {loss_model['frame']!r} is unavailable; update BEAT Engine.",
            )
        options = request["solver_options"]
        kinds = {region["kind"] for region in request["compiled_system"]["regions"]}
        kind = (
            "interior_fem"
            if "unbounded_air" not in kinds
            else "exterior_bem"
            if "bounded_air" not in kinds
            else "coupled_fem_bem_lem"
        )
        _require(kind in info["solve_kinds"], f"solve kind {kind!r} is unavailable.")
        if "continuous_speaker_rom" in options:
            # The engine trains the ROM only on the coupled path; interior and exterior solves
            # return earlier and would complete without it, as would older workers that ignore
            # unknown solver options.
            _require(
                kind == "coupled_fem_bem_lem",
                f"continuous_speaker_rom requires a coupled_fem_bem_lem solve, not {kind!r}.",
            )
            _require(
                CONTINUOUS_SPEAKER_ROM_VERSION in info.get("continuous_speaker_rom_versions", []),
                f"continuous_speaker_rom version {CONTINUOUS_SPEAKER_ROM_VERSION} is unavailable; "
                "update BEAT Engine and restart the worker.",
            )
            # The ROM trainer accepts only exp(+i omega t); unlike ordinary solves it has no
            # negative-phasor path, so the effective convention (including the default) is checked
            # here instead of letting the worker abort after accepting the job.
            rom_convention = options.get("phasor_convention", "exp(-i omega t)")
            _require(
                rom_convention == "exp(+i omega t)",
                f"continuous_speaker_rom requires phasor convention 'exp(+i omega t)', not {rom_convention!r}.",
            )
        for component in request["compiled_system"]["components"]:
            if kind == "exterior_bem":
                _require(
                    component["kind"] in info.get("exterior_component_kinds", ["ideal_velocity_source"]),
                    f"exterior component kind {component['kind']!r} is unavailable; update the engine worker.",
                )
            if component["kind"] != "ideal_velocity_source":
                continue
            profile = component["parameters"].get("motion_profile", "uniform_normal")
            if profile != "uniform_normal":
                system = request["compiled_system"]
                exterior_ids = {region["id"] for region in system["regions"] if region["kind"] == "unbounded_air"}
                boundaries = {boundary["id"]: boundary for boundary in system["boundaries"]}
                exterior_only = bool(component["boundary_ids"]) and all(
                    boundaries[boundary_id]["region_id"] in exterior_ids for boundary_id in component["boundary_ids"]
                )
                _require(
                    kind != "interior_fem",
                    "rigid-translation ideal sources require exterior or coupled boundary assignments.",
                )
                capability = (
                    ("coupled_exterior_source_profiles" if exterior_only else "coupled_source_profiles")
                    if kind == "coupled_fem_bem_lem"
                    else "exterior_source_profiles"
                )
                _require(
                    profile in info.get(capability, ["uniform_normal"]),
                    f"{kind} exterior source profile {profile!r} is unavailable; update BEAT Engine and restart the worker.",
                )
        if "cancel_path" in request:
            _require(info.get("cancellation") == "marker_file", "marker-file cancellation is unavailable.")
        default_precision = "float32" if kind == "exterior_bem" else "float64"
        # Interior FEM uses CPU independently of the exterior BEM option.
        backend_name = "cpu" if kind == "interior_fem" else str(options.get("bem_backend", "cpu")).lower()
        backend_name = fallbacks.get(backend_name, backend_name)
    elif operation == "bem_field":
        _require(FIELD_ARRAY_VERSION in contracts["field_array"], "field array version 1 is unavailable.")
        _require(
            type(request.get("binary_array_schema_version")) is int
            and request["binary_array_schema_version"] == FIELD_ARRAY_VERSION,
            "field request requires binary array version 1.",
        )
        command["field_array_schema_version"] = FIELD_ARRAY_VERSION
        options = request
        default_precision = "float32"
        backend_name = str(options.get("bem_backend", "cpu")).lower()
        backend_name = fallbacks.get(backend_name, backend_name)
        quantity = request.get("field_quantity", "pressure")
        if quantity != "pressure":
            capabilities = info.get("field_quantities", {})
            _require(isinstance(capabilities, dict), "invalid field_quantities announcement")
            quantities = capabilities.get(backend_name, [])
            _require(isinstance(quantities, list), "invalid field_quantities announcement")
            _require(
                quantity in quantities,
                f"field quantity {quantity!r} is unavailable on {backend_name}; update the engine worker.",
            )
    else:
        raise WorkerCompatibilityError(f"Unsupported client operation: {operation}")
    precision = str(options.get("precision", default_precision)).lower()
    convention = options.get("phasor_convention", "exp(-i omega t)")
    _require(
        convention in info.get("phasor_conventions", ["exp(-i omega t)"]),
        f"phasor convention {convention!r} is unavailable; update the engine worker.",
    )
    if "phasor_convention" in options:
        command["phasor_convention"] = convention
    if operation == "solve" and kind != "exterior_bem":
        precision = {"complex64": "float32", "complex128": "float64"}.get(precision, precision)
    _require(precision in info["precisions"], f"precision {precision!r} is unavailable.")
    if forced is not None:
        _require("float64" in info["precisions"], "precision 'float64' is unavailable.")
    backend = info["backends"].get(backend_name, {})
    _require(
        backend.get("available") is True,
        f"backend {backend_name!r} is unavailable: {backend.get('reason', 'not advertised by this worker')}",
    )
    _require(
        convention in backend.get("phasor_conventions", info.get("phasor_conventions", ["exp(-i omega t)"])),
        f"phasor convention {convention!r} is not qualified for backend {backend_name!r}.",
    )
    if operation == "solve":
        # A backend may qualify fewer region materials than the worker parses (the worker
        # announces which, per backend); it falls back to the worker list.
        for region in request["compiled_system"]["regions"]:
            model = region_material_model(region["loss_model"])
            if model == "air" or model in _backend_region_material_models(info, backend):
                continue
            qualifying = [
                name
                for name, candidate in info.get("backends", {}).items()
                if model in _backend_region_material_models(info, candidate)
            ]
            _require(
                False,
                f"region material model {model!r} (region {region['id']!r}) is not qualified for backend "
                f"{backend_name!r}; it is qualified on: {', '.join(qualifying) or 'no backend'}.",
            )
    return command


def _backend_region_material_models(info: dict, backend: dict) -> list:
    return backend.get("fem_region_material_models", info.get("fem_region_material_models", ["air"]))


def validate_worker_event(event: dict) -> None:
    """Reject a negotiated worker that sends a different result representation."""
    if event.get("type") == "result":
        result = event.get("result")
        _require(
            isinstance(result, dict)
            and type(result.get("schema_version")) is int
            and result["schema_version"] == SYSTEM_RESULT_VERSION,
            f"response must use selected system_result version {SYSTEM_RESULT_VERSION}.",
        )
    elif event.get("type") == "field_result":
        _require(isinstance(event.get("values_binary"), dict), "response must use selected binary field array format.")
