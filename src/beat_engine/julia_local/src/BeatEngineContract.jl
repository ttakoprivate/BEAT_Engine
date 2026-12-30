module BeatEngineContract

using JSON
include(joinpath(@__DIR__, "BeatEngineMeshData.jl"))
using .BeatEngineMeshData
include(joinpath(@__DIR__, "BeatEngineProvenance.jl"))
using .BeatEngineProvenance

export validate_system_request, worker_ready, validate_worker_submission

# The same engine-owned schema is loaded by the standalone Python validator.
# JSON inputs must invalidate compiled bundles just like included Julia sources.
include_dependency(joinpath(@__DIR__, "..", "..", "beat_contract", "system-v1.schema.json"))
include_dependency(joinpath(@__DIR__, "..", "..", "beat_contract", "worker-v1.json"))
const SCHEMA = JSON.parsefile(joinpath(@__DIR__, "..", "..", "beat_contract", "system-v1.schema.json"))
const WORKER = JSON.parsefile(joinpath(@__DIR__, "..", "..", "beat_contract", "worker-v1.json"))

function worker_ready(backends)
    info = deepcopy(WORKER)
    info["backends"] = backends
    merge!(info["engine"], engine_identity())
    info["runtime"] = runtime_identity()
    return info
end

function validate_worker_submission(submission)
    submission isa AbstractDict || error("BEAT worker command must be an object.")
    version = get(submission, "protocol_version", nothing)
    version isa Integer && !(version isa Bool) && version == WORKER["protocol"]["version"] ||
        error("Incompatible BEAT worker protocol; client must select protocol version 1.")
    convention = get(submission, "phasor_convention", "exp(-i omega t)")
    convention in WORKER["phasor_conventions"] || error("Unsupported phasor convention: $convention")
    operation = get(submission, "operation", nothing)
    (operation == "reclaim" || operation in WORKER["operations"]) || error("Unsupported BEAT worker operation: $operation")
    operation == "reclaim" && return nothing
    request = get(submission, "request", nothing)
    inline = get(submission, "request_inline", nothing)
    if inline !== nothing
        operation == "solve" && request === nothing && inline isa AbstractDict || error("Invalid inline worker submission.")
    else
        request isa AbstractString && !isempty(request) || error("BEAT worker command requires a request filename.")
    end
    field, contract = operation == "solve" ? ("result_schema_version", "system_result") : ("field_array_schema_version", "field_array")
    selected = get(submission, field, nothing)
    selected isa Integer && !(selected isa Bool) && selected in WORKER["contracts"][contract] ||
        error("Unsupported BEAT worker $field; select an advertised version.")
    return nothing
end

fail(path, message) = error("BEAT contract $path: $message")

function finite_json(value, path)
    if value === nothing || value isa AbstractString || value isa Bool || value isa Integer
        return
    elseif value isa Real && isfinite(value)
        return
    elseif value isa AbstractVector
        for (i, item) in enumerate(value)
            finite_json(item, "$path[$(i - 1)]")
        end
    elseif value isa AbstractDict && all(key isa AbstractString for key in keys(value))
        for (key, item) in value
            finite_json(item, "$path.$key")
        end
    else
        fail(path, "must contain finite JSON values")
    end
end

function matches(value, kind)
    kind == "object" && return value isa AbstractDict
    kind == "array" && return value isa AbstractVector
    kind == "string" && return value isa AbstractString
    kind == "null" && return value === nothing
    number = value isa Real && !(value isa Bool)
    kind == "number" && return number
    kind == "integer" && return number && isinteger(value)
    error("Unknown BEAT schema type: $kind")
end

function validate(value, schema, path)
    if haskey(schema, "\$ref")
        schema = SCHEMA["\$defs"][replace(schema["\$ref"], "#/\$defs/" => "")]
    end
    kinds = get(schema, "type", [])
    kinds = kinds isa AbstractString ? [kinds] : kinds
    isempty(kinds) || any(matches(value, kind) for kind in kinds) || fail(path, "unexpected JSON type")
    haskey(schema, "const") && value != schema["const"] && fail(path, "unsupported version")
    haskey(schema, "enum") && !(value in schema["enum"]) && fail(path, "unsupported enum value")
    if value isa AbstractDict
        for key in get(schema, "required", [])
            haskey(value, key) || fail("$path.$key", "required field is missing")
        end
        properties = get(schema, "properties", Dict())
        for (key, item) in value
            if haskey(properties, key)
                validate(item, properties[key], "$path.$key")
            elseif get(schema, "additionalProperties", true) === false
                fail("$path.$key", "unknown field; use metadata/options for extensions")
            end
        end
    elseif value isa AbstractVector
        get(schema, "minItems", 0) <= length(value) <= get(schema, "maxItems", Inf) || fail(path, "invalid array length")
        if haskey(schema, "items")
            for (i, item) in enumerate(value)
                validate(item, schema["items"], "$path[$(i - 1)]")
            end
        end
    elseif value isa AbstractString
        length(value) >= get(schema, "minLength", 0) || fail(path, "string is empty")
    elseif value isa Real && !(value isa Bool)
        haskey(schema, "minimum") && value < schema["minimum"] && fail(path, "below minimum")
        haskey(schema, "exclusiveMinimum") && value <= schema["exclusiveMinimum"] && fail(path, "must exceed minimum")
    end
end

function unique_ids(values, path)
    length(values) == length(Set(values)) || fail(path, "duplicate identifiers")
end

function references(values, available, path)
    unique_ids(values, path)
    for value in values
        haskey(available, value) || fail(path, "unknown reference $value")
    end
end

function source_profile_version(system)
    system["contract_version"] >= 2 && return nothing
    for component in system["components"]
        component["kind"] == "ideal_velocity_source" || continue
        parameters = component["parameters"]
        haskey(parameters, "motion_profile") || haskey(parameters, "motion_axis") || continue
        fail("compiled_system.components.$(component["id"]).parameters",
            "source motion profiles require compiled-system contract version 2")
    end
    return nothing
end

const scattering_pressures = ("exterior_scattered_pressure", "exterior_total_pressure")
function scattering_contract(request)
    system = request["compiled_system"]
    components = system["components"]
    active = any(c["kind"] == "incident_plane_wave" for c in components)
    for c in components
        (c["kind"] == "incident_plane_wave") == isempty(c["boundary_ids"]) ||
            fail("component.boundary_ids", "only plane waves have no attached boundary")
    end
    for port in system["excitation_ports"]
        (port["kind"] == "incident_pressure") == active || fail("port.kind", "incompatible incident pressure port")
    end
    if active
        system["contract_version"] == 3 && length(system["regions"]) == 1 &&
            only(system["regions"])["kind"] == "unbounded_air" && isempty(system["interfaces"]) ||
            fail("compiled_system", "plane waves require contract 3 and a single exterior region")
        for c in components
            c["kind"] == "incident_plane_wave" || fail("component.kind", "plane waves require stationary scatterers")
            params = c["parameters"]
            validate(params, SCHEMA["\$defs"]["scattering_wave"], "component.parameters")
            abs(hypot(params["direction"]...) - 1) <= 1e-6 || fail("direction", "expected unit propagation vector")
        end
        groups = Set()
        for b in system["boundaries"]
            key = (b["group"]["mesh_id"], b["group"]["tag"])
            params = b["parameters"]
            !(key in groups) && b["kind"] == "rigid" && all(==("wall_impedance"), keys(params)) ||
                fail("boundary", "expected a unique stationary rigid or Miki surface group")
            push!(groups, key)
            haskey(params, "wall_impedance") && validate(params["wall_impedance"], SCHEMA["\$defs"]["scattering_wall"], "boundary.wall_impedance")
        end
        options = request["solver_options"]
        get(options, "bem_backend", "cpu") in ("cpu", "cuda") && get(options, "symmetry", "off") in ("off", "ground") &&
            get(options, "burton_miller_assembly", "direct_system") == "direct_system" ||
            fail("solver_options", "scattering requires direct CPU or CUDA assembly with off or ground symmetry")
    end
    for output in request["outputs"]
        if output["quantity"] == "exterior_absorbed_power"
            active && isempty(output["target_ids"]) && isempty(output["options"]) ||
                fail("outputs", "exterior_absorbed_power requires plane waves, empty target_ids and empty options")
            continue
        end
        active == (output["quantity"] in scattering_pressures) || fail("output.quantity", "plane waves require explicit scattered or total pressure")
        if active
            isempty(output["target_ids"]) || fail("output.target_ids", "scattering receivers are specified by points_m")
            validate(output["options"], SCHEMA["\$defs"]["scattering_receivers"], "output.options")
        end
    end
end

function component_support(system)
    exterior = !any(region["kind"] == "bounded_air" for region in system["regions"])
    for component in system["components"]
        path = "compiled_system.components.$(component["id"])"
        component["kind"] == "passive_radiator" && fail(path, "passive_radiator is not implemented")
        exterior && component["kind"] == "electrodynamic_transducer" && system["contract_version"] != 3 &&
            fail(path, "exterior electrodynamic_transducer requires compiled-system contract version 3")
    end
    return nothing
end

function impedance_outputs(request)
    system = request["compiled_system"]
    excited = Set(port["component_id"] for port in system["excitation_ports"]
        if port["id"] in request["excitation_port_ids"])
    components = Dict(component["id"] => component for component in system["components"])
    exterior = !any(region["kind"] == "bounded_air" for region in system["regions"])
    options = request["solver_options"]
    if haskey(options, "transducer_reference_voltage_v")
        voltage = options["transducer_reference_voltage_v"]
        voltage isa Real && !(voltage isa Bool) && isfinite(voltage) && voltage > 0 ||
            fail("request.solver_options.transducer_reference_voltage_v",
                "transducer_reference_voltage_v must be finite and positive")
    end
    if exterior && any(component["kind"] == "electrodynamic_transducer" for component in values(components))
        lowercase(String(get(options, "bem_backend", "cpu"))) == "metal" &&
            lowercase(String(get(options, "precision", "float32"))) == "float64" &&
            fail("request.solver_options.bem_backend",
                "exterior electrodynamic_transducers cannot use Metal: float64 BEM is unsupported; use CPU")
        lowercase(strip(String(get(options, "symmetry", "off")))) in ("off", "ground", "x", "xy") ||
            fail("request.solver_options.symmetry", "exterior electrodynamic_transducers support only off, ground, x and xy symmetry")
    end
    for output in request["outputs"]
        quantity = output["quantity"]
        if quantity == "radiation_impedance_matrix"
            exterior && all(component["kind"] in ("ideal_velocity_source", "electrodynamic_transducer") for component in values(components)) ||
                fail("request.outputs", "radiation_impedance_matrix requires an exterior system with supported component kinds")
            targets = output["target_ids"]
            references(targets, components, "request.outputs.target_ids")
            all(target in excited || components[target]["kind"] == "electrodynamic_transducer" for target in targets) ||
                fail("request.outputs.target_ids", "radiation_impedance_matrix targets must be excited")
        elseif quantity == "radiation_impedance" && exterior
            all(id in excited for (id, component) in components if component["kind"] == "ideal_velocity_source") || fail("request.outputs",
                "radiation_impedance requires every compiled component to be excited; radiator axis remains compiled component order")
        end
    end
    return nothing
end

# Region materials (loss_model). A loss model without "model" is legacy air.
# Porous models list required SI parameters with their admissible range (`high=nothing`:
# unbounded); frames list their extra parameters. Keep in sync with beat_contract/__init__.py.
const POROUS_PARAMETERS = Dict(
    "porosity" => (low=0.0, high=1.0, low_inclusive=false),
    "flow_resistivity_pa_s_per_m2" => (low=0.0, high=nothing, low_inclusive=false),
    "tortuosity" => (low=1.0, high=nothing, low_inclusive=true),
    "viscous_characteristic_length_m" => (low=0.0, high=nothing, low_inclusive=false),
    "thermal_characteristic_length_m" => (low=0.0, high=nothing, low_inclusive=false),
    "static_thermal_permeability_m2" => (low=0.0, high=nothing, low_inclusive=false),
    "frame_density_kg_per_m3" => (low=0.0, high=nothing, low_inclusive=false),
)
const JCA_PARAMETERS = ["porosity", "flow_resistivity_pa_s_per_m2", "tortuosity",
                        "viscous_characteristic_length_m", "thermal_characteristic_length_m"]
const REGION_MATERIAL_MODELS = Dict(
    "air" => String[],
    "jca" => JCA_PARAMETERS,
    "jcal" => [JCA_PARAMETERS; "static_thermal_permeability_m2"],
)
const REGION_MATERIAL_FRAMES = Dict("rigid" => String[], "limp" => ["frame_density_kg_per_m3"])
const POROUS_BOUNDARY_KINDS = ("rigid", "moving", "interface", "unused")

json_number(value) = value isa Real && !(value isa Bool)
region_material_model(loss_model) = get(loss_model, "model", "air")

function region_material(region)
    path = "region $(region["id"]).loss_model"
    loss_model = region["loss_model"]
    haskey(loss_model, "thermoviscous_wall_losses") &&
        fail(path, "assign thermoviscous wall losses to boundary parameters")
    model = get(loss_model, "model", "air")
    model isa AbstractString && haskey(REGION_MATERIAL_MODELS, model) ||
        fail(path, "model $(repr(model)) is not one of $(sort(collect(keys(REGION_MATERIAL_MODELS))))")
    allowed = Set(["model"])
    if model == "air"
        push!(allowed, "bulk_loss_factor")
        factor = get(loss_model, "bulk_loss_factor", 0.0)
        json_number(factor) && 0 <= factor <= 1 ||
            fail(path, "bulk_loss_factor must be a number between 0 and 1")
    else
        region["kind"] == "bounded_air" || fail(path, "porous model $(repr(model)) requires a bounded region")
        frame = get(loss_model, "frame", nothing)
        frame isa AbstractString && haskey(REGION_MATERIAL_FRAMES, frame) ||
            fail(path, "frame $(repr(frame)) is not one of $(sort(collect(keys(REGION_MATERIAL_FRAMES))))")
        push!(allowed, "frame")
        for key in vcat(REGION_MATERIAL_MODELS[model], REGION_MATERIAL_FRAMES[frame])
            push!(allowed, key)
            (; low, high, low_inclusive) = POROUS_PARAMETERS[key]
            value = get(loss_model, key, nothing)
            json_number(value) && (low_inclusive ? value >= low : value > low) &&
                (high === nothing || value <= high) ||
                fail(path, "$key must be a number $(low_inclusive ? ">=" : ">") $low" *
                     (high === nothing ? "" : " and <= $high"))
        end
    end
    unknown = sort([key for key in keys(loss_model) if !(key in allowed)])
    isempty(unknown) || fail(path, "unknown $model material keys: $(join(unknown, ", "))")
    return nothing
end

function porous_boundary(boundary)
    parameters = boundary["parameters"]
    boundary["kind"] in POROUS_BOUNDARY_KINDS &&
        get(parameters, "thermoviscous_wall_losses", "off") == "off" &&
        !haskey(parameters, "wall_impedance") ||
        fail("boundary $(boundary["id"])",
             "porous regions allow only rigid, moving, interface or unused boundaries " *
             "without thermoviscous wall losses or wall impedance")
    return nothing
end

function graph(system)
    validate_mesh_sources(system)
    collections = Dict()
    for name in ("meshes", "regions", "boundaries", "interfaces", "components", "excitation_ports")
        unique_ids([item["id"] for item in system[name]], "compiled_system.$name")
        collections[name] = Dict(item["id"] => item for item in system[name])
    end
    meshes, regions, boundaries, components = (collections[key] for key in ("meshes", "regions", "boundaries", "components"))
    for region in values(regions)
        region_material(region)
        references(region["mesh_ids"], meshes, "region $(region["id"]).mesh_ids")
        for group in region["volume_groups"]
            group["mesh_id"] in region["mesh_ids"] && group["dimension"] == 3 || fail("volume_groups", "must reference a volume group on a region mesh")
        end
    end
    for boundary in values(boundaries)
        references([boundary["region_id"]], regions, "boundary $(boundary["id"]).region_id")
        region_material_model(regions[boundary["region_id"]]["loss_model"]) == "air" || porous_boundary(boundary)
        if get(boundary["parameters"], "thermoviscous_wall_losses", "off") != "off" && (
            regions[boundary["region_id"]]["kind"] != "bounded_air" ||
            boundary["kind"] != "rigid" || haskey(boundary["parameters"], "wall_impedance") ||
            any(boundary["id"] in c["boundary_ids"] for c in values(components)))
            fail("boundary.parameters", "thermoviscous wall losses require an unlined, stationary rigid wall in bounded air")
        end
        group = boundary["group"]
        group["mesh_id"] in regions[boundary["region_id"]]["mesh_ids"] && group["dimension"] == 2 || fail("boundary.group", "must reference a surface group on a region mesh")
    end
    for component in values(components)
        references(component["boundary_ids"], boundaries, "component $(component["id"]).boundary_ids")
    end
    for port in values(collections["excitation_ports"])
        references([port["component_id"]], components, "port $(port["id"]).component_id")
    end
    for interface in values(collections["interfaces"])
        references([interface["bounded_boundary_id"], interface["unbounded_boundary_id"]], boundaries, "interface $(interface["id"])")
        topology = interface["topology"]
        length(topology["fem_vertex_indices"]) == length(topology["fem_to_bem_vertex_indices"]) || fail("topology", "vertex mapping lengths differ")
        length(Set(length(topology[key]) for key in ("fem_face_indices", "bem_face_indices", "normal_sign"))) == 1 || fail("topology", "face mapping lengths differ")
    end
end

function validate_system_request(request)
    finite_json(request, "request")
    validate(request, SCHEMA["\$defs"]["solve_request"], "request")
    source_profile_version(request["compiled_system"])
    graph(request["compiled_system"])
    component_support(request["compiled_system"])
    references(request["excitation_port_ids"], Dict(port["id"] => port for port in request["compiled_system"]["excitation_ports"]), "request.excitation_port_ids")
    unique_ids([output["id"] for output in request["outputs"]], "request.outputs")
    scattering_contract(request)
    impedance_outputs(request)
    return nothing
end

end # module
