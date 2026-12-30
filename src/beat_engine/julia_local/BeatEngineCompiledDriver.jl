#!/usr/bin/env julia

using Base64, JSON, LinearAlgebra, SparseArrays, StaticArrays, Statistics

include(joinpath(@__DIR__, "src", "BeatEngineContract.jl"))
using .BeatEngineContract
include(joinpath(@__DIR__, "src", "BeatEngineWorkerCleanup.jl"))
using .BeatEngineWorkerCleanup

include(joinpath(@__DIR__, "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "src", "BeatEngineForceFloat64.jl"))
using .BeatEngineForceFloat64
include(joinpath(@__DIR__, "compiled_ground_contract.jl"))
include(joinpath(@__DIR__, "exterior_lumped_network.jl"))
include(joinpath(@__DIR__, "src", "BeatEngineCoupled.jl"))
using .BeatEngineCoupled
include(joinpath(@__DIR__, "src", "BeatEngineCoupledCondensed.jl"))
using .BeatEngineCoupledCondensed
include(joinpath(@__DIR__, "src", "BeatEngineSpeakerRom.jl"))
using .BeatEngineSpeakerRom
include(joinpath(@__DIR__, "fem_regions.jl"))

include(joinpath(@__DIR__, "src", "BeatEngineInterfaceVelocity.jl"))
using .BeatEngineInterfaceVelocity
include(joinpath(@__DIR__, "src", "BeatEngineInterfaceRadiation.jl"))
using .BeatEngineInterfaceRadiation
include(joinpath(@__DIR__, "exterior_rhs_policy.jl"))
include(joinpath(@__DIR__, "exterior_scattering.jl"))

include(joinpath(@__DIR__, "continuous_speaker_rom.jl"))

const DEFAULT_TRANSDUCER_REFERENCE_VOLTAGE_V = 2.83
const RUN_MESH_PROVENANCE = Ref{Any}([])
const COMPILED_WORKER_LOAD = Ref{Any}(nothing)
# Measurement hooks for offline validation scripts (roadmap step 4, scripts/step4_indicator_request.jl).
# Both are `nothing` in the worker and never change a result. CONDENSED_MODEL_HOOK receives the coupled
# model once, before the cache is prepared; CONDENSED_SOLVED_HOOK receives each solved frequency of the
# condensed solver while its system is still alive.
const CONDENSED_MODEL_HOOK = Ref{Any}(nothing)
const CONDENSED_SOLVED_HOOK = Ref{Any}(nothing)

# What the entry point loaded, reported in the ready announcement and result diagnostics.
# One constructor (and one concrete Dict type) for `coupled_solver.jl` and the precompile
# workload, so the cached JSON writer is the one a worker uses.
function compiled_worker_load(requested, loaded, fallback_reason)
    return Dict{String,Union{Nothing,String}}(
        "requested_bundle" => requested === nothing ? nothing : String(requested),
        "loaded_bundle" => loaded === nothing ? nothing : String(nameof(loaded)),
        "driver_mode" => loaded === nothing ? "source" : "bundle",
        "fallback_reason" => fallback_reason,
    )
end

function record_result_provenance!(result, request)
    diagnostics = result["diagnostics"]
    diagnostics["phasor_convention"] = phasor_convention()
    diagnostics["compiled_worker"] = COMPILED_WORKER_LOAD[]
    backend = get(diagnostics, "bem_backend", get(diagnostics, "linear_backend", nothing))
    device, device_error = try
        accelerator = backend == "cuda" ? BeatEngineCore.CUDA_MODULE : backend == "rocm" ? BeatEngineCore.AMDGPU_MODULE :
                      backend == "metal" ? BeatEngineCore.METAL_MODULE : nothing
        (backend == "cpu" ? Sys.CPU_NAME : accelerator === nothing ? nothing : string(accelerator.device()), nothing)
    catch exception
        (nothing, sprint(showerror, exception))
    end
    diagnostics["engine_provenance"] = Dict(
        "schema_version" => 1,
        "engine" => merge(deepcopy(BeatEngineContract.WORKER["engine"]), BeatEngineContract.BeatEngineProvenance.engine_identity()),
        "runtime" => BeatEngineContract.BeatEngineProvenance.runtime_identity(),
        "execution" => Dict("backend" => backend, "device" => device, "device_query_error" => device_error,
            "precision" => get(diagnostics, "precision", nothing), "solver_options" => deepcopy(request["solver_options"])),
        "meshes" => deepcopy(RUN_MESH_PROVENANCE[]),
        "region_materials" => region_materials_provenance(request),
    )
    return result
end

const BEM_FIELD_EVALUATION_CACHES = Dict{String,Any}()
const BEM_FIELD_EVALUATION_CACHE_ORDER = String[]
const MAX_BEM_FIELD_EVALUATION_CACHES = Int(BeatEngineContract.WORKER["field_cache"]["max_entries"])
"""
Coupled outputs computed from BEM pressure and flux, interface pressure and flux, diaphragm
velocity and voice-coil current only, never from interior FEM pressure. The only ones for which
`BLAB_COUPLED_DEMAND_RECONSTRUCTION` may skip the condensed interior back substitution; anything
not listed keeps it.
"""
const INTERIOR_FREE_COUPLED_OUTPUTS = Set([
    "exterior_pressure",
    "bem_boundary_pressure",
    "bem_boundary_neumann",
    "interface_average_normal_velocity",
    "interface_radiated_pressure",
    "interface_normal_derivative",
    "diaphragm_velocity",
    "voice_coil_current",
])

const SPEAKER_ROM_QUANTITIES = Set([
    "speaker_rom_k",
    "speaker_rom_c",
    "speaker_rom_d",
    "speaker_rom_b",
    "speaker_rom_e",
    "speaker_rom_velocity",
    "speaker_rom_current",
    "speaker_rom_velocity_drive",
    "speaker_rom_current_drive",
])

function speaker_interior_state_layout(system)
    # ROM state includes the retained pressure and interface flux even when the
    # production solve has eliminated them from its unknown vector.
    gamma_count = length(system.retained_fem_vertices)
    interface_count = size(system.interface_operators.fem_trace, 1)
    transducer_count = length(system.transducers)
    gamma_range = 1:gamma_count
    flux_range = (gamma_count + 1):(gamma_count + interface_count)
    mechanical_range = transducer_count == 0 ?
                       (1:0) :
                       ((last(flux_range) + 1):(last(flux_range) + transducer_count))
    electrical_range = transducer_count == 0 ?
                       (1:0) :
                       ((last(mechanical_range) + 1):(last(mechanical_range) + transducer_count))
    return (
        gamma_range=gamma_range,
        flux_range=flux_range,
        mechanical_range=mechanical_range,
        electrical_range=electrical_range,
        state_count=gamma_count + interface_count + 2 * transducer_count,
    )
end

function speaker_interior_state_matrix(system)
    system.formulation == :fem_interface_condensed || error(
        "Speaker ROM construction requires the FEM-interface-condensed formulation.",
    )
    condensation = system.condensation
    hasproperty(condensation, :transducer_condensed) && condensation.transducer_condensed && error(
        "Speaker ROM construction needs transducer surfaces in the retained Schur block; " *
        "build with transducer_condensation=false or set BLAB_COUPLED_TRANSDUCER_CONDENSATION=off.",
    )
    schur = if hasproperty(condensation, :schur)
        condensation.schur
    elseif hasproperty(condensation, :device_schur)
        Array(condensation.device_schur)
    else
        error("Speaker ROM construction requires a retained FEM Schur complement.")
    end
    T = system.scalar_type
    layout = speaker_interior_state_layout(system)
    retained = system.retained_fem_vertices
    interface_operators = system.interface_operators
    transducer_operators = system.transducer_operators
    normal_derivative_scale = neumann_scale(system.density, system.omega)

    k_matrix = zeros(Complex{T}, layout.state_count, layout.state_count)
    k_matrix[layout.gamma_range, layout.gamma_range] .= Complex{T}.(schur)
    k_matrix[layout.gamma_range, layout.flux_range] .= -Complex{T}.(
        Matrix(interface_operators.fem_load[retained, :]),
    )
    k_matrix[layout.flux_range, layout.gamma_range] .= Complex{T}.(
        Matrix(interface_operators.fem_trace[:, retained]),
    )
    if !isempty(system.transducers)
        k_matrix[layout.gamma_range, layout.mechanical_range] .=
            -normal_derivative_scale .* Complex{T}.(
                Matrix(transducer_operators.fem_surface[retained, :]),
            )
        k_matrix[layout.mechanical_range, layout.gamma_range] .= -Complex{T}.(
            transpose(Matrix(transducer_operators.fem_force[retained, :])),
        )
        mechanical = Complex{T}[
            BeatEngineCoupled.mechanical_impedance(
                transducer,
                system.omega,
                system.density,
                system.wavenumber == zero(T) ? one(T) : system.omega / system.wavenumber,
            ) for transducer in system.transducers
        ]
        electrical = Complex{T}[
            BeatEngineCoupled.electrical_impedance(transducer, system.omega)
            for transducer in system.transducers
        ]
        force_factor = Complex{T}[transducer.bl_n_per_a for transducer in system.transducers]
        k_matrix[layout.mechanical_range, layout.mechanical_range] .=
            Matrix(Diagonal(mechanical))
        k_matrix[layout.mechanical_range, layout.electrical_range] .=
            -Matrix(Diagonal(force_factor))
        k_matrix[layout.electrical_range, layout.mechanical_range] .=
            Matrix(Diagonal(force_factor))
        k_matrix[layout.electrical_range, layout.electrical_range] .=
            Matrix(Diagonal(electrical))
    end
    return k_matrix, layout
end

function _speaker_reflection_node_map(vertices, axis::Int)
    1 <= axis <= 3 || error("Reflection axis must be 1, 2, or 3.")
    mins = [minimum(vertex[index] for vertex in vertices) for index in 1:3]
    maxs = [maximum(vertex[index] for vertex in vertices) for index in 1:3]
    extent = maximum(maxs .- mins)
    tolerance = max(extent * 2.0e-5, 1.0e-7)
    center = (mins[axis] + maxs[axis]) / 2
    key(vertex) = ntuple(
        index -> round(Int, (Float64(vertex[index]) - mins[index]) / tolerance),
        3,
    )
    index_by_key = Dict(key(vertex) => index for (index, vertex) in enumerate(vertices))
    mapping = Vector{Int}(undef, length(vertices))
    for (index, vertex) in enumerate(vertices)
        reflected = collect(Float64.(vertex))
        reflected[axis] = 2 * center - reflected[axis]
        mapped = get(index_by_key, key(reflected), 0)
        mapped > 0 || error(
            "Could not construct speaker parity reflection map on axis $axis at node $index.",
        )
        maximum(abs.(Float64.(vertices[mapped]) .- reflected)) <= 2 * tolerance || error(
            "Speaker parity reflection map exceeded tolerance on axis $axis at node $index.",
        )
        mapping[index] = mapped
    end
    all(mapping[mapping[index]] == index for index in eachindex(mapping)) || error(
        "Speaker parity reflection map on axis $axis is not involutory.",
    )
    return mapping
end

function _speaker_reflection_face_map(mesh, node_map)
    index_by_vertices = Dict{NTuple{3,Int},Int}()
    for (index, face) in enumerate(mesh.faces)
        index_by_vertices[Tuple(sort(collect(Int.(face))))] = index
    end
    mapping = Vector{Int}(undef, length(mesh.faces))
    for (index, face) in enumerate(mesh.faces)
        reflected = Tuple(sort([node_map[Int(vertex)] for vertex in face]))
        mapped = get(index_by_vertices, reflected, 0)
        mapped > 0 || error(
            "Could not construct speaker parity reflection map at BEM face $index.",
        )
        mapping[index] = mapped
    end
    return mapping
end

function _speaker_parity_projection(values, map_x, map_y, sign_x, sign_y)
    projected = similar(values)
    map_xy = map_x[map_y]
    projected .= (
        values .+
        sign_x .* values[map_x, :] .+
        sign_y .* values[map_y, :] .+
        (sign_x * sign_y) .* values[map_xy, :]
    ) ./ 4
    return projected
end

function _normalize_speaker_columns!(values)
    for column in axes(values, 2)
        column_norm = norm(view(values, :, column))
        column_norm > eps(real(one(eltype(values)))) || error(
            "A parity-projected speaker rank sample was numerically zero.",
        )
        view(values, :, column) ./= column_norm
    end
    return values
end

function _speaker_rank_boundary_patterns(system, count::Int, sequence_offset::Int)
    T = system.scalar_type
    vertices = system.bem_mesh.vertices
    mins = T[minimum(vertex[index] for vertex in vertices) for index in 1:3]
    maxs = T[maximum(vertex[index] for vertex in vertices) for index in 1:3]
    center = (mins .+ maxs) ./ T(2)
    half_extent = (maxs .- mins) ./ T(2)
    scale = maximum(maxs .- mins)
    golden_angle = T(pi * (3 - sqrt(5)))
    patterns = zeros(Complex{T}, length(vertices), count)
    for column in 1:count
        sample_index = column + sequence_offset
        z = T(1) - T(2) * T(mod(sample_index * 0.6180339887498949, 1.0))
        radius_xy = sqrt(max(zero(T), one(T) - z^2))
        phi = golden_angle * T(sample_index)
        direction = T[radius_xy * cos(phi), radius_xy * sin(phi), z]
        if isodd(sample_index)
            for (row, vertex) in enumerate(vertices)
                phase = system.wavenumber * dot(T.(vertex) .- center, direction)
                patterns[row, column] = cis(propagation_sign() * phase)
            end
        else
            exit_distance = minimum(
                half_extent[index] / max(abs(direction[index]), T(1.0e-4))
                for index in 1:3
            )
            clearance_levels = T[0.02, 0.05, 0.10, 0.20, 0.40, 0.80]
            clearance = clearance_levels[mod1(sample_index, length(clearance_levels))] * scale
            source = center .+ (exit_distance + clearance) .* direction
            for (row, vertex) in enumerate(vertices)
                distance = norm(T.(vertex) .- source)
                patterns[row, column] = cis(outgoing_wavenumber(system.wavenumber) * distance) / distance
            end
        end
    end
    return patterns
end

function _speaker_interior_factorization(system, k_matrix)
    if system.linear_backend == :cuda
        cuda = BeatEngineCore.cuda_module()
        device_matrix = cuda.CuArray(k_matrix)
        factorization = lu!(device_matrix)
        cuda.synchronize()
        return (backend=:cuda, factorization=factorization, storage=device_matrix)
    end
    # ROCm rank analysis uses the retained Schur block on the host, matching
    # the existing speaker ROM path. Report this separately from the solve backend.
    return (backend=:cpu, factorization=lu!(k_matrix), storage=nothing)
end

function _release_speaker_interior_factorization!(factor)
    factor.backend == :cuda || return nothing
    BeatEngineCore.cuda_module().unsafe_free!(factor.storage)
    return nothing
end

function _speaker_interior_solve(factor, rhs)
    if factor.backend == :cuda
        cuda = BeatEngineCore.cuda_module()
        device_rhs = cuda.CuArray(rhs)
        device_solution = nothing
        try
            device_solution = factor.factorization \ device_rhs
            cuda.synchronize()
            return Array(device_solution)
        finally
            cuda.unsafe_free!(device_rhs)
            isnothing(device_solution) || cuda.unsafe_free!(device_solution)
        end
    end
    return factor.factorization \ rhs
end

function _speaker_rank_curve(training, testing, ranks)
    _normalize_speaker_columns!(training)
    _normalize_speaker_columns!(testing)
    # Accumulate the POD Gram matrices in Float64 even when the production solve is
    # Float32. Small tail singular values otherwise make held-out projection energy
    # round above one and hide the useful part of the rank curve.
    training_analysis = ComplexF64.(training)
    testing_analysis = ComplexF64.(testing)
    gram = Hermitian(training_analysis' * training_analysis)
    decomposition = eigen(gram)
    order = sortperm(real.(decomposition.values); rev=true)
    eigenvalues = max.(real.(decomposition.values[order]), 0.0)
    eigenvectors = decomposition.vectors[:, order]
    total_energy = sum(eigenvalues)
    total_energy > 0 || error("Speaker rank training responses have zero energy.")
    cross_gram = training_analysis' * testing_analysis
    usable = findall(value -> value > total_energy * 1.0e-12, eigenvalues)
    coefficients = isempty(usable) ?
                   zeros(ComplexF64, 0, size(testing, 2)) :
                   Diagonal(inv.(sqrt.(eigenvalues[usable]))) *
                   (eigenvectors[:, usable]' * cross_gram)
    curve = Dict{String,Any}[]
    for requested_rank in ranks
        rank = min(Int(requested_rank), length(usable))
        captured = rank == 0 ? 0.0 : sum(eigenvalues[1:rank]) / total_energy
        projected_energy = rank == 0 ?
                           zeros(Float64, size(testing, 2)) :
                           vec(sum(abs2, view(coefficients, 1:rank, :); dims=1))
        errors = sqrt.(max.(0.0, 1.0 .- projected_energy))
        push!(
            curve,
            Dict(
                "rank" => rank,
                "requested_rank" => Int(requested_rank),
                "training_energy_residual" => sqrt(max(0.0, 1.0 - captured)),
                "test_relative_error_median" => median(errors),
                "test_relative_error_p95" => quantile(errors, 0.95),
                "test_relative_error_max" => maximum(errors),
            ),
        )
    end
    singular_ratios = sqrt.(eigenvalues ./ first(eigenvalues))
    return curve, singular_ratios, length(usable)
end

function speaker_rom_rank_experiment(system, raw_config)
    system.formulation == :fem_interface_condensed || error(
        "Speaker ROM rank experiment requires FEM interface condensation.",
    )
    system.linear_backend in (:cpu, :cuda, :rocm) || error(
        "Speaker ROM rank experiment currently supports CPU, CUDA, or ROCm condensation.",
    )
    train_count = Int(get(raw_config, "train_per_sector", 128))
    test_count = Int(get(raw_config, "test_per_sector", 32))
    train_count > 0 && test_count > 0 || error(
        "Speaker ROM rank train and test sample counts must be positive.",
    )
    ranks = sort(unique(Int.(get(raw_config, "ranks", [8, 16, 32, 64, 96, 128]))))
    all(rank -> rank > 0, ranks) || error("Speaker ROM experiment ranks must be positive.")
    started = time_ns()
    node_map_x = _speaker_reflection_node_map(system.bem_mesh.vertices, 1)
    node_map_y = _speaker_reflection_node_map(system.bem_mesh.vertices, 2)
    face_map_x = _speaker_reflection_face_map(system.bem_mesh, node_map_x)
    face_map_y = _speaker_reflection_face_map(system.bem_mesh, node_map_y)
    mapping_s = (time_ns() - started) / 1.0e9

    patterns_started = time_ns()
    base_training = _speaker_rank_boundary_patterns(system, train_count, 0)
    base_testing = _speaker_rank_boundary_patterns(system, test_count, 100003)
    patterns_s = (time_ns() - patterns_started) / 1.0e9

    factor_started = time_ns()
    k_matrix, layout = speaker_interior_state_matrix(system)
    factor = _speaker_interior_factorization(system, k_matrix)
    factor_s = (time_ns() - factor_started) / 1.0e9
    T = system.scalar_type
    trace_operator = system.interface_operators.bem_trace
    bem_force = system.transducer_operators.bem_force
    bem_flux = system.interface_operators.bem_flux
    bem_velocity = system.transducer_operators.bem_normal_velocity
    normal_derivative_scale = neumann_scale(system.density, system.omega)
    sectors = Dict{String,Any}[]
    solve_s = 0.0
    analysis_s = 0.0
    try
        for (label, sign_x, sign_y) in (
            ("even_even", 1, 1),
            ("odd_even", -1, 1),
            ("even_odd", 1, -1),
            ("odd_odd", -1, -1),
        )
            pressure = hcat(
                _speaker_parity_projection(base_training, node_map_x, node_map_y, sign_x, sign_y),
                _speaker_parity_projection(base_testing, node_map_x, node_map_y, sign_x, sign_y),
            )
            _normalize_speaker_columns!(pressure)
            rhs = zeros(Complex{T}, layout.state_count, size(pressure, 2))
            rhs[layout.flux_range, :] .= trace_operator * pressure
            if !isempty(layout.mechanical_range)
                rhs[layout.mechanical_range, :] .= -transpose(bem_force) * pressure
            end
            sector_solve_started = time_ns()
            state = _speaker_interior_solve(factor, rhs)
            solve_s += (time_ns() - sector_solve_started) / 1.0e9
            output = bem_flux * view(state, layout.flux_range, :)
            if !isempty(layout.mechanical_range)
                output .+= normal_derivative_scale .* (
                    bem_velocity * view(state, layout.mechanical_range, :)
                )
            end
            sector_analysis_started = time_ns()
            projected_output = _speaker_parity_projection(
                output,
                face_map_x,
                face_map_y,
                sign_x,
                sign_y,
            )
            leakage = [
                norm(view(output, :, column) .- view(projected_output, :, column)) /
                max(norm(view(output, :, column)), eps(T))
                for column in axes(output, 2)
            ]
            training = Matrix(view(output, :, 1:train_count))
            testing = Matrix(view(output, :, (train_count + 1):(train_count + test_count)))
            curve, singular_ratios, numerical_rank = _speaker_rank_curve(
                training,
                testing,
                ranks,
            )
            push!(
                sectors,
                Dict(
                    "sector" => label,
                    "sign_x" => sign_x,
                    "sign_y" => sign_y,
                    "numerical_rank" => numerical_rank,
                    "parity_leakage_median" => median(leakage),
                    "parity_leakage_max" => maximum(leakage),
                    "singular_value_ratios" => singular_ratios[1:min(length(singular_ratios), 32)],
                    "curve" => curve,
                ),
            )
            analysis_s += (time_ns() - sector_analysis_started) / 1.0e9
        end
    finally
        _release_speaker_interior_factorization!(factor)
    end
    complex_bytes = sizeof(Complex{T})
    package_estimates = [
        Dict(
            "rank_per_sector" => rank,
            "bytes_per_frequency" => complex_bytes * (
                (layout.state_count + length(system.bem_mesh.vertices) + length(system.bem_mesh.faces)) * rank +
                4 * rank^2
            ),
            "bytes_for_100_frequencies" => 100 * complex_bytes * (
                (layout.state_count + length(system.bem_mesh.vertices) + length(system.bem_mesh.faces)) * rank +
                4 * rank^2
            ),
        ) for rank in ranks
    ]
    return Dict(
        "method" => "four-sector parity-projected output POD with held-out physical boundary fields",
        "interior_factorization_backend" => String(factor.backend),
        "frequency_hz" => system.omega / (2pi),
        "precision" => string(T),
        "backend" => String(system.linear_backend),
        "state_count" => layout.state_count,
        "bem_node_count" => length(system.bem_mesh.vertices),
        "bem_face_count" => length(system.bem_mesh.faces),
        "train_per_sector" => train_count,
        "test_per_sector" => test_count,
        "pattern_family" => "50% plane waves, 50% exterior point sources at 0.02-0.80 cabinet spans clearance",
        "sectors" => sectors,
        "package_estimates" => package_estimates,
        "timings" => Dict(
            "reflection_mapping_s" => mapping_s,
            "pattern_generation_s" => patterns_s,
            "interior_factorization_s" => factor_s,
            "interior_multi_rhs_solve_s" => solve_s,
            "rank_analysis_s" => analysis_s,
            "total_s" => (time_ns() - started) / 1.0e9,
        ),
    )
end

function object_by_id(items, object_id, label)
    for item in items
        String(item["id"]) == object_id && return item
    end
    error("Unknown $label id: $object_id")
end

function boundary_mesh_from_data(raw, scale::T) where {T<:AbstractFloat}
    data = BeatEngineContract.BeatEngineMeshData.decode_mesh_data(raw)
    all(block.kind == "triangle" for block in data.cells) || error("BEM mesh_data requires triangle elements.")
    vertices = [SVector{3,T}(row) * scale for row in eachrow(data.points)]
    faces = NTuple{3,Int}[Tuple(row) for block in data.cells for row in eachrow(block.indices)]
    tags = Int[tag for block in data.cells for tag in block.tags]
    return BoundaryMesh(vertices, faces, tags)
end

function volume_mesh_from_data(raw, scale::T) where {T<:AbstractFloat}
    data = BeatEngineContract.BeatEngineMeshData.decode_mesh_data(raw)
    vertices = [SVector{3,T}(row) * scale for row in eachrow(data.points)]
    tetrahedra, faces = NTuple{4,Int}[], NTuple{3,Int}[]
    quadratic_tetrahedra, quadratic_faces = NTuple{10,Int}[], NTuple{6,Int}[]
    tetra_tags, face_tags = Int[], Int[]
    for block in data.cells
        if startswith(block.kind, "tetra")
            append!(tetrahedra, [Tuple(row[1:4]) for row in eachrow(block.indices)])
            append!(tetra_tags, block.tags)
            # Public buffers use meshio/VTK ordering; the FEM kernel uses Gmsh ordering.
            block.kind == "tetra10" && append!(quadratic_tetrahedra,
                [Tuple(row[[1,2,3,4,5,6,7,8,10,9]]) for row in eachrow(block.indices)])
        else
            append!(faces, [Tuple(row[1:3]) for row in eachrow(block.indices)])
            append!(face_tags, block.tags)
            block.kind == "triangle6" && append!(quadratic_faces, [Tuple(row) for row in eachrow(block.indices)])
        end
    end
    !isempty(tetrahedra) && !isempty(faces) || error("FEM mesh_data requires tetrahedra and boundary triangles.")
    isempty(quadratic_tetrahedra) == isempty(quadratic_faces) || error("FEM cell and boundary orders must agree.")
    if !isempty(quadratic_tetrahedra)
        length(quadratic_tetrahedra) == length(tetrahedra) && length(quadratic_faces) == length(faces) ||
            error("Mixed P1/P2 cells are not supported.")
    end
    names = Dict{Tuple{Int,Int},String}((Int(value[2]), Int(value[1])) => String(name) for (name, value) in data.names)
    return VolumeMesh{T}(vertices, tetrahedra, tetra_tags, faces, face_tags, names, quadratic_tetrahedra, quadratic_faces)
end

function translated_volume_mesh(resource, ::Type{T}) where {T<:AbstractFloat}
    scale = T(resource["scale_to_m"])
    translation = SVector{3,T}(T.(resource["translation_m"]))
    mesh = haskey(resource, "mesh_data") ? volume_mesh_from_data(resource["mesh_data"], scale) :
           load_gmsh41_volume(String(resource["file"]), scale)
    return VolumeMesh(
        [vertex + translation for vertex in mesh.vertices],
        mesh.tetrahedra,
        mesh.tetra_physical_tags,
        mesh.boundary_faces,
        mesh.boundary_physical_tags,
        mesh.physical_names,
        mesh.quadratic_tetrahedra,
        mesh.quadratic_boundary_faces,
    )
end

function translated_boundary_mesh(resource, ::Type{T}) where {T<:AbstractFloat}
    scale = T(resource["scale_to_m"])
    translation = SVector{3,T}(T.(resource["translation_m"]))
    mesh = haskey(resource, "mesh_data") ? boundary_mesh_from_data(resource["mesh_data"], scale) :
           load_gmsh22_with_tags(String(resource["file"]), scale)
    return BoundaryMesh([vertex + translation for vertex in mesh.vertices], mesh.faces, mesh.physical_tags)
end

function aggregate_bem_region(meshes, region, boundaries, ::Type{T}) where {T<:AbstractFloat}
    mesh_ids = String.(region["mesh_ids"])
    isempty(mesh_ids) && error("Unbounded region must contain at least one BEM mesh.")
    resources = [object_by_id(meshes, mesh_id, "mesh") for mesh_id in mesh_ids]
    all(String(resource["purpose"]) == "bem_surface" for resource in resources) ||
        error("Unbounded region meshes must be BEM surfaces.")
    translated_meshes = [translated_boundary_mesh(resource, T) for resource in resources]
    combined = combine_boundary_meshes(translated_meshes)
    vertex_offset_by_mesh_id = Dict(zip(mesh_ids, combined.vertex_offsets))
    face_offset_by_mesh_id = Dict(zip(mesh_ids, combined.face_offsets))
    vertex_count_by_mesh_id = Dict(zip(mesh_ids, [length(mesh.vertices) for mesh in translated_meshes]))
    face_count_by_mesh_id = Dict(zip(mesh_ids, [length(mesh.faces) for mesh in translated_meshes]))
    tag_map_by_mesh_id = Dict(zip(mesh_ids, combined.physical_tag_maps))
    boundary_tag_by_id = Dict{String,Int}()
    for boundary in boundaries
        String(boundary["region_id"]) == String(region["id"]) || continue
        boundary_id = String(boundary["id"])
        group = boundary["group"]
        mesh_id = String(group["mesh_id"])
        tag_map = get(tag_map_by_mesh_id, mesh_id, nothing)
        tag_map === nothing && error(
            "Exterior boundary $(repr(boundary_id)) references mesh " *
            "$(repr(mesh_id)) outside its unbounded region.",
        )
        source_tag = Int(group["tag"])
        solver_tag = get(tag_map, source_tag, 0)
        solver_tag > 0 || error(
            "Exterior boundary $(repr(boundary_id)) tag $source_tag is not " *
            "present in BEM mesh $(repr(mesh_id)).",
        )
        boundary_tag_by_id[boundary_id] = solver_tag
    end
    return (
        mesh=combined.mesh,
        vertex_offset_by_mesh_id=vertex_offset_by_mesh_id,
        face_offset_by_mesh_id=face_offset_by_mesh_id,
        vertex_count_by_mesh_id=vertex_count_by_mesh_id,
        face_count_by_mesh_id=face_count_by_mesh_id,
        boundary_tag_by_id=boundary_tag_by_id,
    )
end

function validate_volume_symmetry_fundamental_domain!(mesh, symmetry_mode; tolerance)
    active_axes = symmetry_mode == :x ? (1,) : symmetry_mode == :xy ? (1, 2) : ()
    for axis in active_axes
        minimum_coordinate, vertex_index = findmin(vertex[axis] for vertex in mesh.vertices)
        minimum_coordinate >= -tolerance || error(
            "FEM mesh is not in the positive $(axis == 1 ? "X" : "Y") fundamental domain for " *
            "$(uppercase(String(symmetry_mode))) symmetry. Vertex $vertex_index has coordinate " *
            "$minimum_coordinate m.",
        )
    end
    return nothing
end

function remapped_index(index_map, wire_index, label)
    original_index = Int(wire_index) + 1
    mapped = get(index_map, original_index, 0)
    mapped > 0 || error("$label lies outside the selected FEM volume groups.")
    return mapped
end

function interface_map_from_wire(raw, volume_selection)
    return ConformingInterfaceMap(
        [
            remapped_index(volume_selection.vertex_index_map, index, "FEM interface vertex")
            for index in raw["fem_vertex_indices"]
        ],
        Int.(raw["fem_to_bem_vertex_indices"]) .+ 1,
        [
            remapped_index(volume_selection.boundary_face_index_map, index, "FEM interface face")
            for index in raw["fem_face_indices"]
        ],
        Int.(raw["bem_face_indices"]) .+ 1,
        Int.(raw["normal_sign"]),
    )
end

function row_major_values(values)
    array = Array(values)
    ndims(array) <= 1 && return vec(array)
    return vec(permutedims(array, reverse(1:ndims(array))))
end

function complex_array_wire(values)
    scalar_type = typeof(real(zero(eltype(values))))
    scalar_type in (Float32, Float64) || error("Unsupported coupled result precision: $scalar_type")
    Base.ENDIAN_BOM == 0x04030201 || error("Coupled binary results require a little-endian host.")
    array = Complex{scalar_type}.(values)
    flattened = row_major_values(array)
    return Dict(
        "encoding" => "base64",
        "dtype" => scalar_type == Float32 ? "complex64" : "complex128",
        "shape" => collect(size(array)),
        "order" => "C",
        "byte_order" => "little",
        "content_base64" => base64encode(reinterpret(UInt8, flattened)),
    )
end

function quantity_wire(output, values, unit, axes; metadata=Dict{String,Any}())
    return Dict(
        "id" => String(output["id"]),
        "quantity" => String(output["quantity"]),
        "unit" => unit,
        "target_id" => isempty(get(output, "target_ids", Any[])) ? nothing : String(output["target_ids"][1]),
        "axes" => axes,
        "values" => complex_array_wire(values),
        "metadata" => metadata,
    )
end

function rows(vectors, ::Type{T}) where {T<:AbstractFloat}
    isempty(vectors) && return zeros(Complex{T}, 0, 0)
    return reduce(vcat, (reshape(Complex{T}.(values), 1, :) for values in vectors))
end

function exterior_quadrature_selection(options, mesh::BoundaryMesh{T}, frequency_hz::T, sound_speed::T, base_order::Int, backend::Symbol) where {T<:AbstractFloat}
    default_mode = "fixed"
    mode = lowercase(String(get(options, "regular_quadrature_mode", default_mode)))
    mode in ("fixed", "wavelength") || error(
        "Unsupported regular quadrature mode: $mode. Expected fixed or wavelength.",
    )
    backend in (:cpu, :rocm) || mode == "fixed" || error(
        "Wavelength-driven regular quadrature is available on CPU and ROCm backends.",
    )
    if mode == "fixed"
        return (order=base_order, mode=mode, mesh_stat=nothing, area=nothing, length=nothing, kh=nothing)
    end
    mesh_stat = lowercase(String(get(options, "wavelength_mesh_stat", "p90")))
    areas = collect(Float64.(mesh.areas))
    area = if mesh_stat == "median"
        median(areas)
    elseif mesh_stat == "p75"
        quantile(areas, 0.75)
    elseif mesh_stat == "p90"
        quantile(areas, 0.90)
    elseif mesh_stat == "max"
        maximum(areas)
    else
        error("Unsupported wavelength mesh stat: $mesh_stat.")
    end
    element_length = sqrt(area)
    kh = Float64(2pi * frequency_hz / sound_speed) * element_length
    q1_cutoff = Float64(get(options, "wavelength_kh_q1_max", 0.0))
    q2_cutoff = Float64(get(options, "wavelength_kh_q2_max", 2.0))
    q1_cutoff >= 0.0 || error("wavelength_kh_q1_max must be non-negative.")
    q2_cutoff > q1_cutoff || error("wavelength_kh_q2_max must exceed wavelength_kh_q1_max.")
    order = kh <= q1_cutoff ? 1 : kh <= q2_cutoff ? 2 : base_order
    return (order=order, mode=mode, mesh_stat=mesh_stat, area=area, length=element_length, kh=kh)
end

function prescribed_motion_axis(parameters, symmetry_mode, ::Type{T}) where {T<:AbstractFloat}
    if haskey(parameters, "motion_profile") || haskey(parameters, "motion_axis")
        unsupported = setdiff(Set(String.(keys(parameters))),
            Set(("boundary_motion_weights", "motion_profile", "motion_axis")))
        isempty(unsupported) || error(
            "Prescribed velocity source has unsupported parameters: " * join(sort!(collect(unsupported)), ", "),
        )
    end
    motion_profile = String(get(parameters, "motion_profile", "uniform_normal"))
    motion_profile in ("uniform_normal", "rigid_translation") || error(
        "Prescribed velocity source motion_profile must be uniform_normal or rigid_translation.",
    )
    motion_axis = if motion_profile == "rigid_translation"
        raw_axis = get(parameters, "motion_axis", nothing)
        raw_axis isa AbstractVector && length(raw_axis) == 3 || error(
            "Rigid-translation source requires a three-component motion_axis.",
        )
        all(value -> value isa Real && !(value isa Bool) && isfinite(value), raw_axis) || error(
            "Rigid-translation source motion_axis must contain three finite numbers.",
        )
        # An axis specifies direction, not speed. Normalize before converting
        # to solve precision so finite large/tiny directions work in Float32.
        axis = SVector{3,Float64}(Float64.(raw_axis))
        axis_scale = maximum(abs, axis)
        all(isfinite, axis) && axis_scale > 0.0 || error(
            "Rigid-translation source motion_axis must be finite and nonzero.",
        )
        axis /= axis_scale
        axis = SVector{3,T}(axis / norm(axis))
        for (mode, coordinate) in ((:x, 1), (:y, 2), (:xy, 1), (:xy, 2))
            symmetry_mode == mode && abs(axis[coordinate]) > T(1e-8) && error(
                "Rigid-translation source motion_axis must lie in the physical symmetry planes.",
            )
        end
        axis
    else
        haskey(parameters, "motion_axis") && error(
            "motion_axis requires motion_profile=rigid_translation.",
        )
        nothing
    end
    return motion_axis
end

function exterior_excitations(ports, components, boundaries, boundary_tag_by_id, exterior_region, symmetry_mode, ::Type{T}) where {T<:AbstractFloat}
    excitations = NamedTuple[]
    for port_id in String.(ports)
        port = object_by_id(components.ports, port_id, "excitation port")
        String(port["kind"]) == "normal_velocity" || error(
            "Exterior excitation port $port_id must be a normal-velocity port.",
        )
        component = object_by_id(components.items, String(port["component_id"]), "component")
        String(component["kind"]) == "ideal_velocity_source" || error(
            "Exterior excitation port $port_id must reference an ideal velocity source.",
        )
        parameters = get(component, "parameters", Dict{String,Any}())
        explicit_motion = haskey(parameters, "motion_profile") || haskey(parameters, "motion_axis")
        if explicit_motion
            supported_parameters = Set(("boundary_motion_weights", "motion_profile", "motion_axis"))
            unsupported = setdiff(Set(String.(keys(parameters))), supported_parameters)
            isempty(unsupported) || error(
                "Exterior ideal velocity source has unsupported parameters: " * join(sort!(collect(unsupported)), ", "),
            )
        end
        motion_axis = prescribed_motion_axis(parameters, symmetry_mode, T)
        raw_weights = get(parameters, "boundary_motion_weights", Dict{String,Any}())
        raw_weights isa AbstractDict || error("boundary_motion_weights must be an object.")
        if explicit_motion
            unrelated = setdiff(Set(String.(keys(raw_weights))), Set(String.(component["boundary_ids"])))
            isempty(unrelated) || error("Exterior boundary motion weights reference unrelated boundaries.")
        end
        tags = Int[]
        amplitudes = T[]
        for boundary_id in String.(component["boundary_ids"])
            boundary = object_by_id(boundaries, boundary_id, "boundary")
            String(boundary["region_id"]) == String(exterior_region["id"]) || error(
                "Exterior component $(repr(String(component["id"]))) references a boundary outside its region.",
            )
            String(boundary["kind"]) == "moving" || continue
            tag = get(boundary_tag_by_id, boundary_id, 0)
            tag > 0 || error("Exterior moving boundary $boundary_id did not resolve to a BEM tag.")
            amplitude = T(get(raw_weights, boundary_id, 1.0))
            isfinite(amplitude) && amplitude > zero(T) || error(
                "Exterior boundary motion weights must be finite and positive.",
            )
            push!(tags, tag)
            push!(amplitudes, amplitude)
        end
        isempty(tags) && error(
            "Exterior component $(repr(String(component["id"]))) has no moving boundaries.",
        )
        excitation = (port_id=port_id, component_id=String(component["id"]), tags=tags, amplitudes=amplitudes)
        push!(excitations, motion_axis === nothing ? excitation : merge(excitation, (motion_axis=motion_axis,)))
    end
    return excitations
end

function exterior_neumann(mesh, excitation, density::T, omega::T) where {T<:AbstractFloat}
    motion = get(excitation, :bem_normal_velocity, nothing)
    motion === nothing || return neumann_scale(density, omega) .* T.(motion)
    values = zeros(Complex{T}, length(mesh.faces))
    for (tag, amplitude) in zip(excitation.tags, excitation.amplitudes)
        for face_index in eachindex(mesh.faces)
            mesh.physical_tags[face_index] == tag || continue
            value = neumann_scale(density, omega) * amplitude
            # Keep the original arithmetic when the profile is absent.
            values[face_index] = get(excitation, :motion_axis, nothing) === nothing ? value :
                value * exterior_motion_factor(excitation, mesh.normals[face_index], T)
        end
    end
    return values
end

# The CPU field kernel a compiled solve uses on `backend`: BLAB_BEAT_CPU_FIELD_KERNEL (default
# simd) on the CPU; other backends never read it, so they report the library default.
exterior_cpu_field_kernel(backend::Symbol) = backend == :cpu ? BeatEngineCore.beat_cpu_field_kernel() : :scalar

function exterior_field(points, mesh, pressure, neumann, wavenumber, cache, backend; cpu_kernel=:scalar)
    if backend == :cuda
        return evaluate_galerkin_field_cuda(points, mesh, pressure, neumann, wavenumber, cache)
    elseif backend == :rocm
        return evaluate_galerkin_field_rocm(points, mesh, pressure, neumann, wavenumber, cache)
    elseif backend == :metal
        return evaluate_galerkin_field_metal(points, mesh, pressure, neumann, wavenumber, cache)
    end
    return evaluate_galerkin_field_cpu(points, mesh, pressure, neumann, wavenumber, cache;
        kernel=cpu_kernel)
end

# Device memory the next allocation can use: free device memory plus what
# CUDA.jl's pool holds without using it, which it hands out before growing.
# The pool counters are `missing` on devices without stream-ordered allocation.
function exterior_cuda_available_bytes(cuda)
    available = Int(cuda.free_memory())
    if isdefined(cuda, :cached_memory) && isdefined(cuda, :used_memory)
        try
            cached, used = cuda.cached_memory(), cuda.used_memory()
            cached isa Integer && used isa Integer && (available += max(cached - used, 0))
        catch
            # Free device memory alone understates what is available; the
            # policy then falls back to integrating each excitation.
        end
    end
    return available
end

function solve_exterior_direct_cuda(
    mesh, p1_space, dp0_space, neumann_values, wavenumber, rule; rhs_mode="auto", kwargs...,
)
    # Deploy's direct assembler forms A and b without materializing S, D, D' or H.
    # Keep one pivoted factorization for all independently retained excitations;
    # `exterior_rhs_policy.jl` chooses how their right-hand sides are integrated.
    cuda = BeatEngineCore.CUDA_MODULE
    system = factorization = device_neumann = pressure = nothing
    try
        assembly_started = time_ns()
        excitation_count = length(neumann_values)
        device_neumann = cuda.CuArray(reduce(hcat, neumann_values))
        p1_count = p1_space.global_dof_count
        entry_bytes = sizeof(Complex{typeof(wavenumber)})
        use_operator = exterior_use_rhs_operator(
            rhs_mode,
            excitation_count,
            entry_bytes * p1_count * p1_count,
            entry_bytes * p1_count * dp0_space.global_dof_count,
            exterior_cuda_available_bytes(cuda),
        )
        system = assemble_burton_miller_neumann_system_columns_cuda(
            mesh, p1_space, dp0_space, device_neumann, wavenumber, rule;
            rhs_mode=use_operator ? :cached_operator : :matrix_free,
            identity_p1_p1_block=Tuple(BeatEngineCore.l2_identity_element_matrix(
                one(wavenumber), :p1, :p1, rule,
            )),
            kwargs...,
        )
        cuda.synchronize()
        assembly_s = (time_ns() - assembly_started) / 1.0e9
        solve_started = time_ns()
        factorization = lu!(system.matrix)
        pressure = factorization \ system.rhs
        host_pressure = reshape(Array(pressure), p1_count, excitation_count)
        pressures = [copy(column) for column in eachcol(host_pressure)]
        solve_s = (time_ns() - solve_started) / 1.0e9
        rhs = (mode=String(system.rhs_mode), operator_bytes=system.rhs_operator_bytes)
        return pressures, assembly_s, solve_s, rhs
    finally
        pressure === nothing || cuda.unsafe_free!(pressure)
        factorization === nothing || cuda.unsafe_free!(factorization.ipiv)
        system === nothing || release_burton_miller_system_cuda!(system)
        device_neumann === nothing || cuda.unsafe_free!(device_neumann)
    end
end

function metal_direct_assembly_available()
    return BeatEngineCore._normalized_metal_assembly_mode(nothing) != :host_staged &&
           BeatEngineCore._normalized_metal_singular_mode() == :native &&
           BeatEngineCore._normalized_metal_regular_kernel_mode() == :pair_gather
end

function assemble_exterior_direct_metal(
    mesh, p1_space, dp0_space, neumann_values, wavenumber, rule; kwargs...,
)
    # The fused Metal assembler is the Metal counterpart of the direct CUDA
    # assembler: A and every excitation's b are formed on the GPU without
    # materializing S, D, D' or H.
    started = time_ns()
    system = assemble_burton_miller_neumann_system_metal(
        mesh, p1_space, dp0_space, reduce(hcat, neumann_values), wavenumber, rule; kwargs...,
    )
    return system, (time_ns() - started) / 1.0e9
end

function solve_exterior_direct_metal_system(system; sweep_state=nothing, frequency=NaN)
    # Metal.jl has no GPU LU, so the host reads the shared buffers in place and
    # one factorization serves every column.
    started = time_ns()
    pressure, report = solve_metal_burton_miller_system_with_report(
        system; sweep_state=sweep_state, frequency=frequency,
    )
    pressures = [copy(column) for column in eachcol(pressure)]
    return pressures, (time_ns() - started) / 1.0e9, report
end

function solve_exterior_direct_metal(
    mesh, p1_space, dp0_space, neumann_values, wavenumber, rule;
    sweep_state=nothing, frequency=NaN, kwargs...,
)
    system = nothing
    try
        system, assembly_s = assemble_exterior_direct_metal(
            mesh, p1_space, dp0_space, neumann_values, wavenumber, rule; kwargs...,
        )
        pressures, solve_s, report = solve_exterior_direct_metal_system(
            system; sweep_state=sweep_state, frequency=frequency,
        )
        return pressures, assembly_s, solve_s, report
    finally
        system === nothing || release_metal_burton_miller_system!(system)
    end
end

release_exterior_metal_system(produced) = release_metal_burton_miller_system!(produced.system)

# Specialize on the requested precision before converting JSON's Vector{Any}.
# Retain the original broadcast and SVector construction so rounding and shape
# errors are unchanged.
function parse_field_output_points(outputs, ::Type{T}) where {T<:AbstractFloat}
    points_by_output = Dict{String,Vector{SVector{3,T}}}()
    for output in outputs
        quantity = String(output["quantity"])
        quantity in ("exterior_pressure", "interface_radiated_pressure", BeatEngineContract.scattering_pressures...) || continue
        raw_points = get(get(output, "options", Dict{String,Any}()), "points_m", Any[])
        isempty(raw_points) && error(quantity == "exterior_pressure" ?
            "exterior_pressure output requires options.points_m." :
            "interface_radiated_pressure requires points_m.")
        points_by_output[String(output["id"])] =
            SVector{3,T}[SVector{3,T}(T.(point)) for point in raw_points]
    end
    return points_by_output
end

# Weighted outputs retain synthesis before their separate field evaluation.
function per_excitation_field_output(output)
    String(output["quantity"]) == "exterior_pressure" || return false
    options = get(output, "options", Dict{String,Any}())
    return !haskey(options, "excitation_weights") && !haskey(options, "excitation_weights_sweep")
end

# Only batch kernels whose per-point source reduction is independent of the
# observation count. Metal chooses source chunks from that count, so its separate
# output batching helper below retains each output's chunk partition.
function exterior_field_output_batch(outputs, points_by_output::Dict{String,Vector{SVector{3,T}}}, backend) where {T<:AbstractFloat}
    backend == :metal && return nothing
    points = SVector{3,T}[]
    ranges = Dict{String,UnitRange{Int}}()
    for output in outputs
        per_excitation_field_output(output) || continue
        id = String(output["id"])
        first_point = length(points) + 1
        append!(points, points_by_output[id])
        ranges[id] = first_point:length(points)
    end
    return (; points, ranges)
end

function exterior_metal_field_output_batch(outputs, points_by_output::Dict{String,Vector{SVector{3,T}}}, backend) where {T<:AbstractFloat}
    backend == :metal && T === Float32 &&
        BeatEngineCore.METAL_MODULE !== nothing || return nothing
    point_sets = Vector{SVector{3,T}}[]
    indices = Dict{String,Int}()
    for output in outputs
        per_excitation_field_output(output) || continue
        id = String(output["id"])
        push!(point_sets, points_by_output[id])
        indices[id] = length(point_sets)
    end
    return (; point_sets, indices)
end

# One dictionary per frequency and excitation. Populate the eligible batch on
# its first output; weighted outputs and unsupported kernels use their own call.
function exterior_output_fields!(fields, output_id, points_by_output, mesh, pressure, neumann,
                                 wavenumber, cache, backend, field_batch, metal_field_batch;
                                 cpu_kernel=:scalar, metal_field_points=nothing)
    haskey(fields, output_id) && return fields[output_id]
    if metal_field_batch !== nothing && haskey(metal_field_batch.indices, output_id)
        evaluated = evaluate_galerkin_field_metal_outputs(
            metal_field_batch.point_sets, pressure, neumann, wavenumber, cache;
            point_cache=metal_field_points)
        for (id, index) in metal_field_batch.indices
            fields[id] = evaluated[index]
        end
    elseif field_batch !== nothing && haskey(field_batch.ranges, output_id)
        evaluated = exterior_field(field_batch.points, mesh, pressure, neumann,
                                   wavenumber, cache, backend; cpu_kernel=cpu_kernel)
        for (id, range) in field_batch.ranges
            fields[id] = evaluated[range]
        end
    else
        fields[output_id] = exterior_field(points_by_output[output_id], mesh, pressure, neumann,
                                          wavenumber, cache, backend; cpu_kernel=cpu_kernel)
    end
    return fields[output_id]
end

function solve_exterior_request(request, system, unbounded_region; event_mode=false)
    meshes = system["meshes"]
    boundaries = system["boundaries"]
    components = system["components"]
    port_objects = system["excitation_ports"]
    options = get(request, "solver_options", Dict{String,Any}())
    precision_name = lowercase(String(get(options, "precision", "float32")))
    precision_name in ("float32", "float64") || error("Exterior precision must be float32 or float64.")
    scattering = any(c["kind"] == "incident_plane_wave" for c in components)
    has_transducers = any(component["kind"] == "electrodynamic_transducer" for component in components)
    backend = Symbol(lowercase(String(get(options, "bem_backend", "cpu"))))
    backend in (:cpu, :cuda, :rocm, :metal) || error("Exterior BEM backend must be cpu, cuda, rocm, or metal.")
    precision_name, backend, forced_float64 = beat_forced_precision(precision_name, backend)
    FloatType = precision_name == "float64" ? Float64 : Float32
    has_transducers && backend == :metal && FloatType === Float64 && error(
        "Exterior electrodynamic_transducers cannot use Metal: float64 BEM is unsupported; use CPU.",
    )
    reference_voltage = Float64(get(options, "transducer_reference_voltage_v", DEFAULT_TRANSDUCER_REFERENCE_VOLTAGE_V))
    isfinite(reference_voltage) && reference_voltage > 0 || error("transducer_reference_voltage_v must be finite and positive.")
    requested_assembly = lowercase(String(get(options, "burton_miller_assembly", "direct_system")))
    requested_assembly in ("direct_system", "operator_matrices") || error(
        "Exterior burton_miller_assembly must be direct_system or operator_matrices.",
    )
    direct_cpu_assembly = backend == :cpu && requested_assembly == "direct_system"
    cpu_regular_kernel = backend == :cpu ? BeatEngineCore.beat_cpu_regular_kernel() : :scalar
    cpu_singular_kernel = direct_cpu_assembly ? BeatEngineCore.beat_cpu_singular_kernel() : :scalar
    direct_cuda_assembly = backend == :cuda && requested_assembly == "direct_system"
    # Worker-environment override for comparisons; see exterior_rhs_policy.jl.
    exterior_rhs_requested_mode = direct_cuda_assembly ?
        exterior_rhs_mode(get(ENV, "BEAT_EXTERIOR_RHS_MODE", "auto")) : "auto"
    # Metal's direct assembler is the fused Burton-Miller path: A and every
    # excitation's b are formed on the GPU without the four operators, and the
    # host factorizes once. It exists only for the native singular and
    # pair-gather regular kernels; the diagnostic kernel modes keep the
    # four-operator path, and the effective mode is reported either way.
    direct_metal_assembly = backend == :metal && requested_assembly == "direct_system" &&
        metal_direct_assembly_available()
    assembly_mode = direct_cpu_assembly || direct_cuda_assembly || direct_metal_assembly ? "direct_system" : "operator_matrices"
    symmetry_mode = BeatEngineCore.normalized_symmetry_mode(get(options, "symmetry", "off"))
    sound_speed = FloatType(unbounded_region["sound_speed_m_per_s"])
    density = FloatType(unbounded_region["density_kg_per_m3"])
    sound_speed > zero(FloatType) && density > zero(FloatType) || error(
        "Exterior sound speed and density must be positive.",
    )
    outputs = get(request, "outputs", Any[])
    field_points_by_output = parse_field_output_points(outputs, FloatType)
    field_batch = exterior_field_output_batch(outputs, field_points_by_output, backend)
    metal_field_batch = exterior_metal_field_output_batch(outputs, field_points_by_output, backend)
    mesh_setup_started = time_ns()
    bem_domain = aggregate_bem_region(meshes, unbounded_region, boundaries, FloatType)
    symmetry_tolerance = symmetry_plane_tolerance(bem_domain.mesh.vertices)
    mesh = snap_symmetry_planes(bem_domain.mesh, symmetry_mode; tolerance=symmetry_tolerance)
    validate_symmetry_fundamental_domain!(mesh, symmetry_mode)
    validate_compiled_ground_domain!(
        mesh, symmetry_mode;
        min_clearance_m=Float64(get(options, "ground_plane_min_clearance_m", 0.0)),
    )
    excitation_port_ids = String.(request["excitation_port_ids"])
    lumped = has_transducers ? exterior_motion_basis(
        system, excitation_port_ids, boundaries, bem_domain, mesh, unbounded_region, symmetry_mode,
        symmetry_tolerance=symmetry_tolerance,
    ) : nothing
    if scattering
        validate_scatterer(mesh, symmetry_mode == :ground)
        if symmetry_mode == :ground
            all(x -> x[2] >= 0, Iterators.flatten(values(field_points_by_output))) ||
                error("Ground scattering receivers must lie at Y >= 0")
        end
    end
    treatments = Dict(bem_domain.boundary_tag_by_id[b["id"]] => b["parameters"]["wall_impedance"]
        for b in boundaries if haskey(b["parameters"], "wall_impedance") && scattering)
    excitations = scattering ? scattering_waves(system, excitation_port_ids, FloatType, symmetry_mode == :ground) :
        has_transducers ? lumped.basis : exterior_excitations(
        excitation_port_ids,
        (ports=port_objects, items=components),
        boundaries,
        bem_domain.boundary_tag_by_id,
        unbounded_region,
        symmetry_mode,
        FloatType,
    )
    mesh_setup_s = (time_ns() - mesh_setup_started) / 1.0e9
    p1_space = build_p1_space(mesh)
    dp0_space = build_dp0_space(mesh)
    base_order = Int(get(options, "quadrature_order", 4))
    singular_order = Int(get(options, "singular_order", 4))
    base_rule = triangle_rule(FloatType, base_order)
    singular_cache = build_singular_correction_cache(mesh, singular_order)
    identity_p1_p1 = direct_cuda_assembly || scattering ? nothing : assemble_l2_identity_matrix(
        mesh, p1_space, dp0_space, base_rule, :p1, :p1; symmetry_mode=symmetry_mode,
    )
    identity_p1_dp0 = direct_cuda_assembly || scattering ? nothing : assemble_l2_identity_matrix(
        mesh, p1_space, dp0_space, base_rule, :p1, :dp0; symmetry_mode=symmetry_mode,
    )
    cpu_field_cache = build_field_evaluation_cache(mesh, base_rule; symmetry_mode=symmetry_mode)
    accelerator_backend = backend in (:cuda, :rocm, :metal)
    device_cache = if backend == :cuda
        build_cuda_regular_assembly_cache(mesh, base_rule)
    elseif backend == :rocm
        build_rocm_regular_assembly_cache(
            mesh,
            p1_space,
            dp0_space,
            base_rule;
            singular_order=singular_order,
            symmetry_mode=symmetry_mode,
        )
    elseif backend == :metal
        build_metal_regular_assembly_cache(
            mesh,
            p1_space,
            dp0_space,
            base_rule;
            singular_order=singular_order,
            symmetry_mode=symmetry_mode,
        )
    else
        nothing
    end
    field_cache = if backend == :cuda
        build_cuda_field_evaluation_cache(cpu_field_cache)
    elseif backend == :rocm
        build_rocm_field_evaluation_cache(cpu_field_cache)
    elseif backend == :metal
        build_metal_field_evaluation_cache(cpu_field_cache)
    else
        cpu_field_cache
    end
    device_singular_cache = if backend == :cuda
        BeatEngineCore.build_cuda_singular_correction_cache(singular_cache, p1_space, dp0_space)
    elseif backend == :rocm
        build_rocm_singular_correction_cache(singular_cache)
    elseif backend == :metal
        # Metal's host-staged assembly runs the singular correction on the CPU
        # and rejects a native device cache, so only build one for :native.
        BeatEngineCore._normalized_metal_assembly_mode(nothing) == :native ?
        build_metal_singular_correction_cache(singular_cache) : nothing
    else
        nothing
    end
    device_image_singular_cache = backend == :cuda && symmetry_mode != :off ?
                                  build_cuda_image_singular_correction_cache(
        mesh, p1_space, dp0_space, singular_order, eachindex(mesh.faces), symmetry_mode,
    ) : nothing
    device_identity_cache = if backend == :cuda && !direct_cuda_assembly
        build_cuda_burton_miller_identity_cache(identity_p1_p1, identity_p1_dp0, FloatType)
    elseif backend == :rocm
        build_rocm_burton_miller_identity_cache(identity_p1_p1, identity_p1_dp0, FloatType)
    else
        nothing
    end
    metal_fused_identity_cache = direct_metal_assembly ?
                                 build_metal_fused_identity_cache(identity_p1_p1, identity_p1_dp0, FloatType) :
                                 nothing
    cpu_blas_threads = backend == :cpu ?
                       configure_beat_cpu_blas_threads!(p1_space.global_dof_count) :
                       BLAS.get_num_threads()
    rule_cache = Dict{Int,Any}(base_order => base_rule)
    rocm_quadrature_caches = Dict{Int,Any}()
    identity_cache = Dict{Int,Any}(base_order => (identity_p1_p1, identity_p1_dp0))
    cpu_field_cache_by_order = Dict{Int,Any}(base_order => cpu_field_cache)
    cpu_assembly_cache_by_order = Dict{Int,Any}()
    cancel_path = get(request, "cancel_path", nothing)
    cancel_requested() = cancel_path !== nothing && isfile(String(cancel_path))
    solved_count = 0
    # The operator set for the frequency currently in flight. Held out here so
    # the outer `finally` frees its device buffers when the solve, the field
    # evaluation, or result emission throws.
    current_operators = nothing
    # Metal overlaps the next frequency's fused assembly with this one's host
    # solve when the model says it pays, as the source-request driver does; see
    # `metal_sweep_overlap_plan`. The producer builds exactly what the
    # sequential branch below builds, from the same inputs.
    frequencies_hz = request["frequencies_hz"]
    dense_sweep_state = direct_metal_assembly &&
                        beat_dense_solve_plan(p1_space.global_dof_count, length(excitations)).method === :gmres ?
                        BeatEngineCore.BeatDenseSweepState(FloatType) : nothing
    metal_fused_kwargs = (
        device_cache=device_cache,
        singular_cache=singular_cache,
        device_singular_cache=device_singular_cache,
        identity_cache=metal_fused_identity_cache,
        singular_order=singular_order,
        symmetry_mode=symmetry_mode,
    )
    overlap_plan = direct_metal_assembly ? metal_sweep_overlap_plan(
        p1_space.global_dof_count, length(excitations), symmetry_mode;
        frequency_count=length(frequencies_hz),
    ) : nothing
    metal_pipeline = overlap_plan !== nothing && overlap_plan.enabled
    produce_metal_system = function (index)
        omega = FloatType(2pi) * FloatType(frequencies_hz[index])
        wavenumber = omega / sound_speed
        # Face motion travels in each excitation, preserving the ideal producer/generator captures.
        neumann_values = [exterior_neumann(mesh, excitation, density, omega) for excitation in excitations]
        system, assembly_s = assemble_exterior_direct_metal(
            mesh, p1_space, dp0_space, neumann_values, wavenumber, base_rule; metal_fused_kwargs...,
        )
        return (system=system, k=wavenumber, assembly_s=assembly_s)
    end
    release_produced_system = release_exterior_metal_system
    assembly_pipeline = nothing
    assembly_lookahead = 0
    # The pipelined system being solved, freed by the `finally` if the solve throws.
    current_metal_system = nothing
    # Metal sweeps leave the assembly producer a core. With BLAS on every
    # performance core the overlapped solve slows by more than the assembly it
    # hides (sample.msh, M1 Pro: 1.38 s overlapped against 1.33 s sequential,
    # 1.21 s with a core given back). A sequential sweep solves on the same
    # count, because LU rounds differently on a different number of threads and
    # the overlap must not change the answer.
    metal_field_points = nothing
    process_blas_threads = BLAS.get_num_threads()
    sweep_blas_threads = direct_metal_assembly && Threads.nthreads() > 1 ?
                         max(1, process_blas_threads - 1) : process_blas_threads
    try
        if metal_field_batch !== nothing
            metal_field_points = BeatEngineCore.prepare_metal_field_output_points(
                metal_field_batch.point_sets, field_cache.source_count)
        end
        if sweep_blas_threads != process_blas_threads
            BLAS.set_num_threads(sweep_blas_threads)
            cpu_blas_threads = BLAS.get_num_threads()
        end
        if metal_pipeline
            assembly_lookahead = metal_sweep_assembly_lookahead(
                p1_space.global_dof_count, length(excitations), length(frequencies_hz), FloatType,
            )
            assembly_pipeline = start_sweep_assembly_pipeline(
                produce_metal_system, length(frequencies_hz), assembly_lookahead, release_produced_system,
            )
        end
        for (frequency_index, raw_frequency) in enumerate(frequencies_hz)
            cancel_requested() && return (cancelled=true, solved_count=solved_count)
            frequency_hz = FloatType(raw_frequency)
            omega = FloatType(2pi) * frequency_hz
            wavenumber = omega / sound_speed
            selection = exterior_quadrature_selection(
                options, mesh, frequency_hz, sound_speed, base_order, backend,
            )
            rule = backend in (:cpu, :rocm) ? get!(rule_cache, selection.order) do
                triangle_rule(FloatType, selection.order)
            end : base_rule
            selected_identity = backend == :cpu && !scattering ? get!(identity_cache, selection.order) do
                (
                    assemble_l2_identity_matrix(
                        mesh, p1_space, dp0_space, rule, :p1, :p1; symmetry_mode=symmetry_mode,
                    ),
                    assemble_l2_identity_matrix(
                        mesh, p1_space, dp0_space, rule, :p1, :dp0; symmetry_mode=symmetry_mode,
                    ),
                )
            end : (identity_p1_p1, identity_p1_dp0)
            selected_field_cache = backend == :cpu ? get!(cpu_field_cache_by_order, selection.order) do
                build_field_evaluation_cache(mesh, rule; symmetry_mode=symmetry_mode)
            end : field_cache
            selected_cpu_cache = backend == :cpu ? get!(cpu_assembly_cache_by_order, selection.order) do
                build_beat_cpu_assembly_cache(
                    mesh,
                    p1_space,
                    dp0_space,
                    rule;
                    singular_order=singular_order,
                    symmetry_mode=symmetry_mode,
                )
            end : nothing
            selected_device_cache = device_cache
            selected_device_identity_cache = device_identity_cache
            if backend == :rocm && selection.order != base_order
                selected_cache = get!(rocm_quadrature_caches, selection.order) do
                    BeatEngineCore.build_rocm_quadrature_cache(mesh, p1_space, dp0_space, rule;
                        singular_order, symmetry_mode)
                end
                selected_identity = selected_cache.identity
                selected_field_cache = selected_cache.field_cache
                selected_device_cache = selected_cache.device_cache
                selected_device_identity_cache = selected_cache.device_identity_cache
            end
            robin_weights = nothing
            if scattering
                robin_weights, neumann_values, wall_admittances = scattering_loads(
                    mesh, excitations, treatments, frequency_hz, sound_speed, density, omega, wavenumber)
            else
                neumann_values = has_transducers ?
                    exterior_basis_neumann_values(mesh, excitations, density, omega, lumped.operators) :
                    [exterior_neumann(mesh, excitation, density, omega) for excitation in excitations]
            end
            operators = nothing
            metal_solve_method = :lu
            exterior_rhs = nothing
            dense_solve_report = nothing
            if direct_cpu_assembly
                assembly_started = time_ns()
                cpu_direct_system = assemble_burton_miller_neumann_system_cpu(
                    mesh, p1_space, dp0_space, reduce(hcat, neumann_values), wavenumber, rule;
                    identity_p1_p1=selected_identity[1], identity_p1_dp0=selected_identity[2], robin_weights,
                    singular_order=singular_order, singular_cache=singular_cache,
                    cpu_cache=selected_cpu_cache, symmetry_mode=symmetry_mode,
                    regular_kernel=cpu_regular_kernel, singular_kernel=cpu_singular_kernel,
                )
                assembly_s = (time_ns() - assembly_started) / 1.0e9
                solve_started = time_ns()
                pressure, dense_solve_report = solve_burton_miller_neumann_system_cpu_with_report(cpu_direct_system; method=:lu)
                pressures = [copy(column) for column in eachcol(pressure)]
                metal_solve_method = dense_solve_report.method
                solve_s = (time_ns() - solve_started) / 1.0e9
            elseif direct_cuda_assembly
                pressures, assembly_s, solve_s, exterior_rhs = solve_exterior_direct_cuda(
                    mesh, p1_space, dp0_space, neumann_values, wavenumber, rule;
                    rhs_mode=exterior_rhs_requested_mode, robin_weights,
                    device_cache=device_cache,
                    singular_cache=singular_cache,
                    device_singular_cache=device_singular_cache,
                    device_image_singular_cache=device_image_singular_cache,
                    symmetry_mode=symmetry_mode,
                )
            elseif direct_metal_assembly && metal_pipeline
                produced = take_sweep_assembly!(assembly_pipeline, frequency_index)
                current_metal_system = produced.system
                produced.k == wavenumber || error(
                    "BEAT exterior sweep pipeline assembled k=$(produced.k) for frequency index " *
                    "$(frequency_index), which needs k=$(wavenumber).",
                )
                assembly_s = produced.assembly_s
                pressures, solve_s, dense_solve_report = solve_exterior_direct_metal_system(
                    current_metal_system; sweep_state=dense_sweep_state, frequency=frequency_hz,
                )
                metal_solve_method = dense_solve_report.method
                release_metal_burton_miller_system!(current_metal_system)
                current_metal_system = nothing
            elseif direct_metal_assembly
                pressures, assembly_s, solve_s, dense_solve_report = solve_exterior_direct_metal(
                    mesh, p1_space, dp0_space, neumann_values, wavenumber, rule; metal_fused_kwargs...,
                    sweep_state=dense_sweep_state, frequency=frequency_hz,
                )
                metal_solve_method = dense_solve_report.method
            else
                assembly_started = time_ns()
                operators = assemble_regular_galerkin_operators(
                    mesh,
                    p1_space,
                    dp0_space,
                    wavenumber,
                    rule;
                    skip_singular=false,
                    singular_order=singular_order,
                    backend=backend,
                    device_cache=selected_device_cache,
                    return_device=accelerator_backend,
                    accelerator_quadrature=accelerator_backend,
                    singular_cache=singular_cache,
                    cpu_cache=selected_cpu_cache,
                    cpu_regular_kernel=cpu_regular_kernel,
                    device_singular_cache=device_singular_cache,
                    device_image_singular_cache=device_image_singular_cache,
                    symmetry_mode=symmetry_mode,
                )
                if backend == :metal
                    # Metal has no GPU LU: unified memory lets the host wrap
                    # the operators in place, and one CPU factorization is shared
                    # across every excitation port. The host tuple owns the device
                    # storage and is released after this frequency's solves.
                    operators = metal_host_operators(operators)
                end
                current_operators = operators
                assembly_s = (time_ns() - assembly_started) / 1.0e9
                solve_started = time_ns()
                cpu_system = backend in (:cpu, :metal) ? build_burton_miller_neumann_cpu_system(
                    operators, selected_identity[1], selected_identity[2], wavenumber,
                ) : nothing
                pressures = Vector{Vector{Complex{FloatType}}}()
                for neumann in neumann_values
                    pressure = backend in (:cpu, :metal) ?
                               solve_burton_miller_neumann_cpu_system(cpu_system, neumann, FloatType) :
                               solve_burton_miller_neumann(
                        operators, selected_device_identity_cache, neumann, wavenumber,
                    )
                    push!(pressures, Complex{FloatType}.(pressure))
                end
                solve_s = (time_ns() - solve_started) / 1.0e9
            end
            scattering && scattered_flux!(neumann_values, pressures, robin_weights, mesh)
            basis_pressures = pressures
            network_solution = nothing
            if has_transducers
                network_started = time_ns()
                p = hcat(basis_pressures...)
                q = hcat(neumann_values...)
                z = transpose(lumped.force) * p
                network_solution = solve_exterior_lumped_network(
                    z, lumped.transducers, excitations, port_objects, excitation_port_ids,
                    2pi * Float64(raw_frequency), Float64(unbounded_region["density_kg_per_m3"]),
                    Float64(unbounded_region["sound_speed_m_per_s"]),
                    reference_voltage,
                )
                pressures = collect(eachcol(p * network_solution.velocity))
                neumann_values = collect(eachcol(q * network_solution.velocity))
                solve_s += (time_ns() - network_started) / 1.0e9
            end
            quantities = Dict{String,Any}[]
            field_s = 0.0
            fields_by_excitation = [Dict{String,Any}() for _ in pressures]
            for output in outputs
                quantity = String(output["quantity"])
                if quantity == "exterior_absorbed_power"
                    values = map(pressures, excitations) do p, wave
                        FloatType(exterior_absorbed_power(mesh, p, wave, outgoing_wavenumber(wavenumber), wall_admittances))
                    end
                    push!(quantities, quantity_wire(output, values, "W", ["excitation"]))
                elseif quantity in BeatEngineContract.scattering_pressures
                    field_started = time_ns()
                    points = field_points_by_output[String(output["id"])]
                    values = map(pressures, neumann_values, excitations) do p, q, wave
                        field = exterior_field(points, mesh, p, q, wavenumber, selected_field_cache, backend;
                            cpu_kernel=exterior_cpu_field_kernel(backend))
                        quantity == "exterior_total_pressure" ?
                            field .+ [background_pressure(x, wave, outgoing_wavenumber(wavenumber)) for x in points] : field
                    end
                    push!(quantities, quantity_wire(output, rows(values, FloatType), "Pa", ["excitation", "observation"]))
                    field_s += (time_ns() - field_started) / 1.0e9
                elseif quantity == "exterior_pressure"
                    field_started = time_ns()
                    values = Vector{Vector{Complex{FloatType}}}()
                    for (fields, pressure, neumann) in zip(fields_by_excitation, pressures, neumann_values)
                        push!(values, exterior_output_fields!(fields, String(output["id"]),
                            field_points_by_output, mesh, pressure, neumann, wavenumber,
                            selected_field_cache, backend, field_batch, metal_field_batch;
                            cpu_kernel=exterior_cpu_field_kernel(backend),
                            metal_field_points=metal_field_points))
                    end
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows(values, FloatType),
                            "Pa",
                            ["excitation", "observation"],
                        ),
                    )
                    field_s += (time_ns() - field_started) / 1.0e9
                elseif quantity == "bem_boundary_pressure"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows(pressures, FloatType),
                            "Pa",
                            ["excitation", "bem_node"],
                        ),
                    )
                elseif quantity == "bem_boundary_neumann"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows(neumann_values, FloatType),
                            "Pa/m",
                            ["excitation", "bem_face"],
                        ),
                    )
                elseif quantity == "radiation_impedance_matrix"
                    matrix, metadata = exterior_impedance_matrix(
                        mesh, basis_pressures, excitations, components, output["target_ids"], symmetry_mode;
                        force_matrix=has_transducers ? lumped.force : nothing,
                    )
                    push!(quantities, quantity_wire(output, matrix, "N*s/m",
                        ["receiver_component", "source_component"]; metadata=metadata))
                elseif quantity in ("diaphragm_velocity", "voice_coil_current") && has_transducers
                    values = quantity == "diaphragm_velocity" ?
                        network_solution.velocity[1:length(lumped.transducers), :] : network_solution.current
                    push!(quantities, quantity_wire(output, Matrix(transpose(values)),
                        quantity == "diaphragm_velocity" ? "m/s" : "A", ["excitation", "transducer"];
                        metadata=exterior_transducer_metadata(lumped.transducers)))
                elseif quantity == "radiation_impedance"
                    impedance_by_component = Complex{FloatType}[]
                    pressure_by_component = Dict(
                        excitation.component_id => pressure
                        for (excitation, pressure) in zip(excitations, basis_pressures)
                    )
                    excitation_by_component = Dict(
                        excitation.component_id => excitation for excitation in excitations
                    )
                    for component in components
                        component["kind"] == "ideal_velocity_source" || continue
                        component_id = String(component["id"])
                        push!(
                            impedance_by_component,
                            exterior_component_impedance(
                                mesh,
                                pressure_by_component[component_id],
                                excitation_by_component[component_id],
                                symmetry_mode,
                                FloatType,
                            ),
                        )
                    end
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            impedance_by_component,
                            "N*s/m",
                            ["radiator"],
                        ),
                    )
                else
                    error("Unsupported exterior output quantity: $quantity")
                end
            end
            diagnostics = Dict{String,Any}(
                "precision" => precision_name,
                "forced_float64" => forced_float64,
                "bem_backend" => String(backend),
                "symmetry" => String(symmetry_mode),
                "formulation" => scattering ? "exterior_burton_miller_scattering_v1" : "exterior_burton_miller_neumann",
                "burton_miller_assembly" => assembly_mode,
                "cpu_regular_kernel" => backend == :cpu ? String(cpu_regular_kernel) : nothing,
                "cpu_singular_kernel" => backend == :cpu ? String(cpu_singular_kernel) : nothing,
                "cpu_field_kernel" => backend == :cpu ? String(exterior_cpu_field_kernel(backend)) : nothing,
                "metal_regular_kernel" => backend == :metal ?
                    (direct_metal_assembly ? "packed_fused" : String(BeatEngineCore._normalized_metal_regular_kernel_mode())) : nothing,
                "metal_singular_kernel" => backend == :metal ?
                    (direct_metal_assembly ? "packed_grouped_duffy" : String(BeatEngineCore._normalized_metal_singular_mode())) : nothing,
                "metal_field_kernel" => backend == :metal ?
                    (FloatType === Float32 ? "packed_float32" : "generic") : nothing,
                "factorization_count" => metal_solve_method == :gmres ? 0 :
                                         direct_cuda_assembly || backend in (:cpu, :metal) ? 1 : length(excitations),
                "linear_solver" => backend == :cpu ?
                                   "cpu_dense_" * String(metal_solve_method) :
                                   backend == :cuda ? "cuda_dense_lu" :
                                   backend == :metal ? "metal_assembly_cpu_dense_" * String(metal_solve_method) :
                                   "rocm_rocsolver_dense_lu",
                "bounded_region_count" => 0,
                "interface_count" => 0,
                "regular_quadrature_mode" => selection.mode,
                "regular_quadrature_order" => selection.order,
                "blas_threads" => cpu_blas_threads,
                "timings" => Dict(
                    "assembly_s" => assembly_s,
                    "solve_s" => solve_s,
                    "field_s" => field_s,
                    "mesh_setup_s" => frequency_index == 1 ? mesh_setup_s : 0.0,
                    "cache_setup_s" => 0.0,
                ),
            )
            if has_transducers
                diagnostics["exterior_lumped_network"] = Dict(
                    "termination" => "shorted", "precision" => "float64",
                    "motion_basis_component_ids" => [e.component_id for e in excitations],
                    "residual_max_abs" => network_solution.residual_max_abs,
                )
            end
            if exterior_rhs !== nothing
                diagnostics["exterior_rhs_requested_mode"] = exterior_rhs_requested_mode
                diagnostics["exterior_rhs_mode"] = exterior_rhs.mode
                diagnostics["exterior_rhs_operator_bytes"] = exterior_rhs.operator_bytes
            end
            if dense_solve_report !== nothing
                merge!(diagnostics, BeatEngineCore.beat_dense_solve_diagnostics(dense_solve_report))
            end
            if overlap_plan !== nothing
                diagnostics["metal_pipeline"] = metal_pipeline
                diagnostics["metal_pipeline_reason"] = String(overlap_plan.reason)
                diagnostics["metal_overlap_saving_model_s"] = overlap_plan.saving_model_s
                diagnostics["sweep_assembly_lookahead"] = assembly_lookahead
            end
            result = Dict(
                "schema_version" => 2,
                "freq_hz" => frequency_hz,
                "excitation_port_ids" => excitation_port_ids,
                "quantities" => quantities,
                "diagnostics" => diagnostics,
            )
            record_result_provenance!(result, request)
            println(JSON.json(event_mode ? Dict("type" => "result", "result" => result) : result))
            flush(stdout)
            operators === nothing || release_operator_storage!(operators)
            current_operators = nothing
            solved_count = frequency_index
        end
    finally
        shutdown_sweep_assembly_pipeline!(assembly_pipeline, release_produced_system)
        BLAS.get_num_threads() == process_blas_threads || BLAS.set_num_threads(process_blas_threads)
        if current_metal_system !== nothing
            try
                release_metal_burton_miller_system!(current_metal_system)
            catch
            end
        end
        if current_operators !== nothing
            try
                release_operator_storage!(current_operators)
            catch
            end
        end
        if device_identity_cache !== nothing
            backend == :cuda ?
            release_cuda_burton_miller_identity_cache!(device_identity_cache) :
            release_rocm_burton_miller_identity_cache!(device_identity_cache)
        end
        device_image_singular_cache === nothing ||
            release_cuda_image_singular_correction_cache!(device_image_singular_cache)
        if backend == :rocm
            for cache in values(rocm_quadrature_caches)
                BeatEngineCore.release_rocm_quadrature_cache!(cache)
            end
            device_singular_cache === nothing ||
                release_rocm_singular_correction_cache!(device_singular_cache)
            field_cache === cpu_field_cache || release_rocm_field_evaluation_cache!(field_cache)
            device_cache === nothing || release_rocm_regular_assembly_cache!(device_cache)
        end
        if backend == :metal
            metal_field_points === nothing || BeatEngineCore.release_metal_field_output_points!(metal_field_points)
            device_singular_cache === nothing ||
                release_metal_singular_correction_cache!(device_singular_cache)
            field_cache === cpu_field_cache || release_metal_field_evaluation_cache!(field_cache)
            device_cache === nothing || release_metal_regular_assembly_cache!(device_cache)
            metal_fused_identity_cache === nothing ||
                release_metal_fused_identity_cache!(metal_fused_identity_cache)
        end
    end
    return (cancelled=cancel_requested(), solved_count=solved_count)
end

function per_interface_errors(
    solution,
    fem_mesh,
    bem_mesh,
    interface_maps,
    interface_ranges,
    ::Type{T},
) where {T<:AbstractFloat}
    pressure_errors = T[]
    flux_errors = T[]
    for (interface_map, interface_range) in zip(interface_maps, interface_ranges)
        fem_trace = solution.fem_pressure[interface_map.fem_vertex_indices]
        bem_trace = solution.bem_pressure[interface_map.fem_to_bem_vertex_indices]
        pressure_scale = max(norm(fem_trace), norm(bem_trace), eps(T))
        push!(pressure_errors, T(norm(fem_trace - bem_trace) / pressure_scale))

        local_flux = solution.interface_flux[interface_range]
        interface_dof = Dict(
            vertex => index
            for (index, vertex) in enumerate(interface_map.fem_vertex_indices)
        )
        fem_integrated_flux = zero(Complex{T})
        bem_integrated_flux_along_fem_normal = zero(Complex{T})
        for local_face_index in eachindex(interface_map.fem_face_indices)
            fem_face = fem_mesh.boundary_faces[
                interface_map.fem_face_indices[local_face_index]
            ]
            fem_flux_average = sum(
                local_flux[interface_dof[vertex]] for vertex in fem_face
            ) / T(3)
            bem_face_index = interface_map.bem_face_indices[local_face_index]
            fem_integrated_flux +=
                BeatEngineCoupled._triangle_area(fem_mesh.vertices, fem_face) *
                fem_flux_average
            bem_integrated_flux_along_fem_normal +=
                T(interface_map.normal_sign[local_face_index]) *
                bem_mesh.areas[bem_face_index] *
                solution.bem_neumann[bem_face_index]
        end
        flux_scale = max(
            abs(fem_integrated_flux),
            abs(bem_integrated_flux_along_fem_normal),
            eps(T),
        )
        push!(
            flux_errors,
            T(
                abs(fem_integrated_flux - bem_integrated_flux_along_fem_normal) /
                flux_scale,
            ),
        )
    end
    return pressure_errors, flux_errors
end

"""Interface map of a region's boundary in the aggregated FEM numbering."""
function aggregated_interface_map(local_map, domain)
    faces = domain.face_indices[local_map.fem_face_indices]
    all(>(0), faces) || error("An interface face of region $(repr(domain.id)) lies on a region seam.")
    return ConformingInterfaceMap(domain.vertex_indices[local_map.fem_vertex_indices],
        local_map.fem_to_bem_vertex_indices, faces, local_map.bem_face_indices, local_map.normal_sign)
end

"""
    aggregate_fem_domains(meshes, bounded_regions, boundaries, T; moving_boundary_ids)

Aggregate the bounded regions into one FEM mesh. Regions on different meshes, and regions on
one mesh separated by a face assigned on both sides, keep separate (duplicated) nodes. Faces
two regions on one mesh share without an assignment on either side are region seams: interior
faces whose nodes the regions share. `domains[r].vertex_indices` maps region-local vertices
to aggregated nodes; `node_offset` is the region's offset in the wire layout
(`region_node_values`).
"""
function aggregate_fem_domains(
    meshes,
    bounded_regions,
    boundaries,
    ::Type{T};
    moving_boundary_ids=Set{String}(),
) where {T<:AbstractFloat}
    vertices = SVector{3,T}[]
    tetrahedra = NTuple{4,Int}[]
    tetra_tags = Int[]
    boundary_faces = NTuple{3,Int}[]
    boundary_tags = Int[]
    quadratic_tetrahedra = NTuple{10,Int}[]
    quadratic_boundary_faces = NTuple{6,Int}[]
    quadratic_order = nothing
    domains = NamedTuple[]
    bulk_loss_factor_by_vertex = T[]
    wall_impedances = NamedTuple[]
    thermoviscous_walls = NamedTuple[]
    plane_wave_terminations = NamedTuple[]
    fem_boundary_tag_by_id = Dict{String,Int}()
    domain_by_boundary_id = Dict{String,Int}()
    next_boundary_tag = 1
    records = NamedTuple[]
    full_mesh_by_id = Dict{String,Any}()

    for (region_index, region) in enumerate(bounded_regions)
        length(region["mesh_ids"]) == 1 ||
            error("Each bounded region must currently contain exactly one FEM mesh.")
        mesh_id = String(only(region["mesh_ids"]))
        resource = object_by_id(meshes, mesh_id, "mesh")
        String(resource["purpose"]) == "fem_volume" ||
            error("Bounded region mesh must be a FEM volume.")
        full_mesh = get!(() -> translated_volume_mesh(resource, T), full_mesh_by_id, mesh_id)
        selected_volume_tags = [
            Int(group["tag"])
            for group in region["volume_groups"]
            if String(group["mesh_id"]) == mesh_id
        ]
        selection = restrict_volume_mesh(full_mesh, selected_volume_tags)
        local_quadratic = is_quadratic(selection.mesh)
        if isnothing(quadratic_order)
            quadratic_order = local_quadratic
        elseif local_quadratic != quadratic_order
            error("All bounded FEM regions must use the same tetrahedron order.")
        end
        loss_model = get(region, "loss_model", Dict{String,Any}())
        material = parse_region_material(loss_model, Float64)
        porous = is_porous(material)
        bulk_loss_factor = porous ? zero(T) : T(get(loss_model, "bulk_loss_factor", 0.0))
        isfinite(bulk_loss_factor) && zero(T) <= bulk_loss_factor <= one(T) || error(
            "Bounded-region FEM bulk loss factor must be finite and between 0 and 1.",
        )
        region_boundaries = [
            boundary
            for boundary in boundaries
            if String(boundary["region_id"]) == String(region["id"]) &&
               String(boundary["group"]["mesh_id"]) == mesh_id
        ]
        local_tag_map = Dict{Int,Int}()
        for boundary in region_boundaries
            source_tag = Int(boundary["group"]["tag"])
            haskey(local_tag_map, source_tag) && error(
                "FEM physical tag $source_tag on mesh $(repr(mesh_id)) is assigned more than once.",
            )
            solver_tag = next_boundary_tag
            next_boundary_tag += 1
            local_tag_map[source_tag] = solver_tag
            boundary_id = String(boundary["id"])
            fem_boundary_tag_by_id[boundary_id] = solver_tag
            domain_by_boundary_id[boundary_id] = region_index
            parameters = get(boundary, "parameters", Dict{String,Any}())
            boundary_kind = String(boundary["kind"])
            thermoviscous_model = get(parameters, "thermoviscous_wall_losses", "off")
            porous && !(boundary_kind in ("rigid", "moving", "interface", "unused") &&
                        thermoviscous_model == "off" && !haskey(parameters, "wall_impedance")) && error(
                "Boundary $(repr(boundary_id)) of porous region $(repr(String(region["id"]))) must be a " *
                "rigid, moving, interface or unused boundary without wall losses or wall impedance.")
            thermoviscous_model in ("off", "thin_boundary_layer") || error(
                "Unsupported thermoviscous wall loss model: $thermoviscous_model")
            if thermoviscous_model == "thin_boundary_layer"
                boundary_kind == "rigid" && !haskey(parameters, "wall_impedance") &&
                    !(boundary_id in moving_boundary_ids) || error(
                        "Thermoviscous wall losses require an unlined, stationary rigid wall.")
                push!(thermoviscous_walls, (boundary_id=boundary_id, tag=solver_tag))
            end
            if boundary_kind == "plane_wave_tube_termination"
                isempty(parameters) || error(
                    "Plane-wave tube termination $(repr(boundary_id)) does not accept parameters.",
                )
                push!(
                    plane_wave_terminations,
                    (boundary_id=boundary_id, tag=solver_tag),
                )
            end
            if haskey(parameters, "wall_impedance")
                boundary_kind == "rigid" || error(
                    "Wall impedance boundary $(repr(boundary_id)) must be rigid.",
                )
                treatment = parameters["wall_impedance"]
                String(get(treatment, "model", "miki")) == "miki" || error(
                    "Unsupported wall impedance model on $(repr(boundary_id)).",
                )
                thickness_m = T(get(treatment, "thickness_m", 0.03))
                flow_resistivity = T(get(treatment, "flow_resistivity_pa_s_per_m2", 5000.0))
                isfinite(thickness_m) && thickness_m > zero(T) || error(
                    "Wall-lining thickness must be finite and positive.",
                )
                isfinite(flow_resistivity) && flow_resistivity > zero(T) || error(
                    "Wall-lining airflow resistivity must be finite and positive.",
                )
                push!(
                    wall_impedances,
                    (
                        boundary_id=boundary_id,
                        tag=solver_tag,
                        thickness_m=thickness_m,
                        flow_resistivity_pa_s_per_m2=flow_resistivity,
                    ),
                )
            end
        end
        # Region-local vertex -> full-mesh vertex (restrict_volume_mesh keeps them sorted).
        full_vertices = zeros(Int, length(selection.mesh.vertices))
        for (full, local_index) in selection.vertex_index_map
            full_vertices[local_index] = full
        end
        full_faces = [BeatEngineCoupled._sorted_face(ntuple(k -> full_vertices[face[k]], 3))
                      for face in selection.mesh.boundary_faces]
        push!(records, (
            id=String(region["id"]), mesh_id=mesh_id, full_mesh=full_mesh, selection=selection,
            material=material, bulk_loss_factor=bulk_loss_factor, local_tag_map=local_tag_map,
            full_vertices=full_vertices, full_faces=full_faces,
            tetrahedron_indices=findall(in(Set(selected_volume_tags)), full_mesh.tetra_physical_tags),
            exterior_faces=_selection_exterior_faces(full_mesh, Set(selected_volume_tags)),
            assigned_faces=Set(face for (face, tag) in zip(full_faces, selection.mesh.boundary_physical_tags)
                               if haskey(local_tag_map, tag)),
        ))
    end

    seam_analysis = find_region_seams(records)
    seam_owner = seam_node_owners(seam_analysis.seam_links)
    aggregated_by_owner = Dict{Tuple{Int,Int},Int}()
    node_offset = 0
    for (region_index, record) in enumerate(records)
        selection = record.selection
        seam_faces = seam_analysis.seam_faces[region_index]
        kept_faces = [!(face in seam_faces) for face in record.full_faces]
        remapped_boundary_tags = [
            get(record.local_tag_map, tag, 0)
            for (tag, kept) in zip(selection.mesh.boundary_physical_tags, kept_faces) if kept
        ]
        any(==(0), remapped_boundary_tags) && error(
            "Selected FEM region $(repr(record.id)) contains an unassigned boundary tag.",
        )

        vertex_indices = append_region_vertices!(vertices, bulk_loss_factor_by_vertex, record, region_index,
                                                 seam_owner, aggregated_by_owner)
        face_indices = zeros(Int, length(kept_faces))
        face_indices[kept_faces] = length(boundary_faces) .+ (1:count(kept_faces))
        tetrahedron_range = (length(tetrahedra) + 1):(length(tetrahedra) + length(selection.mesh.tetrahedra))
        remap(element) = map(index -> vertex_indices[index], element)
        append!(tetrahedra, remap.(selection.mesh.tetrahedra))
        append!(tetra_tags, selection.mesh.tetra_physical_tags)
        append!(quadratic_tetrahedra, remap.(selection.mesh.quadratic_tetrahedra))
        append!(boundary_faces, remap.(selection.mesh.boundary_faces[kept_faces]))
        append!(boundary_tags, remapped_boundary_tags)
        isempty(selection.mesh.quadratic_boundary_faces) ||
            append!(quadratic_boundary_faces, remap.(selection.mesh.quadratic_boundary_faces[kept_faces]))
        push!(
            domains,
            (
                id=record.id,
                mesh_id=record.mesh_id,
                selection=selection,
                node_offset=node_offset,
                vertex_indices=vertex_indices,
                face_indices=face_indices,
                vertex_count=length(selection.mesh.vertices),
                tetrahedron_range=tetrahedron_range,
                material=record.material,
            ),
        )
        node_offset += length(selection.mesh.vertices)
    end

    mesh = VolumeMesh{T}(
        vertices,
        tetrahedra,
        tetra_tags,
        boundary_faces,
        boundary_tags,
        Dict{Tuple{Int,Int},String}(),
        quadratic_tetrahedra,
        quadratic_boundary_faces,
    )
    return (
        mesh=mesh,
        domains=domains,
        fem_boundary_tag_by_id=fem_boundary_tag_by_id,
        domain_by_boundary_id=domain_by_boundary_id,
        bulk_loss_factor_by_vertex=bulk_loss_factor_by_vertex,
        has_porous_regions=any(domain -> is_porous(domain.material), domains),
        region_seams=seam_analysis.seams,
        wall_impedances=wall_impedances,
        thermoviscous_walls=thermoviscous_walls,
        plane_wave_terminations=plane_wave_terminations,
    )
end

function combined_interface_map_from_wire(
    interfaces,
    fem_domains,
    boundaries,
    bem_domain,
)
    maps = ConformingInterfaceMap[]
    ranges = UnitRange{Int}[]
    next_interface_dof = 1
    for interface in interfaces
        interface_id = String(interface["id"])
        bounded_boundary_id = String(interface["bounded_boundary_id"])
        unbounded_boundary_id = String(interface["unbounded_boundary_id"])
        domain_index = get(
            fem_domains.domain_by_boundary_id,
            bounded_boundary_id,
            0,
        )
        domain_index > 0 || error(
            "Interface $(repr(String(interface["id"]))) does not reference a bounded FEM boundary.",
        )
        domain = fem_domains.domains[domain_index]
        bounded_boundary = object_by_id(
            boundaries,
            bounded_boundary_id,
            "bounded boundary",
        )
        # Rebuild from the meshes as loaded by Julia. Gmsh writers/readers may
        # regroup same-type element blocks, so serialized flattened face
        # indices are useful provenance but are not a stable runtime index.
        fem_boundary_tag = Int(bounded_boundary["group"]["tag"])
        bem_boundary_tag = bem_domain.boundary_tag_by_id[unbounded_boundary_id]
        scalar_type = eltype(first(domain.selection.mesh.vertices))
        local_map = build_conforming_interface_map(
            domain.selection.mesh,
            bem_domain.mesh,
            fem_boundary_tag,
            bem_boundary_tag;
            coordinate_tolerance=scalar_type(1e-6),
        )
        unbounded_boundary = object_by_id(
            boundaries,
            unbounded_boundary_id,
            "unbounded boundary",
        )
        bem_mesh_id = String(unbounded_boundary["group"]["mesh_id"])
        haskey(bem_domain.vertex_offset_by_mesh_id, bem_mesh_id) &&
            haskey(bem_domain.face_offset_by_mesh_id, bem_mesh_id) || error(
            "Interface $(repr(interface_id)) references BEM mesh " *
            "$(repr(bem_mesh_id)) outside the unbounded region.",
        )
        mapped = aggregated_interface_map(local_map, domain)
        push!(maps, mapped)
        count = length(mapped.fem_vertex_indices)
        push!(ranges, next_interface_dof:(next_interface_dof + count - 1))
        next_interface_dof += count
    end
    if isempty(maps)
        return (
            map=ConformingInterfaceMap(Int[], Int[], Int[], Int[], Int[]),
            ranges=ranges,
            maps=maps,
        )
    end
    return (
        map=ConformingInterfaceMap(
            reduce(vcat, (map.fem_vertex_indices for map in maps)),
            reduce(vcat, (map.fem_to_bem_vertex_indices for map in maps)),
            reduce(vcat, (map.fem_face_indices for map in maps)),
            reduce(vcat, (map.bem_face_indices for map in maps)),
            reduce(vcat, (map.normal_sign for map in maps)),
        ),
        ranges=ranges,
        maps=maps,
    )
end

function semi_inductance_from_wire(parameters, component_id, ::Type{T}) where {T<:AbstractFloat}
    haskey(parameters, "semi_inductance") || return nothing
    raw_model = parameters["semi_inductance"]
    raw_model isa AbstractDict || error(
        "Electrodynamic component $(repr(component_id)) semi_inductance must be an object.",
    )
    scalar_names = ("re_prime_ohm", "leb_h", "le_h", "ke_semi_h", "rss_ohm")
    allowed = (scalar_names..., "enabled")
    unsupported = [String(name) for name in keys(raw_model) if !(String(name) in allowed)]
    isempty(unsupported) || error(
        "Electrodynamic component $(repr(component_id)) has unsupported semi_inductance " *
        "parameters: " * join(sort(unsupported), ", "),
    )
    enabled = get(raw_model, "enabled", false)
    enabled isa Bool || error(
        "Electrodynamic component $(repr(component_id)) semi_inductance enabled must be boolean.",
    )
    missing = [name for name in scalar_names if !haskey(raw_model, name)]
    enabled && !isempty(missing) && error(
        "Electrodynamic component $(repr(component_id)) enabled semi_inductance is missing: " *
        join(missing, ", "),
    )
    for name in scalar_names
        haskey(raw_model, name) || continue
        raw_value = raw_model[name]
        raw_value isa Bool && error(
            "Electrodynamic component $(repr(component_id)) semi_inductance parameter " *
            "$(repr(name)) must be a number, not a boolean.",
        )
        value = try
            T(raw_value)
        catch
            error(
                "Electrodynamic component $(repr(component_id)) semi_inductance parameter " *
                "$(repr(name)) must be a finite number.",
            )
        end
        isfinite(value) && value > zero(T) || error(
            "Electrodynamic component $(repr(component_id)) semi_inductance parameter " *
            "$(repr(name)) must be finite and greater than zero.",
        )
    end
    enabled || return nothing
    values = Dict(name => T(raw_model[name]) for name in scalar_names)
    return SemiInductanceModel{T}(
        values["re_prime_ohm"],
        values["leb_h"],
        values["le_h"],
        values["ke_semi_h"],
        values["rss_ohm"],
    )
end

function lumped_sealed_rear_chamber_from_wire(
    parameters,
    component_id,
    ::Type{T},
) where {T<:AbstractFloat}
    haskey(parameters, "lumped_sealed_rear_chamber") || return nothing
    raw_model = parameters["lumped_sealed_rear_chamber"]
    raw_model isa AbstractDict || error(
        "Electrodynamic component $(repr(component_id)) lumped_sealed_rear_chamber " *
        "must be an object.",
    )
    scalar_names = ("volume_m3", "projected_area_m2")
    allowed = (scalar_names..., "enabled")
    unsupported = [String(name) for name in keys(raw_model) if !(String(name) in allowed)]
    isempty(unsupported) || error(
        "Electrodynamic component $(repr(component_id)) has unsupported " *
        "lumped_sealed_rear_chamber parameters: " * join(sort(unsupported), ", "),
    )
    enabled = get(raw_model, "enabled", false)
    enabled isa Bool || error(
        "Electrodynamic component $(repr(component_id)) lumped_sealed_rear_chamber " *
        "enabled must be boolean.",
    )
    missing = [name for name in scalar_names if !haskey(raw_model, name)]
    enabled && !isempty(missing) && error(
        "Electrodynamic component $(repr(component_id)) enabled " *
        "lumped_sealed_rear_chamber is missing: " * join(missing, ", "),
    )
    for name in scalar_names
        haskey(raw_model, name) || continue
        raw_value = raw_model[name]
        raw_value isa Bool && error(
            "Electrodynamic component $(repr(component_id)) lumped_sealed_rear_chamber " *
            "parameter $(repr(name)) must be a number, not a boolean.",
        )
        value = try
            T(raw_value)
        catch
            error(
                "Electrodynamic component $(repr(component_id)) " *
                "lumped_sealed_rear_chamber parameter $(repr(name)) must be a finite number.",
            )
        end
        isfinite(value) && value > zero(T) || error(
            "Electrodynamic component $(repr(component_id)) lumped_sealed_rear_chamber " *
            "parameter $(repr(name)) must be finite and greater than zero.",
        )
    end
    enabled || return nothing
    return LumpedSealedRearChamber{T}(
        T(raw_model["volume_m3"]),
        T(raw_model["projected_area_m2"]),
    )
end

function electrodynamic_transducers_from_wire(
    components,
    boundaries,
    fem_boundary_tag_by_id,
    bem_boundary_tag_by_id,
    fem_mesh,
    bem_mesh,
    ::Type{T},
    symmetry_mode,
) where {T<:AbstractFloat}
    transducers = ElectrodynamicTransducer{T}[]
    index_by_component_id = Dict{String,Int}()
    for component in components
        String(component["kind"]) == "electrodynamic_transducer" || continue
        parameters = get(component, "parameters", Dict{String,Any}())
        scalar_required = (
            "re_ohm",
            "le_h",
            "bl_n_per_a",
            "mmd_kg",
            "cms_m_per_n",
            "rms_n_s_per_m",
        )
        required = (scalar_required..., "motion_axis")
        optional = (
            "motion_profile",
            "boundary_motion_signs",
            "boundary_motion_weights",
            "symmetry_role",
            "surface_completion_factor",
            "physical_driver_orbit_count",
            "fractional_symmetry_axes",
            "semi_inductance",
            "lumped_sealed_rear_chamber",
        )
        missing = [name for name in required if !haskey(parameters, name)]
        isempty(missing) || error(
            "Electrodynamic component $(repr(String(component["id"]))) is missing: " *
            join(missing, ", "),
        )
        unsupported = [
            String(name) for name in keys(parameters)
            if !(String(name) in required) && !(String(name) in optional)
        ]
        isempty(unsupported) || error(
            "Electrodynamic component $(repr(String(component["id"]))) has unsupported " *
            "parameters: " * join(sort(unsupported), ", "),
        )
        motion_profile = String(get(parameters, "motion_profile", "rigid_translation"))
        motion_profile == "rigid_translation" || error(
            "Electrodynamic components currently require a rigid-translation piston motion profile.",
        )
        raw_axis = parameters["motion_axis"]
        length(raw_axis) == 3 || error("motion_axis must contain exactly three values.")
        motion_axis = SVector{3,T}(T.(raw_axis))
        all(isfinite, motion_axis) || error("motion_axis must contain finite values.")
        axis_norm = norm(motion_axis)
        axis_norm > zero(T) || error("motion_axis must have nonzero length.")
        motion_axis /= axis_norm
        completion_factor = Int(get(parameters, "surface_completion_factor", 1))
        orbit_count = Int(get(parameters, "physical_driver_orbit_count", 1))
        completion_factor in (1, 2, 4) ||
            error("surface_completion_factor must be 1, 2, or 4.")
        orbit_count in (1, 2, 4) ||
            error("physical_driver_orbit_count must be 1, 2, or 4.")
        symmetry_role = String(
            get(parameters, "symmetry_role", "complete_representative"),
        )
        expected_role = completion_factor > 1 ?
                        "fractional_driver" :
                        "complete_representative"
        symmetry_role == expected_role || error(
            "symmetry_role is inconsistent with surface_completion_factor.",
        )
        fractional_symmetry_axes = String.(
            get(parameters, "fractional_symmetry_axes", Any[]),
        )
        length(fractional_symmetry_axes) == length(unique(fractional_symmetry_axes)) ||
            error("fractional_symmetry_axes must not contain duplicates.")
        all(axis -> axis in ("x", "y"), fractional_symmetry_axes) ||
            error("fractional_symmetry_axes may contain only x and y.")
        active_symmetry_axes = symmetry_mode == :x ?
                               ["x"] :
                               symmetry_mode == :xy ?
                               ["x", "y"] :
                               String[]
        all(axis -> axis in active_symmetry_axes, fractional_symmetry_axes) ||
            error("fractional_symmetry_axes must be active in the selected symmetry mode.")
        completion_factor == 2^length(fractional_symmetry_axes) || error(
            "surface_completion_factor must equal 2 raised to the number of " *
            "fractional_symmetry_axes.",
        )
        for axis in fractional_symmetry_axes
            axis_index = axis == "x" ? 1 : 2
            abs(motion_axis[axis_index]) <= T(1e-8) || error(
                "motion_axis must lie in every symmetry plane that cuts the physical driver.",
            )
        end
        represented_images = completion_factor * orbit_count
        # Rigid-ground images alter only the exterior Green function. They do
        # not create another physical FEM volume or transducer.
        expected_images = symmetry_mode == :ground ?
                          1 :
                          BeatEngineCore.symmetry_reduction_factor(symmetry_mode)
        represented_images == expected_images || error(
            "Electrodynamic component $(repr(String(component["id"]))) represents " *
            "$represented_images symmetry images, but $(String(symmetry_mode)) symmetry " *
            "requires $expected_images.",
        )
        raw_signs = get(parameters, "boundary_motion_signs", Dict{String,Any}())
        raw_weights = get(parameters, "boundary_motion_weights", Dict{String,Any}())
        component_boundary_ids = Set(String.(component["boundary_ids"]))
        unknown_sign_boundaries = [
            String(boundary_id) for boundary_id in keys(raw_signs)
            if !(String(boundary_id) in component_boundary_ids)
        ]
        isempty(unknown_sign_boundaries) || error(
            "Electrodynamic component $(repr(String(component["id"]))) has motion signs " *
            "for unrelated boundaries: " * join(sort(unknown_sign_boundaries), ", "),
        )
        unknown_weight_boundaries = [
            String(boundary_id) for boundary_id in keys(raw_weights)
            if !(String(boundary_id) in component_boundary_ids)
        ]
        isempty(unknown_weight_boundaries) || error(
            "Electrodynamic component $(repr(String(component["id"]))) has motion weights " *
            "for unrelated boundaries: " * join(sort(unknown_weight_boundaries), ", "),
        )
        fem_tags = Int[]
        fem_signs = T[]
        bem_tags = Int[]
        bem_signs = T[]
        for boundary_id_value in component["boundary_ids"]
            boundary_id = String(boundary_id_value)
            boundary = object_by_id(boundaries, boundary_id, "boundary")
            String(boundary["kind"]) == "moving" || error(
                "Electrodynamic component $(repr(String(component["id"]))) boundary " *
                "$(repr(boundary_id)) is not moving.",
            )
            sign = T(get(raw_signs, boundary_id, 1))
            sign in (-one(T), one(T)) || error(
                "Electrodynamic boundary motion signs must be -1 or +1.",
            )
            weight = T(get(raw_weights, boundary_id, 1))
            isfinite(weight) && weight > zero(T) || error(
                "Electrodynamic boundary motion weights must be finite and greater than zero.",
            )
            coefficient = sign * weight
            if haskey(fem_boundary_tag_by_id, boundary_id)
                tag = fem_boundary_tag_by_id[boundary_id]
                any(==(tag), fem_mesh.boundary_physical_tags) || error(
                    "Electrodynamic FEM boundary tag $tag is outside the selected volume groups.",
                )
                push!(fem_tags, tag)
                push!(fem_signs, coefficient)
            elseif haskey(bem_boundary_tag_by_id, boundary_id)
                tag = bem_boundary_tag_by_id[boundary_id]
                any(==(tag), bem_mesh.physical_tags) || error(
                    "Electrodynamic BEM boundary tag $tag is not present in the exterior mesh.",
                )
                push!(bem_tags, tag)
                push!(bem_signs, coefficient)
            else
                error(
                    "Electrodynamic component $(repr(String(component["id"]))) references " *
                    "a boundary outside the active acoustic regions.",
                )
            end
        end
        isempty(fem_tags) && isempty(bem_tags) && error(
            "Electrodynamic component $(repr(String(component["id"]))) has no moving acoustic boundary.",
        )
        values = Dict(name => T(parameters[name]) for name in scalar_required)
        all(isfinite, Base.values(values)) || error(
            "Electrodynamic parameters must be finite numbers.",
        )
        values["re_ohm"] > zero(T) || error("re_ohm must be greater than zero.")
        values["le_h"] >= zero(T) || error("le_h must not be negative.")
        values["bl_n_per_a"] > zero(T) || error("bl_n_per_a must be greater than zero.")
        values["mmd_kg"] > zero(T) || error("mmd_kg must be greater than zero.")
        values["cms_m_per_n"] > zero(T) || error("cms_m_per_n must be greater than zero.")
        values["rms_n_s_per_m"] >= zero(T) || error("rms_n_s_per_m must not be negative.")
        semi_inductance = semi_inductance_from_wire(
            parameters,
            String(component["id"]),
            T,
        )
        lumped_sealed_rear_chamber = lumped_sealed_rear_chamber_from_wire(
            parameters,
            String(component["id"]),
            T,
        )
        push!(
            transducers,
            ElectrodynamicTransducer{T}(
                String(component["id"]),
                fem_tags,
                fem_signs,
                bem_tags,
                bem_signs,
                motion_axis,
                T(completion_factor),
                orbit_count,
                values["re_ohm"],
                values["le_h"],
                values["bl_n_per_a"],
                values["mmd_kg"],
                values["cms_m_per_n"],
                values["rms_n_s_per_m"],
                semi_inductance,
                lumped_sealed_rear_chamber,
            ),
        )
        index_by_component_id[String(component["id"])] = length(transducers)
    end
    return transducers, index_by_component_id
end

function solve_interior_request(request, system, bounded_regions; event_mode=false)
    isempty(bounded_regions) && error("Interior FEM solving requires at least one bounded region.")
    isempty(system["interfaces"]) || error("Interior FEM solving does not accept FEM-BEM interfaces.")
    meshes = system["meshes"]
    boundaries = system["boundaries"]
    components = system["components"]
    ports = system["excitation_ports"]
    solver_options = get(request, "solver_options", Dict{String,Any}())
    precision_name = lowercase(String(get(solver_options, "precision", "float64")))
    FloatType = if precision_name in ("float32", "complex64")
        Float32
    elseif precision_name in ("float64", "complex128")
        Float64
    else
        error("Unsupported interior FEM precision: $precision_name. Expected float32 or float64.")
    end
    # The interior FEM has no BEM backend; :cpu only satisfies the signature.
    precision_name, _, forced_float64 = beat_forced_precision(precision_name, :cpu)
    forced_float64 === nothing || (FloatType = Float64)
    symmetry_mode = BeatEngineCore.normalized_symmetry_mode(
        get(solver_options, "symmetry", "off"),
    )
    transducer_reference_voltage_v = FloatType(
        get(
            solver_options,
            "transducer_reference_voltage_v",
            DEFAULT_TRANSDUCER_REFERENCE_VOLTAGE_V,
        ),
    )
    isfinite(transducer_reference_voltage_v) && transducer_reference_voltage_v > zero(FloatType) || error(
        "transducer_reference_voltage_v must be finite and positive.",
    )
    fem_consistent_mass_weight = FloatType(
        get(solver_options, "fem_consistent_mass_weight", 1.0),
    )
    isfinite(fem_consistent_mass_weight) &&
        zero(FloatType) <= fem_consistent_mass_weight <= one(FloatType) || error(
        "fem_consistent_mass_weight must be finite and between zero and one.",
    )

    reference_sound_speed = Float64(bounded_regions[1]["sound_speed_m_per_s"])
    reference_density = Float64(bounded_regions[1]["density_kg_per_m3"])
    for region in bounded_regions
        isapprox(
            Float64(region["sound_speed_m_per_s"]),
            reference_sound_speed;
            rtol=1e-9,
            atol=0,
        ) && isapprox(
            Float64(region["density_kg_per_m3"]),
            reference_density;
            rtol=1e-9,
            atol=0,
        ) || error(
            "Interior FEM solving currently requires one shared sound speed and density.",
        )
    end
    sound_speed = FloatType(reference_sound_speed)
    density = FloatType(reference_density)

    mesh_setup_started = time_ns()
    fem_domains = aggregate_fem_domains(meshes, bounded_regions, boundaries, FloatType;
        moving_boundary_ids=Set(String(id) for component in components for id in component["boundary_ids"]))
    fem_mesh = fem_domains.mesh
    symmetry_tolerance = symmetry_plane_tolerance(fem_mesh.vertices)
    fem_mesh = VolumeMesh(
        snap_symmetry_plane_vertices(
            fem_mesh.vertices,
            symmetry_mode;
            tolerance=symmetry_tolerance,
        ),
        fem_mesh.tetrahedra,
        fem_mesh.tetra_physical_tags,
        fem_mesh.boundary_faces,
        fem_mesh.boundary_physical_tags,
        fem_mesh.physical_names,
        fem_mesh.quadratic_tetrahedra,
        fem_mesh.quadratic_boundary_faces,
    )
    validate_volume_symmetry_fundamental_domain!(
        fem_mesh,
        symmetry_mode;
        tolerance=symmetry_tolerance,
    )
    mesh_setup_s = (time_ns() - mesh_setup_started) / 1.0e9

    cache_started = time_ns()
    stiffness, consistent_mass = assemble_fem_matrices(fem_mesh)
    mass = blend_fem_mass_matrix(consistent_mass, fem_consistent_mass_weight)
    bulk_loss_mass = spdiagm(
        0 => FloatType.(fem_domains.bulk_loss_factor_by_vertex),
    ) * mass
    # Requests with porous regions form sum_r a_r K_r + b_r M_r on the air pattern;
    # air-only requests keep the original operator arithmetic (bit-identical results).
    # Region seams also take this path: each region's air bulk loss then acts on its own
    # elements, which per-vertex row scaling cannot express at shared seam nodes.
    region_operator = fem_domains.has_porous_regions || !isempty(fem_domains.region_seams) ?
                      prepare_region_fem_operator(
        fem_mesh,
        [domain.tetrahedron_range for domain in fem_domains.domains],
        [domain.material for domain in fem_domains.domains],
        stiffness,
        consistent_mass;
        consistent_mass_weight=fem_consistent_mass_weight,
    ) : nothing
    wall_operators = [
        begin
            face_indices = findall(==(Int(spec.tag)), fem_mesh.boundary_physical_tags)
            isempty(face_indices) && error(
                "Wall-impedance boundary $(repr(spec.boundary_id)) contains no selected FEM faces.",
            )
            (
                boundary_id=spec.boundary_id,
                matrix=assemble_boundary_mass_matrix(
                    fem_mesh,
                    face_indices,
                    collect(1:length(fem_mesh.vertices)),
                ),
                thickness_m=FloatType(spec.thickness_m),
                flow_resistivity_pa_s_per_m2=FloatType(spec.flow_resistivity_pa_s_per_m2),
            )
        end
        for spec in fem_domains.wall_impedances
    ]
    thermoviscous_operator = prepare_thermoviscous_operator(
        fem_mesh, fem_domains.thermoviscous_walls; symmetry_mode=symmetry_mode)
    termination_operators = [
        begin
            face_indices = findall(==(Int(spec.tag)), fem_mesh.boundary_physical_tags)
            isempty(face_indices) && error(
                "Plane-wave tube termination $(repr(spec.boundary_id)) contains no selected FEM faces.",
            )
            (
                boundary_id=spec.boundary_id,
                matrix=assemble_boundary_mass_matrix(
                    fem_mesh,
                    face_indices,
                    collect(1:length(fem_mesh.vertices)),
                ),
            )
        end
        for spec in fem_domains.plane_wave_terminations
    ]
    empty_bem_mesh = BoundaryMesh(
        SVector{3,FloatType}[],
        NTuple{3,Int}[],
        Int[],
    )
    transducers, transducer_index_by_component_id = electrodynamic_transducers_from_wire(
        components,
        boundaries,
        fem_domains.fem_boundary_tag_by_id,
        Dict{String,Int}(),
        fem_mesh,
        empty_bem_mesh,
        FloatType,
        symmetry_mode,
    )
    transducer_operators = assemble_transducer_operators(
        fem_mesh,
        empty_bem_mesh,
        transducers,
    )
    cache_setup_s = (time_ns() - cache_started) / 1.0e9

    excitation_port_ids = String.(request["excitation_port_ids"])
    isempty(excitation_port_ids) && error("Interior FEM solving requires at least one excitation port.")
    excitations = NamedTuple[]
    for port_id in excitation_port_ids
        port = object_by_id(ports, port_id, "excitation port")
        component = object_by_id(components, String(port["component_id"]), "component")
        port_kind = String(port["kind"])
        component_kind = String(component["kind"])
        if port_kind == "normal_velocity" && component_kind == "ideal_velocity_source"
            parameters = get(component, "parameters", Dict{String,Any}())
            raw_weights = get(parameters, "boundary_motion_weights", Dict{String,Any}())
            tags = Int[]
            weights = FloatType[]
            for boundary_id_value in component["boundary_ids"]
                boundary_id = String(boundary_id_value)
                boundary = object_by_id(boundaries, boundary_id, "boundary")
                String(boundary["kind"]) == "moving" || error(
                    "Prescribed-velocity component $(repr(String(component["id"]))) references " *
                    "non-moving boundary $(repr(boundary_id)).",
                )
                tag = get(fem_domains.fem_boundary_tag_by_id, boundary_id, 0)
                tag > 0 || error(
                    "Interior prescribed-velocity boundary $(repr(boundary_id)) did not resolve to a FEM tag.",
                )
                weight = FloatType(get(raw_weights, boundary_id, 1))
                isfinite(weight) && weight > zero(FloatType) || error(
                    "Prescribed-velocity boundary weights must be finite and positive.",
                )
                push!(tags, tag)
                push!(weights, weight)
            end
            isempty(tags) && error(
                "Prescribed-velocity component $(repr(String(component["id"]))) has no moving FEM boundary.",
            )
            push!(excitations, (kind=:normal_velocity, tags=tags, weights=weights, transducer_index=0))
        elseif port_kind == "voltage" && component_kind == "electrodynamic_transducer"
            transducer_index = get(transducer_index_by_component_id, String(component["id"]), 0)
            transducer_index > 0 || error(
                "Voltage excitation $(repr(port_id)) did not resolve to an electrodynamic transducer.",
            )
            push!(
                excitations,
                (kind=:voltage, tags=Int[], weights=FloatType[], transducer_index=transducer_index),
            )
        else
            error("Interior excitation port $(repr(port_id)) is incompatible with its component.")
        end
    end

    outputs = get(request, "outputs", Any[])
    frequencies = Float64.(request["frequencies_hz"])
    cancel_path = get(request, "cancel_path", nothing)
    cancel_requested() = cancel_path !== nothing && isfile(String(cancel_path))
    solved_count = 0
    for (frequency_index, frequency_hz_value) in enumerate(frequencies)
        cancel_requested() && return (cancelled=true, solved_count=solved_count)
        frequency_hz = FloatType(frequency_hz_value)
        omega = FloatType(2pi) * frequency_hz
        wavenumber = omega / sound_speed
        assembly_started = time_ns()
        fem_system = isnothing(region_operator) ? assemble_fem_dynamic_stiffness(
            stiffness,
            mass,
            wavenumber;
            bulk_loss_mass=bulk_loss_mass,
        ) : assemble_region_fem_operator(region_operator, omega, density, sound_speed)
        fem_system = add_thermoviscous_terms(
            fem_system, thermoviscous_operator, frequency_hz, sound_speed, density)
        for operator in wall_operators
            admittance = miki_rigid_backed_surface_admittance(
                frequency_hz,
                sound_speed,
                density,
                operator.thickness_m,
                operator.flow_resistivity_pa_s_per_m2,
            )
            fem_system -= neumann_scale(density, omega) * admittance .* operator.matrix
        end
        for operator in termination_operators
            fem_system -= Complex{FloatType}(0, outgoing_wavenumber(wavenumber)) .* operator.matrix
        end

        fem_count = length(fem_mesh.vertices)
        transducer_count = length(transducers)
        mechanical_range = transducer_count == 0 ?
                           (1:0) :
                           ((fem_count + 1):(fem_count + transducer_count))
        electrical_range = transducer_count == 0 ?
                           (1:0) :
                           ((fem_count + transducer_count + 1):(fem_count + 2 * transducer_count))
        system_order = fem_count + 2 * transducer_count
        coupled = if transducer_count == 0
            SparseMatrixCSC{ComplexF64,Int}(fem_system)
        else
            normal_derivative_scale = neumann_scale(density, omega)
            fem_motion = -normal_derivative_scale .* Complex{FloatType}.(
                transducer_operators.fem_surface,
            )
            fem_force = -Complex{FloatType}.(transpose(transducer_operators.fem_force))
            mechanical_impedance = Complex{FloatType}[
                BeatEngineCoupled.mechanical_impedance(
                    transducer,
                    omega,
                    density,
                    sound_speed,
                )
                for transducer in transducers
            ]
            electrical_impedance = Complex{FloatType}[
                BeatEngineCoupled.electrical_impedance(transducer, omega)
                for transducer in transducers
            ]
            force_factor = Complex{FloatType}[transducer.bl_n_per_a for transducer in transducers]
            sparse_system = [
                fem_system fem_motion spzeros(Complex{FloatType}, fem_count, transducer_count)
                fem_force spdiagm(0 => mechanical_impedance) -spdiagm(0 => force_factor)
                spzeros(Complex{FloatType}, transducer_count, fem_count) spdiagm(0 => force_factor) spdiagm(0 => electrical_impedance)
            ]
            SparseMatrixCSC{ComplexF64,Int}(sparse_system)
        end
        factorization = lu(coupled)
        assembly_s = (time_ns() - assembly_started) / 1.0e9

        rhs = zeros(ComplexF64, system_order, length(excitations))
        for (column, excitation) in enumerate(excitations)
            if excitation.kind == :normal_velocity
                for (tag, weight) in zip(excitation.tags, excitation.weights)
                    rhs[1:fem_count, column] .+= ComplexF64.(
                        assemble_prescribed_velocity_load(
                            fem_mesh,
                            tag,
                            density,
                            omega,
                            Complex{FloatType}(weight, 0),
                        ),
                    )
                end
            else
                rhs[first(electrical_range) + excitation.transducer_index - 1, column] =
                    ComplexF64(transducer_reference_voltage_v)
            end
        end
        solve_started = time_ns()
        solution = factorization \ rhs
        solve_s = (time_ns() - solve_started) / 1.0e9
        fem_pressures = [
            Complex{FloatType}.(solution[1:fem_count, column])
            for column in axes(solution, 2)
        ]
        diaphragm_velocities = [
            Complex{FloatType}.(solution[mechanical_range, column])
            for column in axes(solution, 2)
        ]
        voice_coil_currents = [
            Complex{FloatType}.(solution[electrical_range, column])
            for column in axes(solution, 2)
        ]

        quantities = Dict{String,Any}[]
        for output in outputs
            quantity = String(output["quantity"])
            if quantity == "fem_nodal_pressure"
                push!(
                    quantities,
                    quantity_wire(
                        output,
                        rows([region_node_values(p, fem_domains.domains) for p in fem_pressures], FloatType),
                        "Pa",
                        ["excitation", "fem_node"],
                        metadata=Dict(
                            "mesh_ids" => [domain.mesh_id for domain in fem_domains.domains],
                            "region_ids" => [domain.id for domain in fem_domains.domains],
                            "node_offsets" => [domain.node_offset for domain in fem_domains.domains],
                            "node_counts" => [domain.vertex_count for domain in fem_domains.domains],
                        ),
                    ),
                )
            elseif quantity == "diaphragm_velocity"
                push!(
                    quantities,
                    quantity_wire(
                        output,
                        rows(diaphragm_velocities, FloatType),
                        "m/s",
                        ["excitation", "transducer"],
                        metadata=Dict("component_ids" => [transducer.id for transducer in transducers]),
                    ),
                )
            elseif quantity == "voice_coil_current"
                push!(
                    quantities,
                    quantity_wire(
                        output,
                        rows(voice_coil_currents, FloatType),
                        "A",
                        ["excitation", "transducer"],
                        metadata=Dict("component_ids" => [transducer.id for transducer in transducers]),
                    ),
                )
            else
                error("Unsupported interior FEM output quantity: $quantity")
            end
        end
        relative_residual = maximum(
            norm(coupled * solution[:, column] - rhs[:, column]) /
            max(norm(rhs[:, column]), eps(Float64))
            for column in axes(solution, 2)
        )
        diagnostics = Dict{String,Any}(
            "precision" => precision_name,
            "forced_float64" => forced_float64,
            "linear_backend" => "cpu",
            "linear_solver" => "cpu_umfpack_sparse_lu_fp64",
            "symmetry" => String(symmetry_mode),
            "formulation" => "interior_fem_sparse",
            "fem_consistent_mass_weight" => fem_consistent_mass_weight,
            "full_system_order" => system_order,
            "solved_system_order" => system_order,
            "bounded_region_count" => length(bounded_regions),
            "interface_count" => 0,
            "transducer_count" => transducer_count,
            "transducer_reference_voltage_v" => transducer_reference_voltage_v,
            "plane_wave_termination_boundary_ids" => [
                operator.boundary_id for operator in termination_operators
            ],
            "wall_impedance_boundary_ids" => [operator.boundary_id for operator in wall_operators],
            thermoviscous_diagnostics(thermoviscous_operator, fem_domains.thermoviscous_walls,
                frequency_hz, sound_speed, density)...,
            "relative_residual" => relative_residual,
            (isnothing(region_operator) ? () : ("fem_region_materials" => region_material_diagnostics(
                [domain.id for domain in fem_domains.domains], region_operator.materials,
                frequency_hz_value, density, sound_speed),))...,
            (isempty(fem_domains.region_seams) ? () :
             ("fem_region_seams" => region_seams_wire(fem_domains.region_seams),))...,
            "timings" => Dict(
                "assembly_s" => assembly_s,
                "solve_s" => solve_s,
                "field_s" => 0.0,
                "mesh_setup_s" => frequency_index == 1 ? mesh_setup_s : 0.0,
                "cache_setup_s" => frequency_index == 1 ? cache_setup_s : 0.0,
            ),
        )
        result = Dict(
            "schema_version" => 2,
            "freq_hz" => frequency_hz_value,
            "excitation_port_ids" => excitation_port_ids,
            "quantities" => quantities,
            "diagnostics" => diagnostics,
        )
        record_result_provenance!(result, request)
        if event_mode
            println(JSON.json(Dict("type" => "result", "result" => result)))
        else
            println(JSON.json(result))
        end
        flush(stdout)
        solved_count += 1
    end
    return (cancelled=false, solved_count=solved_count)
end

function solve_request(request; event_mode=false)
    convention = get(get(request, "solver_options", Dict()), "phasor_convention", NEGATIVE_TIME_PHASOR)
    return with_phasor_convention(convention) do
        solve_request_impl(request; event_mode=event_mode)
    end
end

"""
    _condensed_split_timings(system, solutions) -> Dict

Sub-stage timings of the condensed solver when it records them: `interface_elim_<key>_s` from the
build and `solve_<key>_s` from the solve. Empty for other formulations.
"""
function _condensed_split_timings(system, solutions)
    timings = Dict{String,Any}()
    if hasproperty(system, :timings) && hasproperty(system.timings, :interface_elimination_split)
        for (key, value) in system.timings.interface_elimination_split
            timings["interface_elim_$(key)_s"] = value
        end
    end
    split = isempty(solutions) || !hasproperty(first(solutions), :solve_split) ? nothing :
            first(solutions).solve_split
    if !isnothing(split)
        for (key, value) in split
            timings["solve_$(key)_s"] = value
        end
    end
    return timings
end

function solve_request_impl(request; event_mode=false)
    validate_system_request(request)
    BeatEngineContract.BeatEngineProvenance.engine_identity()
    BeatEngineContract.BeatEngineProvenance.runtime_identity()
    RUN_MESH_PROVENANCE[] = [BeatEngineContract.BeatEngineMeshData.mesh_provenance(
        mesh, BeatEngineContract.BeatEngineProvenance.file_hash) for mesh in request["compiled_system"]["meshes"]]
    cancel_path = get(request, "cancel_path", nothing)
    cancel_requested() = cancel_path !== nothing && isfile(String(cancel_path))
    cancel_requested() && return (cancelled=true, solved_count=0)
    system = request["compiled_system"]
    meshes = system["meshes"]
    regions = system["regions"]
    boundaries = system["boundaries"]
    components = system["components"]
    ports = system["excitation_ports"]
    interfaces = system["interfaces"]

    bounded_regions = [region for region in regions if String(region["kind"]) == "bounded_air"]
    unbounded_regions = [region for region in regions if String(region["kind"]) == "unbounded_air"]
    if !isempty(bounded_regions) && isempty(unbounded_regions)
        for component in components
            String(component["kind"]) == "ideal_velocity_source" || continue
            parameters = component["parameters"]
            get(parameters, "motion_profile", "uniform_normal") == "uniform_normal" &&
                !haskey(parameters, "motion_axis") && continue
            get(parameters, "motion_profile", "uniform_normal") == "rigid_translation" || error(
                "Prescribed-source motion_axis requires motion_profile=rigid_translation.",
            )
            exterior_ids = Set(String(region["id"]) for region in unbounded_regions)
            all(boundary_id -> String(object_by_id(boundaries, String(boundary_id), "boundary")["region_id"]) in exterior_ids,
                component["boundary_ids"]) || error(
                "Rigid-translation ideal sources require exterior-only boundary assignments.",
            )
        end
    end

    for output in get(request, "outputs", Any[])
        if String(output["quantity"]) == "interface_radiated_pressure"
            (!isempty(interfaces) && !isempty(bounded_regions) && !isempty(unbounded_regions)) ||
                error("Interface radiation requires a coupled system with FEM-BEM interfaces.")
            points = get(get(output, "options", Dict{String,Any}()), "points_m", Any[])
            (!isempty(points) && all(point -> point isa AbstractVector && length(point) == 3 &&
                all(value -> value isa Real && !(value isa Bool) && isfinite(value), point), points)) ||
                error("Interface radiation requires finite observation points with shape (point, 3).")
        end
    end
    isempty(unbounded_regions) && return solve_interior_request(
        request,
        system,
        bounded_regions;
        event_mode=event_mode,
    )
    length(unbounded_regions) == 1 || error("Coupled backend currently requires exactly one unbounded region.")
    unbounded_region = only(unbounded_regions)
    isempty(bounded_regions) && return solve_exterior_request(
        request,
        system,
        unbounded_region;
        event_mode=event_mode,
    )
    reference_sound_speed = Float64(bounded_regions[1]["sound_speed_m_per_s"])
    reference_density = Float64(bounded_regions[1]["density_kg_per_m3"])
    for region in regions
        isapprox(
            Float64(region["sound_speed_m_per_s"]),
            reference_sound_speed;
            rtol=1e-9,
            atol=0,
        ) && isapprox(
            Float64(region["density_kg_per_m3"]),
            reference_density;
            rtol=1e-9,
            atol=0,
        ) || error(
            "Coupled backend currently requires one shared sound speed and density across all regions.",
        )
    end

    solver_options = get(request, "solver_options", Dict{String,Any}())
    precision_name = lowercase(String(get(solver_options, "precision", "float64")))
    FloatType = if precision_name in ("float32", "complex64")
        Float32
    elseif precision_name in ("float64", "complex128")
        Float64
    else
        error("Unsupported coupled precision: $precision_name. Expected float32 or float64.")
    end
    bem_backend = Symbol(lowercase(String(get(solver_options, "bem_backend", "cpu"))))
    bem_backend in (:cpu, :cuda, :rocm, :metal) ||
        error("Unsupported coupled BEM backend: $bem_backend. Expected cpu, cuda, rocm, or metal.")
    precision_name, bem_backend, forced_float64 = beat_forced_precision(precision_name, bem_backend)
    forced_float64 === nothing || (FloatType = Float64)
    # The CPU and CUDA coupled paths (condensed and monolithic) form per-region material
    # operators. ROCm and Metal are not qualified for porous regions yet: refuse rather than
    # solve a porous fill unverified (the worker's backend capabilities say the same).
    porous_region_ids = [String(region["id"]) for region in bounded_regions
                         if is_porous(parse_region_material(region["loss_model"], Float64))]
    isempty(porous_region_ids) || bem_backend in BeatEngineCore.PER_REGION_MATERIAL_BACKENDS || error(
        "Porous region materials are not supported on the $(bem_backend) backend in coupled FEM-BEM " *
        "solves (regions $(join(repr.(porous_region_ids), ", "))); use the " *
        "$(BeatEngineCore.per_region_material_backends_text()) backend.")
    symmetry_mode = BeatEngineCore.normalized_symmetry_mode(
        get(solver_options, "symmetry", "off"),
    )
    transducer_reference_voltage_v = FloatType(
        get(
            solver_options,
            "transducer_reference_voltage_v",
            DEFAULT_TRANSDUCER_REFERENCE_VOLTAGE_V,
        ),
    )
    isfinite(transducer_reference_voltage_v) && transducer_reference_voltage_v > zero(FloatType) || error(
        "transducer_reference_voltage_v must be finite and positive.",
    )
    outputs = get(request, "outputs", Any[])
    # BLAB_COUPLED_INTERFACE_RADIATION=off drops the per-interface radiation decomposition (the GUI's
    # "interface radiation" plot). It costs a second dense LU of the BEM matrix and keeps that factor
    # (8 N^2 bytes) for the whole frequency; Boundary Lab treats a missing decomposition as absent.
    if lowercase(strip(get(ENV, "BLAB_COUPLED_INTERFACE_RADIATION", "on"))) in ("off", "0", "false", "no")
        outputs = Any[output for output in outputs if String(output["quantity"]) != "interface_radiated_pressure"]
    end
    field_points_by_output = parse_field_output_points(outputs, FloatType)
    field_batch = exterior_field_output_batch(outputs, field_points_by_output, bem_backend)
    metal_field_batch = exterior_metal_field_output_batch(outputs, field_points_by_output, bem_backend)
    mesh_setup_started = time_ns()
    fem_domains = aggregate_fem_domains(
        meshes,
        bounded_regions,
        boundaries,
        FloatType;
        moving_boundary_ids=Set(String(id) for component in components for id in component["boundary_ids"]),
    )
    fem_mesh = fem_domains.mesh
    # Per-region materials (CPU, CUDA) for requests with porous regions or region seams, as in
    # the interior solve: each region's air bulk loss then acts on its own elements. Requests
    # with neither keep the original air operator arithmetic (bit-identical results). ROCm and
    # Metal still scale mass rows per node, so their seams need equal bulk loss.
    coupled_per_region = bem_backend in BeatEngineCore.PER_REGION_MATERIAL_BACKENDS &&
                         (fem_domains.has_porous_regions || !isempty(fem_domains.region_seams))
    coupled_per_region || require_uniform_seam_bulk_loss(fem_domains)
    coupled_fem_regions = coupled_per_region ? (
        tetrahedron_ranges=[domain.tetrahedron_range for domain in fem_domains.domains],
        materials=[domain.material for domain in fem_domains.domains],
    ) : nothing
    bem_domain = aggregate_bem_region(meshes, unbounded_region, boundaries, FloatType)
    bem_mesh = bem_domain.mesh
    symmetry_tolerance = max(
        symmetry_plane_tolerance(fem_mesh.vertices),
        symmetry_plane_tolerance(bem_mesh.vertices),
    )
    fem_mesh = VolumeMesh(
        snap_symmetry_plane_vertices(
            fem_mesh.vertices,
            symmetry_mode;
            tolerance=symmetry_tolerance,
        ),
        fem_mesh.tetrahedra,
        fem_mesh.tetra_physical_tags,
        fem_mesh.boundary_faces,
        fem_mesh.boundary_physical_tags,
        fem_mesh.physical_names,
        fem_mesh.quadratic_tetrahedra,
        fem_mesh.quadratic_boundary_faces,
    )
    bem_mesh = snap_symmetry_planes(
        bem_mesh,
        symmetry_mode;
        tolerance=symmetry_tolerance,
    )
    validate_volume_symmetry_fundamental_domain!(
        fem_mesh,
        symmetry_mode;
        tolerance=symmetry_tolerance,
    )
    validate_symmetry_fundamental_domain!(
        bem_mesh,
        symmetry_mode;
        tolerance=symmetry_tolerance,
    )
    validate_compiled_ground_volume!(
        fem_mesh,
        symmetry_mode;
        tolerance=symmetry_tolerance,
    )
    validate_compiled_ground_domain!(
        bem_mesh,
        symmetry_mode;
        min_clearance_m=Float64(get(solver_options, "ground_plane_min_clearance_m", 0.0)),
        tolerance=symmetry_tolerance,
    )
    combined_interfaces = combined_interface_map_from_wire(
        interfaces,
        fem_domains,
        boundaries,
        bem_domain,
    )
    interface_averages = interface_average_weights(
        fem_mesh, combined_interfaces.maps, combined_interfaces.ranges, FloatType,
    )
    interface_map = combined_interfaces.map
    mesh_setup_s = (time_ns() - mesh_setup_started) / 1.0e9
    sound_speed = FloatType(reference_sound_speed)
    density = FloatType(reference_density)
    bem_boundary_tag_by_id = bem_domain.boundary_tag_by_id
    transducers, transducer_index_by_component_id = electrodynamic_transducers_from_wire(
        components,
        boundaries,
        fem_domains.fem_boundary_tag_by_id,
        bem_boundary_tag_by_id,
        fem_mesh,
        bem_mesh,
        FloatType,
        symmetry_mode,
    )
    transducer_operators = assemble_transducer_operators(
        fem_mesh,
        bem_mesh,
        transducers,
    )
    excitation_port_ids = String.(request["excitation_port_ids"])
    isempty(excitation_port_ids) && error("Coupled solve requires at least one excitation port.")
    excitations = NamedTuple[]
    prescribed_bem_rows = Int[]
    prescribed_bem_cols = Int[]
    prescribed_bem_values = FloatType[]
    prescribed_bem_count = 0
    for port_id in excitation_port_ids
        port = object_by_id(ports, port_id, "excitation port")
        component = object_by_id(components, String(port["component_id"]), "component")
        port_kind = String(port["kind"])
        component_kind = String(component["kind"])
        if port_kind == "normal_velocity" && component_kind == "ideal_velocity_source"
            parameters = get(component, "parameters", Dict{String,Any}())
            raw_weights = get(parameters, "boundary_motion_weights", Dict{String,Any}())
            raw_weights isa AbstractDict || error("boundary_motion_weights must be an object.")
            if haskey(parameters, "motion_profile") || haskey(parameters, "motion_axis")
                unrelated = setdiff(Set(String.(keys(raw_weights))), Set(String.(component["boundary_ids"])))
                isempty(unrelated) || error("Prescribed boundary motion weights reference unrelated boundaries.")
            end
            candidate_boundaries = [
                object_by_id(boundaries, String(boundary_id), "boundary")
                for boundary_id in component["boundary_ids"]
            ]
            fem_boundary_tags = Int[]
            fem_boundary_weights = FloatType[]
            bem_boundary_tags = Int[]
            bem_boundary_weights = FloatType[]
            for boundary in candidate_boundaries
                boundary_id = String(boundary["id"])
                String(boundary["kind"]) == "moving" || error(
                    "Prescribed-velocity component $(repr(String(component["id"]))) " *
                    "references non-moving boundary $(repr(boundary_id)).",
                )
                weight = FloatType(get(raw_weights, boundary_id, 1))
                isfinite(weight) && weight > zero(FloatType) || error(
                    "Prescribed-velocity boundary motion weights must be finite and greater than zero.",
                )
                if haskey(fem_domains.fem_boundary_tag_by_id, boundary_id)
                    tag = fem_domains.fem_boundary_tag_by_id[boundary_id]
                    any(==(tag), fem_mesh.boundary_physical_tags) || error(
                        "Moving boundary tag $tag is not on the selected FEM volume groups.",
                    )
                    push!(fem_boundary_tags, tag)
                    push!(fem_boundary_weights, weight)
                elseif haskey(bem_boundary_tag_by_id, boundary_id)
                    tag = bem_boundary_tag_by_id[boundary_id]
                    any(==(tag), bem_mesh.physical_tags) || error(
                        "Moving boundary tag $tag is not present in the exterior BEM mesh.",
                    )
                    push!(bem_boundary_tags, tag)
                    push!(bem_boundary_weights, weight)
                else
                    error(
                        "Prescribed-velocity component $(repr(String(component["id"]))) " *
                        "references boundary $(repr(boundary_id)) outside the active acoustic regions.",
                    )
                end
            end
            isempty(fem_boundary_tags) && isempty(bem_boundary_tags) && error(
                "Prescribed-velocity component $(repr(String(component["id"]))) " *
                "must own at least one moving FEM or BEM boundary.",
            )
            motion_axis = prescribed_motion_axis(parameters, symmetry_mode, FloatType)
            bem_source_index = 0
            if !isempty(bem_boundary_tags)
                prescribed_bem_count += 1
                bem_source_index = prescribed_bem_count
                weight_by_tag = Dict(zip(bem_boundary_tags, bem_boundary_weights))
                for face_index in eachindex(bem_mesh.faces)
                    weight = get(
                        weight_by_tag,
                        bem_mesh.physical_tags[face_index],
                        zero(FloatType),
                    )
                    weight == zero(FloatType) && continue
                    push!(prescribed_bem_rows, face_index)
                    push!(prescribed_bem_cols, bem_source_index)
                    motion = motion_axis === nothing ? weight :
                        weight * dot(motion_axis, bem_mesh.normals[face_index])
                    push!(prescribed_bem_values, motion)
                end
            end
            push!(
                excitations,
                (
                    kind=:normal_velocity,
                    fem_boundary_tags=fem_boundary_tags,
                    fem_boundary_weights=fem_boundary_weights,
                    motion_axis=motion_axis,
                    bem_source_index=bem_source_index,
                    transducer_index=0,
                    amplitude=Complex{FloatType}(1, 0),
                ),
            )
        elseif port_kind == "voltage" && component_kind == "electrodynamic_transducer"
            transducer_index = get(
                transducer_index_by_component_id,
                String(component["id"]),
                0,
            )
            transducer_index > 0 || error(
                "Voltage port $port_id references an unresolved electrodynamic component.",
            )
            push!(
                excitations,
                (
                    kind=:voltage,
                    radiator_tag=0,
                    transducer_index=transducer_index,
                    amplitude=Complex{FloatType}(
                        transducer_reference_voltage_v,
                        0,
                    ),
                ),
            )
        else
            error(
                "Excitation port $port_id kind $(repr(port_kind)) is incompatible with " *
                "component kind $(repr(component_kind)).",
            )
        end
    end
    prescribed_bem_normal_velocity = sparse(
        prescribed_bem_rows,
        prescribed_bem_cols,
        prescribed_bem_values,
        length(bem_mesh.faces),
        prescribed_bem_count,
    )

    quadrature_order = Int(get(solver_options, "quadrature_order", 2))
    singular_order = Int(get(solver_options, "singular_order", 2))
    validation_diagnostics = Bool(get(solver_options, "validation_diagnostics", true))
    cache_frequency_invariant = Bool(get(solver_options, "cache_frequency_invariant", true))
    coupled_bem_assembly = Symbol(lowercase(String(get(solver_options, "coupled_bem_assembly", "auto"))))
    coupled_bem_image_fusion = Bool(get(solver_options, "coupled_bem_image_fusion", true))
    coupled_bem_max_registers = Int(get(solver_options, "coupled_bem_max_registers", 0))
    effective_bem_assembly = BeatEngineCoupled.resolve_coupled_bem_assembly(
        coupled_bem_assembly, bem_backend, validation_diagnostics)
    (coupled_bem_max_registers == 0 || 32 <= coupled_bem_max_registers <= 255) ||
        error("coupled_bem_max_registers must be 0 or 32 through 255.")
    static_condensation_requested = Bool(
        get(
            solver_options,
            "static_condensation",
            !validation_diagnostics,
        ),
    )
    static_condensation = static_condensation_requested
    rom_requested = any(String(output["quantity"]) in SPEAKER_ROM_QUANTITIES for output in outputs)
    rocm_transducer_condensation = !rom_requested &&
        isnothing(get(solver_options, "speaker_rom_rank_experiment", nothing)) &&
        BeatEngineCoupled._rocm_transducer_condensation_enabled(bem_backend, static_condensation, transducers)
    transducer_fem_vertices = isempty(transducers) ?
                              Int[] :
                              unique(findnz(transducer_operators.fem_surface)[1])
    retained_fem_vertices = sort(unique(vcat(
        interface_map.fem_vertex_indices,
        rocm_transducer_condensation ? Int[] : transducer_fem_vertices,
    )))
    # CPU condensation is deliberately isolated from the accelerator implementations. CUDA
    # continues to use cuDSS and ROCm continues to use the hybrid CPU-Schur/ROCm-dense path in
    # BeatEngineCoupled. Metal has no GPU LU, so it uses the CPU condensed solver with its
    # BEM operators assembled on the GPU.
    # BLAB_CUDA_CONDENSED=on (issue #21) sends CUDA through the condensed solver as well: GPU BEM
    # assembly, host condensation and interface elimination, GPU dense LU with host refinement.
    use_condensed_solver = static_condensation && (bem_backend in (:cpu, :metal) ||
        (bem_backend == :cuda && BeatEngineCoupledCondensed._cuda_condensed_enabled()))
    quadrature_selections = if use_condensed_solver || bem_backend == :rocm
        mode = lowercase(String(get(solver_options, "regular_quadrature_mode", "fixed")))
        mode in ("fixed", "wavelength") || error(
            "Unsupported regular quadrature mode: $mode. Expected fixed or wavelength.",
        )
        [
            mode == "fixed" ?
            (
                order=quadrature_order, base_order=quadrature_order, mode=mode,
                mesh_stat=nothing, area=nothing, length=nothing, kh=nothing,
                q1_max=nothing, q2_max=nothing,
            ) :
            merge(
                wavelength_quadrature_order(
                    bem_mesh.areas,
                    FloatType(frequency_value),
                    sound_speed,
                    quadrature_order;
                    mesh_stat=lowercase(String(get(solver_options, "wavelength_mesh_stat", "p90"))),
                    q1_max=Float64(get(solver_options, "wavelength_kh_q1_max", 0.0)),
                    q2_max=Float64(get(solver_options, "wavelength_kh_q2_max", 2.0)),
                ),
                (mode=mode,),
            )
            for frequency_value in request["frequencies_hz"]
        ]
    else
        nothing
    end
    if CONDENSED_MODEL_HOOK[] !== nothing && use_condensed_solver
        CONDENSED_MODEL_HOOK[]((;
            fem_mesh, bem_mesh, interface_map, sound_speed, density, quadrature_order, singular_order,
            symmetry_mode, retained_fem_vertices, transducers, transducer_operators,
            prescribed_bem_normal_velocity, excitations, bem_backend,
            bulk_loss_factor_by_vertex=fem_domains.bulk_loss_factor_by_vertex,
            wall_impedances=fem_domains.wall_impedances, thermoviscous_walls=fem_domains.thermoviscous_walls,
            allow_transducer_condensation=!rom_requested &&
                isnothing(get(solver_options, "speaker_rom_rank_experiment", nothing)),
        ))
    end
    coupled_cache = nothing
    rocm_quadrature_caches = Dict{Int,Any}()
    cache_setup_s = 0.0
    solved_count = 0
    cancelled = cancel_requested()
    cancelled && return (cancelled=true, solved_count=solved_count)
    if cache_frequency_invariant
        cache_setup_started = time_ns()
        coupled_cache = if use_condensed_solver
            prepare_condensed_coupled_cache(
                fem_mesh,
                bem_mesh,
                interface_map;
                quadrature_order=quadrature_order,
                regular_quadrature_orders=sort(
                    unique(selection.order for selection in quadrature_selections),
                ),
                singular_order=singular_order,
                symmetry_mode=symmetry_mode,
                retained_fem_vertices=retained_fem_vertices,
                bulk_loss_factor_by_vertex=fem_domains.bulk_loss_factor_by_vertex,
                wall_impedances=fem_domains.wall_impedances,
                thermoviscous_walls=fem_domains.thermoviscous_walls,
                bem_backend=bem_backend,
                fem_regions=coupled_fem_regions,
            )
        else
            prepare_coupled_cache(
                fem_mesh,
                bem_mesh,
                interface_map;
                quadrature_order=quadrature_order,
                singular_order=singular_order,
                bem_backend=bem_backend,
                coupled_bem_assembly=effective_bem_assembly,
                symmetry_mode=symmetry_mode,
                retained_fem_vertices=retained_fem_vertices,
                bulk_loss_factor_by_vertex=fem_domains.bulk_loss_factor_by_vertex,
                wall_impedances=fem_domains.wall_impedances,
                thermoviscous_walls=fem_domains.thermoviscous_walls,
                fem_regions=coupled_fem_regions,
            )
        end
        cache_setup_s = (time_ns() - cache_setup_started) / 1.0e9
    end
    radiation_requested = any(String(output["quantity"]) == "interface_radiated_pressure" for output in outputs)
    # Keep source IDs stable when an excitation subset leaves an exterior source
    # silent, or its motion projection happens to be zero.
    radiation_has_other = any(boundary -> String(boundary["region_id"]) == String(unbounded_region["id"]) &&
        String(boundary["kind"]) == "moving", boundaries)
    coupled_system = nothing
    # BLAB_COUPLED_SWEEP_PIPELINE: once the frequencies solved so far show the GPU side on the
    # critical path (`coupled_sweep_pipeline_plan`), assemble and combine the remaining frequencies'
    # BEM operators one frequency ahead while the host condenses, factors, solves and evaluates the
    # current one. Same operators, same algebra: the outputs are bit-identical.
    sweep_pipeline = nothing
    sweep_pipeline_start = 0
    sweep_pipeline_plan = nothing
    # Section times of the sequential frequencies after the first, one row per frequency.
    sweep_pipeline_samples = NTuple{5,Float64}[]
    release_pipelined_operators = produced -> release_condensed_bem_operators!(produced, bem_backend)
    pipeline_frequencies = request["frequencies_hz"]
    produce_operators = index -> assemble_condensed_bem_operators(
        bem_mesh,
        coupled_cache,
        FloatType(pipeline_frequencies[index]),
        sound_speed;
        regular_quadrature_order=quadrature_selections === nothing ? nothing :
                                 quadrature_selections[index].order,
        singular_order=singular_order,
    )
    # Two more combined operator sets (the one queued and the one being built) live beside the
    # sweep's own: the dense Burton-Miller matrix, its right-hand-side operator and `-C Q`.
    pipeline_in_flight_bytes = sizeof(Complex{FloatType}) * length(bem_mesh.vertices) * (
        length(bem_mesh.vertices) + length(bem_mesh.faces) + length(interface_map.fem_vertex_indices)
    )
    metal_field_points = nothing
    # The condensed CUDA path assembles inside the build only: its producer would need the compact
    # flux columns, and a full C does not fit beside A.
    pipeline_candidate = use_condensed_solver && bem_backend != :cuda && coupled_cache !== nothing &&
                         length(pipeline_frequencies) > 1
    try
        # CPU exterior fields use BLAB_BEAT_CPU_FIELD_KERNEL (default simd), as exterior-only solves do.
        # Read inside the `try` so an invalid value takes the normal error and cleanup path.
        coupled_cpu_field_kernel = exterior_cpu_field_kernel(bem_backend)
        if metal_field_batch !== nothing
            metal_field_points = BeatEngineCore.prepare_metal_field_output_points(metal_field_batch.point_sets)
        end
        continuous_model = if haskey(solver_options, "continuous_speaker_rom")
            println(stderr, "Training continuous Level 3 speaker ROM")
            train_continuous_speaker(request, cancel_requested, bem_backend)
        end
        for (frequency_index, frequency_value) in enumerate(request["frequencies_hz"])
            if cancel_requested()
                cancelled = true
                break
            end
            frequency_hz = FloatType(frequency_value)
            println(stderr, "Coupled $(precision_name)/$(bem_backend): assembling $(frequency_hz) Hz")
            assembly_started = time_ns()
            selected_quadrature_order = quadrature_selections === nothing ? quadrature_order :
                                        quadrature_selections[frequency_index].order
            selected_coupled_cache = coupled_cache
            if bem_backend == :rocm && coupled_cache !== nothing && selected_quadrature_order != quadrature_order
                selected_cache = get!(rocm_quadrature_caches, selected_quadrature_order) do
                    BeatEngineCore.build_rocm_quadrature_cache(bem_mesh, coupled_cache.p1, coupled_cache.dp0,
                        triangle_rule(FloatType, selected_quadrature_order); singular_order, symmetry_mode)
                end
                # FEM, interface, singular and sparse-block buffers are independent
                # of the regular rule and remain owned by the original cache.
                selected_coupled_cache = merge(coupled_cache, (
                    rule=selected_cache.rule,
                    device_cache=selected_cache.device_cache,
                    identity_p1_p1=selected_cache.identity[1],
                    identity_p1_dp0=selected_cache.identity[2],
                    device_identity_cache=selected_cache.device_identity_cache,
                    field_cache=selected_cache.field_cache,
                ))
            end
            coupled_system = if use_condensed_solver
                build_condensed_coupled_system(
                    fem_mesh,
                    bem_mesh,
                    interface_map,
                    frequency_hz,
                    sound_speed,
                    density;
                    quadrature_order=quadrature_order,
                    regular_quadrature_order=quadrature_selections[frequency_index].order,
                    singular_order=singular_order,
                    cache=coupled_cache,
                    bem_backend=bem_backend,
                    validation_diagnostics=validation_diagnostics,
                    retain_interface_radiation=radiation_requested,
                    symmetry_mode=symmetry_mode,
                    bulk_loss_factor_by_vertex=fem_domains.bulk_loss_factor_by_vertex,
                    wall_impedances=fem_domains.wall_impedances,
                    thermoviscous_walls=fem_domains.thermoviscous_walls,
                    transducers=transducers,
                    transducer_operators=transducer_operators,
                    prescribed_bem_normal_velocity=prescribed_bem_normal_velocity,
                    # ROM exports and the rank experiment read transducer surfaces from the Schur block.
                    allow_transducer_condensation=!rom_requested &&
                        isnothing(get(solver_options, "speaker_rom_rank_experiment", nothing)),
                    bem_operators=sweep_pipeline === nothing ? nothing :
                                  () -> take_sweep_assembly!(sweep_pipeline, frequency_index - sweep_pipeline_start + 1),
                    fem_regions=coupled_fem_regions,
                )
            else
                build_coupled_system(
                    fem_mesh,
                    bem_mesh,
                    interface_map,
                    frequency_hz,
                    sound_speed,
                    density;
                    quadrature_order=selected_quadrature_order,
                    singular_order=singular_order,
                    cache=selected_coupled_cache,
                    validation_diagnostics=validation_diagnostics,
                    retain_interface_radiation=radiation_requested,
                    bem_backend=bem_backend,
                    symmetry_mode=symmetry_mode,
                    static_condensation=static_condensation,
                    transducer_condensation=rocm_transducer_condensation,
                    coupled_bem_assembly=coupled_bem_assembly,
                    coupled_bem_image_fusion=coupled_bem_image_fusion,
                    coupled_bem_max_registers=coupled_bem_max_registers,
                    bulk_loss_factor_by_vertex=fem_domains.bulk_loss_factor_by_vertex,
                    wall_impedances=fem_domains.wall_impedances,
                    thermoviscous_walls=fem_domains.thermoviscous_walls,
                    transducers=transducers,
                    transducer_operators=transducer_operators,
                    prescribed_bem_normal_velocity=prescribed_bem_normal_velocity,
                    fem_regions=coupled_fem_regions,
                )
            end
            assembly_s = (time_ns() - assembly_started) / 1.0e9
            if pipeline_candidate && sweep_pipeline === nothing && frequency_index > 1 &&
               (sweep_pipeline_plan === nothing || sweep_pipeline_plan.reason in (:model, :memory))
                timings = coupled_system.timings
                # C is only the combination the producer takes over; R, the rest of the BEM matrix
                # stage (motion and prescribed-source products, an interface-radiation replay LU),
                # stays on the host but runs before the FEM task is collected. The first frequency
                # is left out (one-off compilation and cache costs), and medians keep a one-off
                # spike -- the first frequency at a new quadrature order -- from deciding.
                push!(sweep_pipeline_samples, (
                    timings.bem_operator_s,
                    timings.bem_combine_s,
                    timings.fem_task_s,
                    timings.block_assembly_s + timings.coupled_factorization_s,
                    timings.bem_matrix_s - timings.bem_combine_s,
                ))
                medians = [median(sample[column] for sample in sweep_pipeline_samples) for column in 1:5]
                sweep_pipeline_plan = length(sweep_pipeline_samples) < 2 ? nothing : coupled_sweep_pipeline_plan(
                    (bem_operator_s=medians[1], bem_combine_s=medians[2], fem_task_s=medians[3], host_rest_s=medians[4],
                     retained_s=medians[5]);
                    remaining_frequencies=length(pipeline_frequencies) - frequency_index,
                    bem_backend=bem_backend,
                    in_flight_bytes=pipeline_in_flight_bytes,
                    available_bytes=bem_backend == :metal ? metal_sweep_memory_available() : nothing,
                )
                if sweep_pipeline_plan !== nothing && sweep_pipeline_plan.enabled
                    sweep_pipeline_start = frequency_index + 1
                    sweep_pipeline = start_sweep_assembly_pipeline(
                        step -> produce_operators(sweep_pipeline_start + step - 1),
                        length(pipeline_frequencies) - frequency_index,
                        1,
                        release_pipelined_operators,
                    )
                end
            end
            # BLAB_COUPLED_DEMAND_RECONSTRUCTION: skip the interior back substitution only when every
            # requested output is known not to read interior FEM pressure.
            reconstruct_interior = !(
                use_condensed_solver &&
                BeatEngineCoupledCondensed._demand_reconstruction_enabled(bem_backend) &&
                !validation_diagnostics &&
                isnothing(get(solver_options, "speaker_rom_rank_experiment", nothing)) &&
                all(String(output["quantity"]) in INTERIOR_FREE_COUPLED_OUTPUTS for output in outputs)
            )
            solve_started = time_ns()
            solutions = use_condensed_solver ?
                        solve_condensed_coupled_excitations(
                            coupled_system,
                            excitations;
                            reconstruct_interior=reconstruct_interior,
                        ) :
                        solve_coupled_excitations(coupled_system, excitations)
            solve_s = (time_ns() - solve_started) / 1.0e9
            if CONDENSED_SOLVED_HOOK[] !== nothing && use_condensed_solver
                CONDENSED_SOLVED_HOOK[]((; frequency_index, frequency_hz, system=coupled_system, excitations,
                                         solutions, solve_s))
            end
            interface_error_sets = [
                per_interface_errors(
                    solution,
                    fem_mesh,
                    bem_mesh,
                    combined_interfaces.maps,
                    combined_interfaces.ranges,
                    FloatType,
                )
                for solution in solutions
            ]
            interface_pressure_errors = [
                maximum(errors[1][index] for errors in interface_error_sets)
                for index in eachindex(interfaces)
            ]
            interface_flux_errors = [
                maximum(errors[2][index] for errors in interface_error_sets)
                for index in eachindex(interfaces)
            ]
            field_s = 0.0
            # step 2 of docs/ROADMAP.md (display only): per-point solver-error estimates of field outputs
            field_error_diagnostics = Dict{String,Any}()
            field_error_s = 0.0
            quantities = Dict{String,Any}[]
            rom_options = get(solver_options, "speaker_rom", Dict{String,Any}())
            rom_matrices = if rom_requested
                rom_k, rom_layout = speaker_interior_state_matrix(coupled_system)
                build_parity_petrov_galerkin_rom(
                    coupled_system,
                    rom_k,
                    rom_layout,
                    excitations;
                    rank=Int(get(rom_options, "rank_per_sector", 32)),
                    training_count=Int(get(rom_options, "training_count_per_sector", 96)),
                    validation_count=Int(get(rom_options, "validation_count_per_sector", 24)),
                    symmetry=Symbol(lowercase(String(get(rom_options, "symmetry", "xy")))),
                )
            else
                nothing
            end
            radiation_started = time_ns()
            radiation_traces = radiation_requested ? [
                interface_radiation_traces(coupled_system, solution, combined_interfaces.ranges;
                    include_other=radiation_has_other) for solution in solutions
            ] : nothing
            field_s += (time_ns() - radiation_started) / 1.0e9
            fields_by_excitation = [Dict{String,Any}() for _ in solutions]
            for output in outputs
                quantity = String(output["quantity"])
                if quantity == "fem_nodal_pressure"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows([region_node_values(solution.fem_pressure, fem_domains.domains)
                                  for solution in solutions], FloatType),
                            "Pa",
                            ["excitation", "fem_node"],
                            metadata=Dict(
                                "mesh_ids" => [domain.mesh_id for domain in fem_domains.domains],
                                "region_ids" => [domain.id for domain in fem_domains.domains],
                                "node_offsets" => [
                                    domain.node_offset for domain in fem_domains.domains
                                ],
                                "node_counts" => [
                                    domain.vertex_count for domain in fem_domains.domains
                                ],
                            ),
                        ),
                    )
                elseif quantity == "bem_boundary_pressure"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows([solution.bem_pressure for solution in solutions], FloatType),
                            "Pa",
                            ["excitation", "bem_node"],
                            metadata=Dict(
                                "mesh_ids" => String.(unbounded_region["mesh_ids"]),
                                "vertex_offsets" => [
                                    bem_domain.vertex_offset_by_mesh_id[String(mesh_id)]
                                    for mesh_id in unbounded_region["mesh_ids"]
                                ],
                                "vertex_counts" => [
                                    bem_domain.vertex_count_by_mesh_id[String(mesh_id)]
                                    for mesh_id in unbounded_region["mesh_ids"]
                                ],
                            ),
                        ),
                    )
                elseif quantity == "bem_boundary_neumann"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows([solution.bem_neumann for solution in solutions], FloatType),
                            "Pa/m",
                            ["excitation", "bem_face"],
                            metadata=Dict(
                                "mesh_ids" => String.(unbounded_region["mesh_ids"]),
                                "face_offsets" => [
                                    bem_domain.face_offset_by_mesh_id[String(mesh_id)]
                                    for mesh_id in unbounded_region["mesh_ids"]
                                ],
                                "face_counts" => [
                                    bem_domain.face_count_by_mesh_id[String(mesh_id)]
                                    for mesh_id in unbounded_region["mesh_ids"]
                                ],
                            ),
                        ),
                    )
                elseif quantity == "interface_average_normal_velocity"
                    if use_condensed_solver
                        # step 2 of docs/ROADMAP.md (display only), timed outside field_s
                        interface_error_started = time_ns()
                        BeatEngineCoupledCondensed.interface_velocity_error_diagnostics!(field_error_diagnostics,
                            coupled_system, String(output["id"]), [solution.interface_flux for solution in solutions],
                            combined_interfaces.ranges, interface_averages.weights,
                            BeatEngineCoupled.neumann_scale(density, FloatType(2pi) * frequency_hz),
                            BeatEngineCoupled.neumann_scale(Float64(reference_density), 2pi * Float64(frequency_value)))
                        field_error_s += (time_ns() - interface_error_started) / 1.0e9
                    end
                    push!(quantities, quantity_wire(
                        output,
                        rows([interface_average_normal_velocity(
                            solution.interface_flux, combined_interfaces.ranges,
                            interface_averages.weights, BeatEngineCoupled.neumann_scale(density, FloatType(2pi) * frequency_hz),
                        ) for solution in solutions], FloatType),
                        "m/s", ["excitation", "interface"],
                        metadata=Dict(
                            "interface_ids" => [String(interface["id"]) for interface in interfaces],
                            "represented_area_m2" => interface_averages.areas,
                            "normal_orientation" => "bounded_region_outward",
                            "spatial_average" => "area_weighted_complex_normal_velocity",
                            "amplitude_convention" => "rms",
                        ),
                    ))
                elseif quantity == "interface_normal_derivative"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows([solution.interface_flux for solution in solutions], FloatType),
                            "Pa/m",
                            ["excitation", "interface_node"],
                            metadata=Dict(
                                "spatial_representation" => "projected_dp0_coefficients",
                                "physical_face_value" => "mean_of_three_interface_coefficients",
                                "normal_orientation" => "bounded_region_outward",
                                "interface_ids" => [
                                    String(interface["id"]) for interface in interfaces
                                ],
                                "interface_offsets" => [
                                    first(range) - 1 for range in combined_interfaces.ranges
                                ],
                                "interface_counts" => [
                                    length(range) for range in combined_interfaces.ranges
                                ],
                            ),
                        ),
                    )
                elseif quantity == "diaphragm_velocity"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows(
                                [solution.diaphragm_velocity for solution in solutions],
                                FloatType,
                            ),
                            "m/s",
                            ["excitation", "transducer"],
                            metadata=Dict(
                                "component_ids" => [transducer.id for transducer in transducers],
                                "surface_completion_factors" => [
                                    transducer.surface_completion_factor
                                    for transducer in transducers
                                ],
                                "physical_driver_orbit_counts" => [
                                    transducer.physical_driver_orbit_count
                                    for transducer in transducers
                                ],
                            ),
                        ),
                    )
                elseif quantity == "voice_coil_current"
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rows(
                                [solution.voice_coil_current for solution in solutions],
                                FloatType,
                            ),
                            "A",
                            ["excitation", "transducer"],
                            metadata=Dict(
                                "component_ids" => [transducer.id for transducer in transducers],
                                "surface_completion_factors" => [
                                    transducer.surface_completion_factor
                                    for transducer in transducers
                                ],
                                "physical_driver_orbit_counts" => [
                                    transducer.physical_driver_orbit_count
                                    for transducer in transducers
                                ],
                            ),
                        ),
                    )
                elseif quantity == "interface_radiated_pressure"
                    field_started = time_ns()
                    options = get(output, "options", Dict{String,Any}())
                    raw_points = get(options, "points_m", Any[])
                    points = field_points_by_output[String(output["id"])]
                    ids = [String(interface["id"]) for interface in interfaces]
                    names = [String(get(interface, "name", interface["id"])) for interface in interfaces]
                    if radiation_has_other
                        push!(ids, "radiation:other-exterior")
                        push!(names, "Other exterior sources")
                    end
                    push!(ids, "radiation:total")
                    push!(names, "Combined")
                    values = zeros(Complex{FloatType}, length(solutions), length(ids), length(points))
                    for (excitation_index, solution) in enumerate(solutions)
                        traces = radiation_traces[excitation_index]
                        for index in Base.axes(traces.pressure, 2)
                            values[excitation_index, index, :] = exterior_field(points, bem_mesh,
                                traces.pressure[:, index], traces.normal_derivative[:, index],
                                coupled_system.wavenumber, coupled_system.field_cache, bem_backend;
                                cpu_kernel=coupled_cpu_field_kernel)
                        end
                        values[excitation_index, end, :] = exterior_field(points, bem_mesh,
                            solution.bem_pressure, solution.bem_neumann, coupled_system.wavenumber,
                            coupled_system.field_cache, bem_backend; cpu_kernel=coupled_cpu_field_kernel)
                    end
                    push!(quantities, quantity_wire(output, values, "Pa",
                        ["excitation", "radiation_source", "observation"], metadata=Dict(
                            "radiation_source_ids" => ids, "radiation_source_names" => names,
                            "interface_ids" => [String(interface["id"]) for interface in interfaces],
                            "points_m" => raw_points, "decomposition" => "fixed_operating_flux_full_exterior_replay",
                            "amplitude_convention" => "rms",
                        )))
                    field_s += (time_ns() - field_started) / 1.0e9
                elseif quantity == "exterior_pressure"
                    field_started = time_ns()
                    options = get(output, "options", Dict{String,Any}())
                    points = field_points_by_output[String(output["id"])]
                    raw_weight_sweep = get(options, "excitation_weights_sweep", Any[])
                    if !isempty(raw_weight_sweep)
                        length(raw_weight_sweep) == length(request["frequencies_hz"]) || error(
                            "exterior_pressure excitation_weights_sweep must match the frequency count.",
                        )
                    end
                    raw_weights = isempty(raw_weight_sweep) ?
                                  get(options, "excitation_weights", Any[]) :
                                  raw_weight_sweep[frequency_index]
                    # Field values for the error estimate; it runs after the field interval
                    # closes so its time is only in dense_output_field_error_s, not in field_s.
                    error_estimate_pressures = nothing
                    error_estimate_synthesis = nothing
                    error_estimate_boundary = nothing
                    if isempty(raw_weights)
                        pressures = [exterior_output_fields!(fields, String(output["id"]),
                            field_points_by_output, bem_mesh, solution.bem_pressure, solution.bem_neumann,
                            coupled_system.wavenumber, coupled_system.field_cache, bem_backend,
                            field_batch, metal_field_batch; cpu_kernel=coupled_cpu_field_kernel,
                            metal_field_points=metal_field_points)
                            for (fields, solution) in zip(fields_by_excitation, solutions)]
                        if use_condensed_solver
                            error_estimate_pressures = pressures
                            error_estimate_boundary = [(solution.bem_pressure, solution.bem_neumann)
                                                       for solution in solutions]
                        end
                        push!(
                            quantities,
                            quantity_wire(
                                output,
                                rows(pressures, FloatType),
                                "Pa",
                                ["excitation", "observation"],
                            ),
                        )
                    else
                        length(raw_weights) == length(solutions) || error(
                            "exterior_pressure excitation_weights must match the excitation count.",
                        )
                        weights = Complex{FloatType}[
                            Complex{FloatType}(
                                FloatType(get(raw_weight, "real", 0.0)),
                                FloatType(get(raw_weight, "imag", 0.0)),
                            )
                            for raw_weight in raw_weights
                        ]
                        # Preserve synthesis before field evaluation: combining the
                        # per-excitation fields instead would change floating-point sums.
                        combined_pressure = similar(first(solutions).bem_pressure)
                        combined_neumann = similar(first(solutions).bem_neumann)
                        fill!(combined_pressure, zero(Complex{FloatType}))
                        fill!(combined_neumann, zero(Complex{FloatType}))
                        for (weight, solution) in zip(weights, solutions)
                            combined_pressure .+= weight .* solution.bem_pressure
                            combined_neumann .+= weight .* solution.bem_neumann
                        end
                        pressure = exterior_field(points, bem_mesh, combined_pressure, combined_neumann,
                            coupled_system.wavenumber, coupled_system.field_cache, bem_backend;
                            cpu_kernel=coupled_cpu_field_kernel)
                        if use_condensed_solver
                            error_estimate_pressures = [pressure]
                            error_estimate_boundary = (combined_pressure, combined_neumann)
                            error_estimate_synthesis = (
                                weights=weights,
                                requested_weights=ComplexF64[
                                    ComplexF64(Float64(get(raw_weight, "real", 0.0)),
                                               Float64(get(raw_weight, "imag", 0.0)))
                                    for raw_weight in raw_weights
                                ],
                                pressure=[solution.bem_pressure for solution in solutions],
                                neumann=[solution.bem_neumann for solution in solutions],
                            )
                        end
                        push!(
                            quantities,
                            quantity_wire(
                                output,
                                pressure,
                                "Pa",
                                ["observation"],
                                metadata=Dict(
                                    "synthesized_excitation_count" => length(solutions),
                                ),
                            ),
                        )
                    end
                    field_s += (time_ns() - field_started) / 1.0e9
                    if !isnothing(error_estimate_pressures)
                        field_error_started = time_ns()
                        BeatEngineCoupledCondensed.field_output_error_diagnostics!(field_error_diagnostics,
                            coupled_system, String(output["id"]), points, error_estimate_pressures;
                            synthesis=error_estimate_synthesis, boundary_data=error_estimate_boundary)
                        field_error_s += (time_ns() - field_error_started) / 1.0e9
                    end
                elseif quantity in SPEAKER_ROM_QUANTITIES
                    axes = if quantity == "speaker_rom_k"
                        ["parity_sector", "reduced_row", "reduced_column"]
                    elseif quantity == "speaker_rom_c"
                        ["parity_sector", "reduced_row", "boundary_node_orbit"]
                    elseif quantity == "speaker_rom_d"
                        ["parity_sector", "boundary_face_orbit", "reduced_column"]
                    elseif quantity == "speaker_rom_b"
                        ["parity_sector", "reduced_row", "input_port"]
                    elseif quantity == "speaker_rom_e"
                        ["parity_sector", "boundary_face_orbit", "input_port"]
                    elseif quantity == "speaker_rom_velocity"
                        ["parity_sector", "transducer", "reduced_column"]
                    elseif quantity == "speaker_rom_current"
                        ["parity_sector", "transducer", "reduced_column"]
                    else
                        ["parity_sector", "transducer", "input_port"]
                    end
                    push!(
                        quantities,
                        quantity_wire(
                            output,
                            rom_matrices[quantity],
                            "mixed",
                            axes,
                            metadata=merge(
                                copy(rom_matrices["metadata"]),
                                Dict("matrix" => quantity),
                            ),
                        ),
                    )
                else
                    error("Unsupported coupled output quantity: $quantity")
                end
            end

            rank_experiment_config = get(
                solver_options,
                "speaker_rom_rank_experiment",
                nothing,
            )
            rank_experiment = isnothing(rank_experiment_config) ?
                              nothing :
                              speaker_rom_rank_experiment(
                coupled_system,
                rank_experiment_config,
            )
            diagnostics = Dict{String,Any}(
                "precision" => precision_name,
                "forced_float64" => forced_float64,
                "bem_backend" => String(bem_backend),
                "interface_radiation_boundary_reconstruction_relative_error" => radiation_requested ?
                    [t.reconstruction_error for t in radiation_traces] : nothing,
                "interface_radiation_backend" => radiation_requested ?
                    String(get(coupled_system.interface_radiation_replay, :backend, :cpu)) : nothing,
                "coupled_bem_assembly" => hasproperty(coupled_system, :coupled_bem_assembly) ? String(coupled_system.coupled_bem_assembly) : "operators",
                "coupled_bem_assembly_fallback_reason" => get(coupled_system, :coupled_bem_assembly_fallback_reason, nothing),
                "coupled_host_zgemm" => BeatEngineCoupledCondensed.host_zgemm_path(),
                "cpu_field_kernel" => bem_backend == :cpu ? String(coupled_cpu_field_kernel) : nothing,
                "coupled_bem_image_fusion" => hasproperty(coupled_system, :coupled_bem_image_fusion) && coupled_system.coupled_bem_image_fusion,
                "coupled_bem_max_registers" => hasproperty(coupled_system, :coupled_bem_max_registers) ? coupled_system.coupled_bem_max_registers : 0,
                "linear_backend" => String(coupled_system.linear_backend),
                "rocm_transducer_condensation" => bem_backend == :rocm ? coupled_system.transducer_condensation : nothing,
                "rocm_dense_factorization_precision" => coupled_system.linear_backend == :rocm ?
                    (eltype(coupled_system.factorization) == ComplexF64 ? "float64" : "float32") : nothing,
                "fem_symbolic_analysis_reused" => !isnothing(coupled_system.condensation) &&
                    hasproperty(coupled_system.condensation, :analysis_reused) &&
                    coupled_system.condensation.analysis_reused,
                "symmetry" => String(symmetry_mode),
                "formulation" => String(coupled_system.formulation),
                "interface_flux_discretization" => "power_consistent_projected_dp0",
                "flux_conservation_measure" => "FEM geometric area versus BEM geometric area",
                "interface_transfer_normalized_eigenvalue_floor" =>
                    max(sqrt(eps(Float64)), 1024 * Float64(eps(FloatType))),
                "linear_solver" => if coupled_system.formulation == :fem_interface_condensed
                    if use_condensed_solver && bem_backend == :cuda
                        # BLAB_CUDA_CONDENSED=on: host Schur, dense LU on the GPU (or the host fallback).
                        "cuda_condensed_" * (coupled_system.condensation.backend == :mumps_seq ? "mumps_seq" : "umfpack") *
                        "_schur_plus_" * (coupled_system.dense_lu_device == "cuda" ? "cuda" : "host") * "_dense_lu"
                    elseif coupled_system.linear_backend == :rocm
                        "rocm_hybrid_cpu_sparse_schur_plus_rocsolver_dense_lu"
                    elseif coupled_system.linear_backend == :cuda
                        "cuda_cudss_schur_plus_dense_lu"
                    elseif coupled_system.condensation.backend == :cpu_noop
                        "cpu_dense_lu_noop_schur"
                    elseif coupled_system.condensation.backend == :mumps_seq
                        "cpu_mumps_seq_schur_plus_dense_lu"
                    else
                        "cpu_umfpack_schur_plus_dense_lu"
                    end
                elseif coupled_system.linear_backend == :rocm
                    "rocm_rocsolver_dense_lu"
                else
                    "$(coupled_system.linear_backend)_dense_lu"
                end,
                "full_system_order" => coupled_system.full_system_order,
                "solved_system_order" => coupled_system.solved_system_order,
                "interface_elimination" => hasproperty(coupled_system, :interface_elimination) ?
                                           String(coupled_system.interface_elimination) : "none",
                BeatEngineCoupledCondensed.interface_mass_diagnostics(coupled_system)...,
                BeatEngineCoupledCondensed.dense_solver_diagnostics(coupled_system)...,
                "coupled_optimization_fallback_reasons" => hasproperty(coupled_system, :optimization_fallback_reasons) ?
                                                           coupled_system.optimization_fallback_reasons : String[],
                "fem_matrix_precision" => hasproperty(coupled_system, :fem_scalar_type) ?
                                          lowercase(string(coupled_system.fem_scalar_type)) : nothing,
                "regular_quadrature_mode" => quadrature_selections === nothing ? "fixed" :
                                             quadrature_selections[frequency_index].mode,
                "regular_quadrature_order" => selected_quadrature_order,
                "bounded_region_count" => length(bounded_regions),
                "interface_count" => length(interfaces),
                "transducer_count" => length(transducers),
                "transducer_reference_voltage_v" => transducer_reference_voltage_v,
                "fem_bulk_loss_factors_by_region" => Dict(
                    String(region["id"]) => Float64(
                        get(get(region, "loss_model", Dict{String,Any}()), "bulk_loss_factor", 0.0),
                    )
                    for region in bounded_regions
                ),
                (isempty(fem_domains.region_seams) ? () :
                 ("fem_region_seams" => region_seams_wire(fem_domains.region_seams),))...,
                "wall_impedance_boundary_ids" => [spec.boundary_id for spec in fem_domains.wall_impedances],
                (isnothing(coupled_fem_regions) ? () : ("fem_region_materials" => region_material_diagnostics(
                    [domain.id for domain in fem_domains.domains], coupled_fem_regions.materials,
                    Float64(frequency_hz), Float64(density), Float64(sound_speed)),))...,
                thermoviscous_diagnostics(
                    (use_condensed_solver ? coupled_system.cache.base : coupled_system.cache).thermoviscous_operator,
                    fem_domains.thermoviscous_walls, frequency_hz, sound_speed, density)...,
                "static_condensation_requested" => static_condensation_requested,
                "static_condensation_active" => static_condensation,
                "fem_condensation_backend" => isnothing(coupled_system.condensation) ?
                                              nothing :
                                              String(coupled_system.condensation.backend),
                "fem_solver_requested" => isnothing(coupled_system.condensation) ||
                                          !hasproperty(coupled_system.condensation, :fem_solver_requested) ?
                                          nothing : String(coupled_system.condensation.fem_solver_requested),
                "fem_solver_fallback_reason" => isnothing(coupled_system.condensation) ||
                                                !hasproperty(coupled_system.condensation, :fem_solver_fallback_reason) ?
                                                nothing : coupled_system.condensation.fem_solver_fallback_reason,
                "mumps_threads" => isnothing(coupled_system.condensation) ||
                                   !hasproperty(coupled_system.condensation, :mumps_threads) ?
                                   0 : coupled_system.condensation.mumps_threads,
                "mumps_blas" => isnothing(coupled_system.condensation) ||
                                !hasproperty(coupled_system.condensation, :mumps_blas) ?
                                nothing : coupled_system.condensation.mumps_blas,
                "fem_schur_block_size" => isnothing(coupled_system.condensation) ||
                                          !hasproperty(
                    coupled_system.condensation,
                    :schur_block_size,
                ) ? 0 : coupled_system.condensation.schur_block_size,
                "fem_schur_thread_count" => isnothing(coupled_system.condensation) ||
                                            !hasproperty(
                    coupled_system.condensation,
                    :schur_thread_count,
                ) ? 0 : coupled_system.condensation.schur_thread_count,
                "pressure_continuity_error" => isempty(interface_pressure_errors) ?
                                               nothing :
                                               maximum(interface_pressure_errors),
                "flux_conservation_error" => isempty(interface_flux_errors) ?
                                             nothing :
                                             maximum(interface_flux_errors),
                "interface_ids" => [String(interface["id"]) for interface in interfaces],
                "interface_pressure_continuity_errors" => interface_pressure_errors,
                "interface_flux_conservation_errors" => interface_flux_errors,
                "timings" => merge(_condensed_split_timings(coupled_system, solutions), Dict(
                    "assembly_s" => assembly_s,
                    "solve_s" => solve_s,
                    "field_s" => field_s,
                    "mesh_setup_s" => frequency_index == 1 ? mesh_setup_s : 0.0,
                    "cache_setup_s" => frequency_index == 1 ? cache_setup_s : 0.0,
                    "fem_matrix_cache_s" => frequency_index == 1 ?
                                            coupled_system.cache.timings.fem_matrix_cache_s : 0.0,
                    "interface_operator_cache_s" => frequency_index == 1 ?
                                                    coupled_system.cache.timings.interface_operator_cache_s : 0.0,
                    "bem_space_cache_s" => frequency_index == 1 ?
                                           coupled_system.cache.timings.bem_space_cache_s : 0.0,
                    "bem_singular_cache_s" => frequency_index == 1 ?
                                              coupled_system.cache.timings.bem_singular_cache_s : 0.0,
                    "bem_cpu_assembly_cache_s" => frequency_index == 1 ?
                                                  coupled_system.cache.timings.bem_cpu_assembly_cache_s : 0.0,
                    "bem_device_regular_cache_s" => frequency_index == 1 ?
                                                    coupled_system.cache.timings.bem_device_regular_cache_s : 0.0,
                    "bem_device_singular_cache_s" => frequency_index == 1 ?
                                                     coupled_system.cache.timings.bem_device_singular_cache_s : 0.0,
                    "bem_device_image_cache_s" => frequency_index == 1 ?
                                                  coupled_system.cache.timings.bem_device_image_cache_s : 0.0,
                    "bem_identity_cache_s" => frequency_index == 1 ?
                                              coupled_system.cache.timings.bem_identity_cache_s : 0.0,
                    "device_block_cache_s" => frequency_index == 1 ?
                                              coupled_system.cache.timings.device_block_cache_s : 0.0,
                    "field_cache_s" => frequency_index == 1 ?
                                       coupled_system.cache.timings.field_cache_s : 0.0,
                    "fem_system_s" => coupled_system.timings.fem_system_s,
                    "bem_operator_s" => coupled_system.timings.bem_operator_s,
                    "bem_matrix_s" => coupled_system.timings.bem_matrix_s,
                    "fem_condensation_s" => coupled_system.timings.fem_condensation_s,
                    "fem_task_s" => hasproperty(coupled_system.timings, :fem_task_s) ?
                                    coupled_system.timings.fem_task_s : 0.0,
                    "bem_combine_s" => hasproperty(coupled_system.timings, :bem_combine_s) ?
                                       coupled_system.timings.bem_combine_s : 0.0,
                    "fem_condensation_analysis_s" => isnothing(coupled_system.condensation) ?
                                                     0.0 :
                                                     coupled_system.condensation.timings.analysis_s,
                    "fem_condensation_factorization_s" => isnothing(coupled_system.condensation) ?
                                                          0.0 :
                                                          coupled_system.condensation.timings.factorization_s,
                    "fem_condensation_partition_s" => isnothing(coupled_system.condensation) ||
                                                       !hasproperty(
                        coupled_system.condensation.timings,
                        :partition_s,
                    ) ? 0.0 : coupled_system.condensation.timings.partition_s,
                    "fem_schur_extraction_s" => isnothing(coupled_system.condensation) ?
                                                0.0 :
                                                coupled_system.condensation.timings.schur_extraction_s,
                    "fem_transducer_solves_s" => isnothing(coupled_system.condensation) ||
                                                 !hasproperty(
                        coupled_system.condensation.timings,
                        :transducer_solves_s,
                    ) ? 0.0 : coupled_system.condensation.timings.transducer_solves_s,
                    "fem_schur_upload_s" => isnothing(coupled_system.condensation) ||
                                            !hasproperty(
                        coupled_system.condensation.timings,
                        :upload_s,
                    ) ? 0.0 : coupled_system.condensation.timings.upload_s,
                    "fem_rhs_condensation_s" => maximum(
                        something(solution.fem_rhs_condensation_s, 0.0) for solution in solutions
                    ),
                    "fem_reconstruction_s" => maximum(
                        something(solution.fem_reconstruction_s, 0.0) for solution in solutions
                    ),
                    "block_assembly_s" => coupled_system.timings.block_assembly_s,
                    "interface_elimination_s" => hasproperty(coupled_system.timings, :interface_elimination_s) ?
                                                 coupled_system.timings.interface_elimination_s : 0.0,
                    "interface_mass_factorization_s" => hasproperty(
                        coupled_system.timings,
                        :interface_mass_factorization_s,
                    ) ? coupled_system.timings.interface_mass_factorization_s : 0.0,
                    "coupled_factorization_s" => coupled_system.timings.coupled_factorization_s,
                    "replay_factorization_s" => coupled_system.timings.replay_factorization_s,
                )),
            )
            if validation_diagnostics
                diagnostics["relative_residual"] = maximum(solution.relative_residual for solution in solutions)
                diagnostics["all_bem_replay_error"] = maximum(
                    solution.all_bem_replay_error for solution in solutions
                )
            end
            diagnostics["fem_interior_residual"] = use_condensed_solver && reconstruct_interior ?
                maximum(solution.fem_interior_residual for solution in solutions) : nothing
            diagnostics["fem_interior_reconstruction"] = !use_condensed_solver ? "monolithic" :
                                                         reconstruct_interior ? "evaluated" : "skipped"
            if use_condensed_solver
                diagnostics["coupled_sweep_pipeline"] = sweep_pipeline !== nothing &&
                                                        frequency_index >= sweep_pipeline_start
                diagnostics["coupled_sweep_pipeline_reason"] =
                    sweep_pipeline_plan === nothing ? nothing : String(sweep_pipeline_plan.reason)
                diagnostics["coupled_sweep_pipeline_saving_model_s"] =
                    sweep_pipeline_plan === nothing ? nothing : sweep_pipeline_plan.saving_model_s
            end
            if frequency_index == 1 && continuous_model !== nothing
                diagnostics["continuous_speaker_rom"] = continuous_model
                continuous_model = nothing
            end
            isnothing(rank_experiment) ||
                (diagnostics["speaker_rom_rank_experiment"] = rank_experiment)
            if !isempty(field_error_diagnostics)
                for (key, value) in field_error_diagnostics
                    key == "dense_output_recompute_float64" && continue
                    diagnostics[key] = value
                end
                diagnostics["dense_output_recompute_float64"] = get(diagnostics, "dense_output_recompute_float64", false) ||
                    get(field_error_diagnostics, "dense_output_recompute_float64_fields", false) ||
                    get(field_error_diagnostics, "dense_output_recompute_float64_interface_velocities", false)
                diagnostics["dense_output_field_error_s"] = field_error_s
            end
            result = Dict(
                "schema_version" => 2,
                "freq_hz" => frequency_hz,
                "excitation_port_ids" => excitation_port_ids,
                "quantities" => quantities,
                "diagnostics" => diagnostics,
            )
            record_result_provenance!(result, request)
            if event_mode
                println(JSON.json(Dict("type" => "result", "result" => result)))
            else
                println(JSON.json(result))
            end
            flush(stdout)
            use_condensed_solver ? release_condensed_coupled_system!(coupled_system) :
            release_coupled_system!(coupled_system)
            coupled_system = nothing
            solved_count = frequency_index
        end
    finally
        # Before the cache: the producer assembles from the cache's device buffers.
        shutdown_sweep_assembly_pipeline!(sweep_pipeline, release_pipelined_operators)
        if coupled_system !== nothing
            use_condensed_solver ? release_condensed_coupled_system!(coupled_system) :
            release_coupled_system!(coupled_system)
        end
        metal_field_points === nothing || BeatEngineCore.release_metal_field_output_points!(metal_field_points)
        for cache in values(rocm_quadrature_caches)
            BeatEngineCore.release_rocm_quadrature_cache!(cache)
        end
        if coupled_cache !== nothing
            use_condensed_solver ? release_condensed_coupled_cache!(coupled_cache) :
            release_coupled_cache!(coupled_cache)
        end
    end
    cancelled = cancelled || cancel_requested()
    return (cancelled=cancelled, solved_count=solved_count)
end

function reclaim_accelerator_memory!()
    try
        release_all_bem_field_evaluation_caches!()
    catch
        nothing
    end
    GC.gc(true)
    try
        cuda = BeatEngineCore.cuda_module()
        cuda.reclaim()
    catch
        nothing
    end
    try
        amdgpu = BeatEngineCore.amdgpu_module()
        amdgpu.reclaim()
    catch
        nothing
    end
    return nothing
end

function binary_dtype_name(::Type{Float32})
    return "float32"
end

function binary_dtype_name(::Type{Float64})
    return "float64"
end

function binary_dtype_name(::Type{Int64})
    return "int64"
end

function binary_dtype_name(::Type{ComplexF32})
    return "complex64"
end

function binary_dtype_name(::Type{ComplexF64})
    return "complex128"
end

function read_field_binary_array(request, request_path, name, ::Type{T}) where {T}
    Int(get(request, "binary_array_schema_version", 0)) == 1 ||
        error("Unsupported BEM field binary-array schema.")
    arrays = get(request, "binary_arrays", nothing)
    arrays isa AbstractDict || error("BEM field request is missing binary-array metadata.")
    descriptor = get(arrays, name, nothing)
    descriptor isa AbstractDict || error("BEM field request is missing binary array $(repr(name)).")
    String(get(descriptor, "dtype", "")) == binary_dtype_name(T) ||
        error("BEM field binary array $(repr(name)) has the wrong data type.")
    String(get(descriptor, "order", "")) == "C" ||
        error("BEM field binary array $(repr(name)) must use row-major order.")
    String(get(descriptor, "byte_order", "")) == "little" ||
        error("BEM field binary array $(repr(name)) must use little-endian byte order.")
    shape = Int.(get(descriptor, "shape", Int[]))
    all(>=(0), shape) || error("BEM field binary array $(repr(name)) has an invalid shape.")
    count = prod(shape)
    offset = Int(get(descriptor, "offset", -1))
    nbytes = Int(get(descriptor, "nbytes", -1))
    offset >= 0 || error("BEM field binary array $(repr(name)) has an invalid offset.")
    nbytes == count * sizeof(T) ||
        error("BEM field binary array $(repr(name)) has inconsistent byte metadata.")
    filename = String(get(descriptor, "file", ""))
    !isempty(filename) && basename(filename) == filename ||
        error("BEM field binary array $(repr(name)) has an invalid file path.")
    path = joinpath(dirname(request_path), filename)
    isfile(path) || error("BEM field binary array file does not exist: $filename")
    filesize(path) >= offset + nbytes ||
        error("BEM field binary array $(repr(name)) is incomplete.")
    values = Vector{T}(undef, count)
    open(path, "r") do io
        seek(io, offset)
        read!(io, values)
    end
    return values, shape
end

function write_field_binary_result(request, request_path, values)
    filename = String(get(request, "binary_result_file", ""))
    !isempty(filename) && basename(filename) == filename ||
        error("BEM field request has an invalid binary result path.")
    scalar_type = typeof(real(zero(eltype(values))))
    scalar_type in (Float32, Float64) || error("Unsupported BEM field result precision: $scalar_type")
    array = Complex{scalar_type}.(values)
    path = joinpath(dirname(request_path), filename)
    open(path, "w") do io
        write(io, ndims(array) == 2 ? permutedims(array) : array)
    end
    return Dict(
        "file" => filename,
        "offset" => 0,
        "nbytes" => sizeof(eltype(array)) * length(array),
        "dtype" => binary_dtype_name(eltype(array)),
        "shape" => collect(size(array)),
        "order" => "C",
        "byte_order" => "little",
    )
end

function release_bem_field_evaluation_cache!(cache_key::String)
    entry = pop!(BEM_FIELD_EVALUATION_CACHES, cache_key, nothing)
    if entry !== nothing
        if entry.backend == :cuda
            BeatEngineCoupled._unsafe_free_cuda_fields!(
                entry.field_cache,
                (
                    :source_points,
                    :source_normals,
                    :source_weights,
                    :source_faces,
                    :source_elements,
                    :basis_values,
                ),
            )
        elseif entry.backend == :rocm
            release_rocm_field_evaluation_cache!(entry.field_cache)
        elseif entry.backend == :metal
            release_metal_field_evaluation_cache!(entry.field_cache)
        end
    end
    filter!(!=(cache_key), BEM_FIELD_EVALUATION_CACHE_ORDER)
    return nothing
end

function release_all_bem_field_evaluation_caches!()
    for cache_key in copy(BEM_FIELD_EVALUATION_CACHE_ORDER)
        release_bem_field_evaluation_cache!(cache_key)
    end
    return nothing
end

function retained_bem_field_evaluation_cache(
    request,
    request_path,
    ::Type{T},
    backend,
    symmetry;
    input_type::Type{<:AbstractFloat}=T,
) where {T<:AbstractFloat}
    domain_key = strip(String(get(request, "domain_key", "")))
    isempty(domain_key) && error("Exterior field request is missing its domain cache key.")
    quantity = String(get(request, "field_quantity", "pressure"))
    quadrature_order = Int(get(request, "quadrature_order", quantity == "pressure_gradient_v1" ? 4 : 2))
    cache_key = "$domain_key|$(T)|$backend|$symmetry|q$quadrature_order|$quantity"
    cached = get(BEM_FIELD_EVALUATION_CACHES, cache_key, nothing)
    if cached !== nothing
        filter!(!=(cache_key), BEM_FIELD_EVALUATION_CACHE_ORDER)
        push!(BEM_FIELD_EVALUATION_CACHE_ORDER, cache_key)
        return cached
    end

    vertex_values, vertex_shape = read_field_binary_array(
        request,
        request_path,
        "boundary_points_m",
        get(request, "field_quantity", "pressure") == "pressure_gradient_v1" ? input_type : Float32,
    )
    length(vertex_shape) == 2 && vertex_shape[2] == 3 ||
        error("BEM boundary points must have shape (bem_node, 3).")
    vertices = [
        SVector{3,T}(
            T(vertex_values[3 * index - 2]),
            T(vertex_values[3 * index - 1]),
            T(vertex_values[3 * index]),
        ) for index in 1:vertex_shape[1]
    ]
    face_values, face_shape = read_field_binary_array(
        request,
        request_path,
        "boundary_triangles",
        Int64,
    )
    length(face_shape) == 2 && face_shape[2] == 3 ||
        error("BEM boundary triangles must have shape (bem_face, 3).")
    faces = [
        (
            Int(face_values[3 * index - 2]) + 1,
            Int(face_values[3 * index - 1]) + 1,
            Int(face_values[3 * index]) + 1,
        ) for index in 1:face_shape[1]
    ]
    mesh = BoundaryMesh(vertices, faces, ones(Int, length(faces)))
    rule = triangle_rule(T, quadrature_order)
    cpu_cache = build_field_evaluation_cache(mesh, rule; symmetry_mode=symmetry)
    # Retained gradients from Metal solves use the host evaluator at the requested
    # precision. Record the actual cache owner so eviction releases device caches only.
    cache_backend = if backend == :metal && quantity == "pressure_gradient_v1"
        BeatEngineCore.metal_module().functional() || error("Metal field evaluation requires a functional Metal device.")
        :cpu
    else
        backend
    end
    field_cache = if cache_backend == :cuda
        build_cuda_field_evaluation_cache(cpu_cache)
    elseif cache_backend == :rocm
        build_rocm_field_evaluation_cache(cpu_cache)
    elseif cache_backend == :metal
        build_metal_field_evaluation_cache(cpu_cache)
    else
        cpu_cache
    end
    entry = (mesh=mesh, field_cache=field_cache, backend=cache_backend)
    BEM_FIELD_EVALUATION_CACHES[cache_key] = entry
    push!(BEM_FIELD_EVALUATION_CACHE_ORDER, cache_key)
    while length(BEM_FIELD_EVALUATION_CACHE_ORDER) > MAX_BEM_FIELD_EVALUATION_CACHES
        release_bem_field_evaluation_cache!(first(BEM_FIELD_EVALUATION_CACHE_ORDER))
    end
    return entry
end

function evaluate_bem_field_request(request, request_path)
    return with_phasor_convention(get(request, "phasor_convention", NEGATIVE_TIME_PHASOR)) do
        evaluate_bem_field_request_impl(request, request_path)
    end
end

function evaluate_bem_field_request_impl(request, request_path)
    precision_name = lowercase(String(get(request, "precision", "float32")))
    precision_name in ("float32", "float64") || error("Exterior field precision must be float32 or float64.")
    backend = Symbol(lowercase(String(get(request, "bem_backend", "cpu"))))
    backend in (:cpu, :cuda, :rocm, :metal) || error("Exterior field backend must be cpu, cuda, rocm, or metal.")
    # The input arrays keep the binary format of the requested precision; BLAB_FORCE_FLOAT64 only
    # widens them after reading, so a valid Float32 request stays readable with the switch on.
    InputType = precision_name == "float64" ? Float64 : Float32
    precision_name, backend, _ = beat_forced_precision(precision_name, backend)
    FloatType = precision_name == "float64" ? Float64 : Float32
    symmetry = BeatEngineCore.normalized_symmetry_mode(get(request, "symmetry", "off"))
    quantity = String(get(request, "field_quantity", "pressure"))
    quantity in ("pressure", "pressure_gradient_v1") || error("Unsupported BEM field quantity: $quantity")
    if quantity == "pressure_gradient_v1"
        Int(get(request, "quadrature_order", 4)) == 4 || error("BEM gradients require fourth-order quadrature.")
    end
    retained = retained_bem_field_evaluation_cache(request, request_path, FloatType, backend, symmetry;
                                                   input_type=InputType)
    mesh = retained.mesh
    pressure, pressure_shape = read_field_binary_array(
        request,
        request_path,
        "boundary_pressure",
        Complex{InputType},
    )
    normal_derivative, normal_shape = read_field_binary_array(
        request,
        request_path,
        "boundary_normal_derivative",
        Complex{InputType},
    )
    pressure = Vector{Complex{FloatType}}(pressure)
    normal_derivative = Vector{Complex{FloatType}}(normal_derivative)
    length(pressure_shape) == 1 || error("Retained BEM pressure must be one-dimensional.")
    length(normal_shape) == 1 || error("Retained BEM normal derivative must be one-dimensional.")
    length(pressure) == length(mesh.vertices) ||
        error("Retained BEM pressure does not align with boundary vertices.")
    length(normal_derivative) == length(mesh.faces) ||
        error("Retained BEM normal derivative does not align with boundary faces.")
    point_values, point_shape = read_field_binary_array(
        request,
        request_path,
        "points_m",
        get(request, "field_quantity", "pressure") == "pressure_gradient_v1" ? InputType : Float32,
    )
    length(point_shape) == 2 && point_shape[2] == 3 ||
        error("Exterior evaluation points must have shape (point, 3).")
    points = [
        SVector{3,FloatType}(
            FloatType(point_values[3 * index - 2]),
            FloatType(point_values[3 * index - 1]),
            FloatType(point_values[3 * index]),
        ) for index in 1:point_shape[1]
    ]
    frequency_hz = FloatType(request["frequency_hz"])
    sound_speed = FloatType(request["sound_speed_m_per_s"])
    frequency_hz > zero(FloatType) || error("Exterior field frequency must be positive.")
    sound_speed > zero(FloatType) || error("Exterior field sound speed must be positive.")
    field_cache = retained.field_cache
    wavenumber = FloatType(2pi) * frequency_hz / sound_speed
    if quantity == "pressure_gradient_v1"
        evaluator = retained.backend == :cpu ? BeatEngineCore.evaluate_galerkin_field_gradient_cpu :
            retained.backend == :rocm ? BeatEngineCore.evaluate_galerkin_field_gradient_rocm :
            BeatEngineCore.evaluate_galerkin_field_gradient_cuda
        return evaluator(points, mesh, pressure, normal_derivative, wavenumber, field_cache; symmetry_mode=symmetry)
    end
    values = if backend == :cuda
        evaluate_galerkin_field_cuda(
            points,
            mesh,
            pressure,
            normal_derivative,
            wavenumber,
            field_cache,
        )
    elseif backend == :rocm
        evaluate_galerkin_field_rocm(
            points,
            mesh,
            pressure,
            normal_derivative,
            wavenumber,
            field_cache,
        )
    elseif backend == :metal
        evaluate_galerkin_field_metal(
            points,
            mesh,
            pressure,
            normal_derivative,
            wavenumber,
            field_cache,
        )
    else
        evaluate_galerkin_field_cpu(
            points,
            mesh,
            pressure,
            normal_derivative,
            wavenumber,
            field_cache,
        )
    end
    return values
end

"""The `forced_float64` report for a field request (`nothing` without `BLAB_FORCE_FLOAT64`)."""
function bem_field_forced_float64_report(request)
    precision_name = lowercase(String(get(request, "precision", "float32")))
    backend = Symbol(lowercase(String(get(request, "bem_backend", "cpu"))))
    _, _, report = beat_forced_precision(precision_name, backend; announce=false)
    report === nothing || (report["input_precision"] = precision_name)
    return report
end

include(joinpath(@__DIR__, "worker_backend_availability.jl"))

function worker_ready_announcement()
    ready = worker_ready(worker_backend_availability())
    ready["field_quantities"] = Dict(backend => ["pressure", "pressure_gradient_v1"] for backend in ("cpu", "cuda", "rocm", "metal"))
    # BLAB_FORCE_FLOAT64 (#26): announce the backend substitution so the client negotiates the
    # backend that actually runs (Metal has no FP64 and falls back to the CPU).
    beat_force_float64() && (ready["force_float64"] = Dict(
        "switch" => BEAT_FORCE_FLOAT64_ENV, "precision" => "float64", "backend_fallbacks" => Dict("metal" => "cpu")))
    ready["compiled_worker"] = COMPILED_WORKER_LOAD[]
    ready["worker_cleanup_policies"] = ["aggressive", "cuda_reuse"]
    push!(ready["operations"], "reclaim")
    return ready
end

function run_worker()
    println(JSON.json(worker_ready_announcement()))
    flush(stdout)
    requests_since_cleanup = 0
    for line in eachline(stdin)
        isempty(strip(line)) && continue
        try
            submission = JSON.parse(line)
            validate_worker_submission(submission)
            if get(submission, "operation", "solve") == "reclaim"
                cleanup_started = time_ns()
                reclaim_accelerator_memory!()
                requests_since_cleanup = 0
                println(JSON.json(Dict("type" => "completed", "worker_cleanup" => Dict(
                    "policy" => "cuda_reuse", "reason" => "idle", "requests_since_cleanup" => 0,
                    "seconds" => (time_ns() - cleanup_started) / 1e9))))
                flush(stdout)
                continue
            end
            request_path = String(get(submission, "request", ""))
            request = haskey(submission, "request_inline") ? submission["request_inline"] : JSON.parse(read(request_path, String))
            operation = String(get(submission, "operation", "solve"))
            options = operation == "solve" ? get(request, "solver_options", Dict()) : request
            get(options, "phasor_convention", NEGATIVE_TIME_PHASOR) ==
                get(submission, "phasor_convention", NEGATIVE_TIME_PHASOR) ||
                error("Request phasor convention differs from negotiated command.")
            if operation == "bem_field"
                values = evaluate_bem_field_request(request, request_path)
                println(
                    JSON.json(
                        Dict(
                            "type" => "field_result",
                            "forced_float64" => bem_field_forced_float64_report(request),
                            "field_quantity" => get(request, "field_quantity", "pressure"),
                            "phasor_convention" => get(request, "phasor_convention", NEGATIVE_TIME_PHASOR),
                            "values_binary" => write_field_binary_result(
                                request,
                                request_path,
                                values,
                            ),
                        ),
                    ),
                )
                println(JSON.json(Dict("type" => "completed")))
            elseif operation == "solve"
                cleanup = cleanup_options(options)
                release_all_bem_field_evaluation_caches!()
                outcome = solve_request(request; event_mode=true)
                # Preserve historical driver reclamation by default. Campaign
                # clients may opt into bounded reuse; cancellation, pressure,
                # periodic cleanup and failures still take the full path.
                cleanup_started = time_ns()
                free_fraction = nothing
                if cleanup.policy == "cuda_reuse" && !outcome.cancelled
                    free_fraction = try
                        free_bytes, total_bytes = BeatEngineCore.cuda_module().memory_info()
                        total_bytes > 0 ? free_bytes / total_bytes : nothing
                    catch
                        nothing
                    end
                end
                requests_since_cleanup += 1
                reason = cleanup_reason(cleanup, requests_since_cleanup;
                    cancelled=outcome.cancelled, free_fraction=free_fraction)
                if reason == "aggressive"
                    finish_aggressive_solve!(outcome.solved_count,
                        event -> println(JSON.json(event)), reclaim_accelerator_memory!)
                    requests_since_cleanup = 0
                    continue
                end
                if reason == "reuse"
                    # Release request-owned field caches, retaining allocator/library
                    # caches. CUDA's allocation-pressure reclamation remains enabled.
                    release_all_bem_field_evaluation_caches!()
                else
                    reclaim_accelerator_memory!()
                    requests_since_cleanup = 0
                end
                event_type = outcome.cancelled ? "cancelled" : "completed"
                event = Dict{String,Any}("type" => event_type, "solved_count" => outcome.solved_count)
                if cleanup.policy == "cuda_reuse"
                    event["worker_cleanup"] = Dict("policy" => cleanup.policy,
                        "reason" => reason, "requests_since_cleanup" => requests_since_cleanup,
                        "free_fraction_before" => free_fraction,
                        "seconds" => (time_ns() - cleanup_started) / 1e9)
                end
                println(JSON.json(event))
            else
                error("Unsupported coupled worker operation: $operation")
            end
        catch exception
            reclaim_accelerator_memory!()
            requests_since_cleanup = 0
            error_text = sprint(showerror, exception, catch_backtrace())
            println(JSON.json(Dict("type" => "failed", "error" => error_text, "code" => "worker_request_failed")))
        end
        flush(stdout)
    end
end

