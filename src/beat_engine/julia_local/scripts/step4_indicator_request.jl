# Roadmap step 4 (docs/ROADMAP.md, issue #4/#10): the Float32 assembly-error indicator of
# BeatEngineAssemblyIndicator on a real compiled coupled request (h343 on the owner's Mac), through the
# JSON driver. Display/measurement only: nothing here changes a solution or a baseline.
#
#   julia --project=src/beat_engine/julia_local --threads=1 \
#     src/beat_engine/julia_local/scripts/step4_indicator_request.jl <request.json> <mode> [options]
#
# The request is what Boundary Lab submits to BEAT (scripts/capture_boundary_lab_request.py). Its
# precision and frequencies are overridden here; the coupled path must be the condensed solver.
#
# Modes
#   accuracy  Two passes. (1) The request is run in Float64 up to the model, which is captured (no
#             solve). (2) The request is solved in Float32; at every frequency, for every excitation and
#             every driver output (diaphragm velocity, voice-coil current), the indicator's complex
#             assembly correction `delta` (BEM row budget --bem-budget, one draw per --seeds entry) is
#             compared with the TRUE assembly error: (fully Float64 build) minus (Float64 LU of the stored
#             Float32 matrix), both with the same Float32 excitation, as in
#             scripts/calibrate_assembly_indicator.jl. Acceptance of step 4: 1/3 <= |delta| / |true| <= 3
#             for every entry. Also reported: the total error of the Float32 output against the Float64
#             dense reference with the Float64 model's own excitation (reference_re/im), sampling_stderr
#             and the inconclusive flag. A manifest line per frequency states the excitations, drivers
#             and seeds that must follow, so scripts/mac_kit/step4_summary.py detects incomplete runs.
#   timing    Two Float32 sweeps of the request in this process (sweep 1 = first, sweep 2 = warm repeat),
#             one JSON line each. --indicator off: plain driver run. --indicator on: additionally the
#             Float64 model, the indicator reference and the indicator per excitation at every frequency.
#             Section times, peak footprint within the sweep (phys_footprint on macOS) and its growth.
#             `capture_s`, the re-solve that hands the reduced state to the prototype, counts towards
#             the cost. Run separate processes, interleaved on/off, >= 3 each (docs/Benchmarking.md).
#
# Options: --frequencies 10000,20000  --bem-budget 32  --seeds 101,102,103,104  --out <file.jsonl>
#          --indicator on|off --repeat <interleaved pair number> (timing)  --backend cpu|metal (default: the request's; the prototype needs
#          an in-memory CPU split LU and refuses other factorizations, which is then reported per entry)
using JSON, LinearAlgebra, Random, Printf, SparseArrays
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))
include(joinpath(@__DIR__, "..", "src", "BeatEngineAssemblyIndicator.jl"))
using .BeatEngineAssemblyIndicator

const DRIVER_FIELDS = (:diaphragm_velocity, :voice_coil_current)
struct ModelCaptured <: Exception end

function parse_options(args)
    length(args) >= 2 || error("usage: step4_indicator_request.jl <request.json> accuracy|timing [options]")
    request_path, mode = args[1], args[2]
    mode in ("accuracy", "timing") || error("mode must be accuracy or timing")
    options = Dict{String,String}()
    i = 3
    while i <= length(args)
        startswith(args[i], "--") && i < length(args) || error("bad option $(args[i])")
        options[args[i][3:end]] = args[i + 1]
        i += 2
    end
    unknown = setdiff(keys(options), ("frequencies", "bem-budget", "seeds", "out", "indicator", "backend", "repeat"))
    isempty(unknown) || error("unknown options $(collect(unknown))")
    frequencies = haskey(options, "frequencies") ? parse.(Float64, split(options["frequencies"], ',')) : nothing
    seeds = parse.(Int, split(get(options, "seeds", "101,102,103,104"), ','))
    indicator = get(options, "indicator", "on")
    indicator in ("on", "off") || error("--indicator must be on or off")
    return (; request_path, mode, frequencies, bem_budget=parse(Int, get(options, "bem-budget", "32")), seeds,
            out=get(options, "out", nothing), indicator=indicator == "on", backend=get(options, "backend", nothing),
            repeat=parse(Int, get(options, "repeat", "1")))
end

function variant(request, precision; frequencies=nothing, backend=nothing)
    r = deepcopy(request)
    r["solver_options"] = get(r, "solver_options", Dict{String,Any}())
    r["solver_options"]["precision"] = precision
    backend === nothing || (r["solver_options"]["bem_backend"] = backend)
    frequencies === nothing || (r["frequencies_hz"] = frequencies)
    return r
end

# Pass 1: the Float64 model exactly as the driver builds it (meshes, interface map, transducers, losses).
function capture_model64(request)
    captured = Ref{Any}(nothing)
    CONDENSED_MODEL_HOOK[] = model -> (captured[] = model; throw(ModelCaptured()))
    try
        solve_request_impl(variant(request, "float64"; backend="cpu"))
    catch err
        err isa ModelCaptured || rethrow()
    finally
        CONDENSED_MODEL_HOOK[] = nothing
    end
    captured[] === nothing && error("The request did not reach the condensed coupled solver.")
    return captured[]
end

function model_kwargs(m, regular_order)
    return (; quadrature_order=m.quadrature_order, regular_quadrature_order=regular_order,
            singular_order=m.singular_order, symmetry_mode=m.symmetry_mode, bem_backend=:cpu,
            bulk_loss_factor_by_vertex=m.bulk_loss_factor_by_vertex, wall_impedances=m.wall_impedances,
            thermoviscous_walls=m.thermoviscous_walls, transducers=m.transducers,
            transducer_operators=m.transducer_operators,
            prescribed_bem_normal_velocity=m.prescribed_bem_normal_velocity,
            allow_transducer_condensation=m.allow_transducer_condensation)
end

model_args(m, f) = (m.fem_mesh, m.bem_mesh, m.interface_map, Float64(f), Float64(m.sound_speed), Float64(m.density))
capture(s, e) = capture_coupled_state(b -> s.factorization \ b, s, e)
seconds(t0) = (time_ns() - t0) / 1e9
emit(io, record) = (println(io, JSON.json(record)); flush(io))

function accuracy(request, o, io)
    model = capture_model64(request)
    CONDENSED_SOLVED_HOOK[] = point -> begin
        mixed, f = point.system, Float64(point.frequency_hz)
        kw = model_kwargs(model, mixed.regular_quadrature_order)
        full = build_condensed_coupled_system(model_args(model, f)...; kw...)
        reference = build_indicator_reference(model_args(model, f)...; kw...)
        stored = merge(mixed, (; factorization=lu(Matrix(mixed.factorization.matrix))))
        try
            length(model.excitations) == length(point.excitations) ||
                error("Float32 and Float64 runs solved different excitations.")
            emit(io, Dict{String,Any}("kind" => "manifest", "frequency_hz" => f,
                "excitations" => length(point.excitations), "seeds" => o.seeds, "bem_budget" => o.bem_budget,
                "drivers" => Dict(String(field) => length(getproperty(first(point.solutions), field))
                                  for field in DRIVER_FIELDS)))
            for (k, e) in enumerate(point.excitations)
                # Isolated assembly error: identical (Float32-rounded) excitation in both Float64 solves.
                # Total error: against the Float64 model with its own Float64 excitation.
                state, same, truth = capture(mixed, e), capture(stored, e), capture(full, e)
                exact = capture(full, model.excitations[k])
                results = Dict{Int,Any}()
                for seed in o.seeds
                    results[seed] = try
                        assembly_indicator(mixed, reference, e, state; bem_budget=o.bem_budget,
                                           rng=MersenneTwister(seed))
                    catch err
                        err isa ArgumentError || rethrow()
                        sprint(showerror, err)
                    end
                end
                for field in DRIVER_FIELDS, i in eachindex(getproperty(truth.fields, field))
                    y_same = ComplexF64(getproperty(truth.fields, field)[i])
                    true_delta = y_same - ComplexF64(getproperty(same.fields, field)[i])
                    y64 = ComplexF64(getproperty(exact.fields, field)[i])
                    total = ComplexF64(getproperty(state.fields, field)[i]) - y64
                    for seed in o.seeds
                        r = results[seed]
                        base = Dict{String,Any}("kind" => "entry", "frequency_hz" => f, "excitation" => k, "output" => String(field),
                            "driver" => i, "seed" => seed, "bem_budget" => o.bem_budget,
                            "reference_re" => real(y64), "reference_im" => imag(y64), "reference_abs" => abs(y64),
                            "true_assembly_relative" => iszero(y_same) ? nothing : abs(true_delta) / abs(y_same),
                            "total_relative_vs_float64" => iszero(y64) ? nothing : abs(total) / abs(y64),
                            "total_abs_vs_float64" => abs(total))
                        if r isa String
                            base["not_computed"] = r
                        else
                            item = only(x for x in r.per_driver[field] if x.index == i)
                            base["estimate_abs"] = abs(item.delta)
                            base["true_abs"] = abs(true_delta)
                            base["ratio"] = iszero(true_delta) ? nothing : abs(item.delta) / abs(true_delta)
                            base["complex_error_of_estimate"] =
                                iszero(true_delta) ? nothing : abs(item.delta - true_delta) / abs(true_delta)
                            base["sampling_stderr"] = item.sampling_stderr
                            base["inconclusive"] = item.inconclusive
                        end
                        emit(io, base)
                    end
                end
            end
        finally
            release_condensed_coupled_system!(full)
            release_condensed_coupled_system!(reference)
        end
    end
    try
        solve_request_impl(variant(request, "float32"; frequencies=o.frequencies, backend=o.backend))
    finally
        CONDENSED_SOLVED_HOOK[] = nothing
    end
end

# Current process footprint in bytes: phys_footprint on macOS (includes Metal buffers in unified memory,
# as scripts/benchmark_worker.py), VmRSS on Linux.
function current_footprint()
    if Sys.isapple()
        buf = zeros(UInt64, 64)   # rusage_info_v4: 16-byte uuid, then counters; phys_footprint is the 8th
        ccall(:proc_pid_rusage, Cint, (Cint, Cint, Ptr{UInt64}), getpid(), 4, buf) == 0 || return nothing
        return Int(buf[2 + 8])
    elseif Sys.islinux()
        for line in eachline("/proc/self/status")
            startswith(line, "VmRSS:") && return parse(Int, split(line)[2]) * 1024
        end
    end
    return nothing
end

# Peak footprint within one sweep, polled from a task (needs --threads >= 2 to run during compute) and
# sampled at every solved frequency.
mutable struct FootprintPeak
    peak::Int
    running::Bool
end
sample!(p::FootprintPeak) = (v = current_footprint(); v === nothing || (p.peak = max(p.peak, v)); p)
function with_footprint(f)
    p = FootprintPeak(something(current_footprint(), 0), true)
    poller = Threads.@spawn while p.running
        sample!(p)
        sleep(0.05)
    end
    try
        result = f(p)
        return result, p.peak
    finally
        p.running = false
        wait(poller)
    end
end

# One indicator-on or -off sweep of the request (all frequencies). On: the Float64 model, the indicator
# reference and the indicator per excitation, plus `capture_s`, the re-solve that hands the reduced state
# to the prototype; all of it counts towards the cost of the current implementation.
function timed_sweep(request, o, sweep)
    sections = Dict{String,Float64}(k => 0.0 for k in ("model64_s", "reference_s", "capture_s", "indicator_s", "solve_s"))
    errors = String[]
    before = something(current_footprint(), 0)
    started = time_ns()
    _, peak = with_footprint() do p
        model = nothing
        if o.indicator
            t0 = time_ns()
            model = capture_model64(request)
            sections["model64_s"] = seconds(t0)
        end
        CONDENSED_SOLVED_HOOK[] = point -> begin
            sample!(p)
            sections["solve_s"] += point.solve_s
            o.indicator || return
            mixed = point.system
            t0 = time_ns()
            reference = build_indicator_reference(model_args(model, point.frequency_hz)...;
                                                  model_kwargs(model, mixed.regular_quadrature_order)...)
            sections["reference_s"] += seconds(t0)
            try
                for e in point.excitations
                    t1 = time_ns()
                    state = capture(mixed, e)
                    sections["capture_s"] += seconds(t1)
                    t2 = time_ns()
                    try
                        assembly_indicator(mixed, reference, e, state; bem_budget=o.bem_budget,
                                           rng=MersenneTwister(first(o.seeds)))
                    catch err
                        err isa ArgumentError || rethrow()
                        push!(errors, sprint(showerror, err))
                    end
                    sections["indicator_s"] += seconds(t2)
                end
                sample!(p)
            finally
                release_condensed_coupled_system!(reference)
            end
        end
        try
            solve_request_impl(variant(request, "float32"; frequencies=o.frequencies, backend=o.backend))
        finally
            CONDENSED_SOLVED_HOOK[] = nothing
        end
    end
    wall = seconds(started)
    after = something(current_footprint(), 0)
    frequencies = o.frequencies === nothing ? request["frequencies_hz"] : o.frequencies
    record = Dict{String,Any}("sweep" => sweep, "repeat" => o.repeat, "indicator" => o.indicator, "wall_s" => wall,
        "frequency_hz" => length(frequencies) == 1 ? Float64(only(frequencies)) : Float64.(frequencies),
        "peak_footprint_MiB" => peak / 2^20, "footprint_growth_MiB" => (after - before) / 2^20,
        "footprint_metric" => Sys.isapple() ? "phys_footprint" : "VmRSS", "threads" => Threads.nthreads(),
        "bem_budget" => o.bem_budget, "not_computed" => unique(errors))
    merge!(record, sections)
    return record
end

# Sweep 1 is the process's first (compilation included), sweep 2 the warm repeat in the same process.
function timing(request, o, io)
    for sweep in 1:2
        GC.gc()
        emit(io, timed_sweep(request, o, sweep))
    end
end

function main(args)
    o = parse_options(args)
    request = JSON.parsefile(o.request_path)
    io = o.out === nothing ? stdout : open(o.out, "a")
    try
        o.mode == "accuracy" ? accuracy(request, o, io) : timing(request, o, io)
    finally
        io === stdout || close(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
