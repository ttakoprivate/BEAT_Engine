# BLAB_FORCE_FLOAT64 (#26): one switch that runs the whole computation in FP64.
# No numerical baselines are generated: the forced run is compared with the existing
# precision=float64 CPU run of the same request.
module ForceFloat64Tests
using Test, StaticArrays, LinearAlgebra, Base64
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))
include(joinpath(@__DIR__, "exterior_test_helpers.jl"))
include(joinpath(@__DIR__, "exterior_transducer_helpers.jl"))
const ENGINE_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ENGINE_DIR, "..", "julia_engine", "CompiledCoupledWorkload.jl"))

@testset "BLAB_FORCE_FLOAT64 switch values" begin
    for value in ("", "0", "off", "false", "no", " OFF ")
        @test !beat_force_float64(value)
    end
    for value in ("1", "on", "true", "yes", " On ")
        @test beat_force_float64(value)
    end
    for value in ("2", "float64", "auto", "y")
        @test_throws ErrorException beat_force_float64(value)
    end
end

@testset "beat_forced_precision" begin
    # Switch off: the request is untouched, no report.
    for backend in (:cpu, :cuda, :rocm, :metal), precision in ("float32", "float64")
        @test beat_forced_precision(precision, backend; force=false, krylov="") == (precision, backend, nothing)
    end
    # Switch on: FP64 everywhere, the backend kept where FP64 exists.
    for backend in (:cpu, :cuda, :rocm), precision in ("float32", "float64", "complex64")
        name, effective, report = beat_forced_precision(precision, backend; force=true, krylov="")
        @test name == "float64" && effective === backend
        @test report["requested_precision"] == precision && report["effective_precision"] == "float64"
        @test report["requested_backend"] == report["effective_backend"] == String(backend)
        @test report["backend_fallback_reason"] === nothing
        @test report["switch"] == BEAT_FORCE_FLOAT64_ENV == "BLAB_FORCE_FLOAT64"
    end
    # Metal has no FP64: an announced fallback to the CPU, never a silent one.
    name, effective, report = redirect_stderr(devnull) do
        beat_forced_precision("float32", :metal; force=true, krylov="")
    end
    @test name == "float64" && effective === :cpu
    @test report["requested_backend"] == "metal" && report["effective_backend"] == "cpu"
    @test occursin("Metal has no FP64", report["backend_fallback_reason"])
    # A Float32 Krylov basis contradicts the switch; f64 or unset does not.
    for krylov in ("f32", "float32", " single ")
        @test_throws ErrorException beat_forced_precision("float32", :cpu; force=true, krylov=krylov)
        @test beat_forced_precision("float32", :cpu; force=false, krylov=krylov)[3] === nothing
    end
    @test beat_forced_precision("float32", :cpu; force=true, krylov="f64")[1] == "float64"
    # The environment is read when no keyword is given.
    withenv("BLAB_FORCE_FLOAT64" => "1", "BLAB_BEAT_GMRES_KRYLOV_PRECISION" => nothing) do
        @test beat_forced_precision("float32", :cpu)[1] == "float64"
    end
    withenv("BLAB_FORCE_FLOAT64" => nothing) do
        @test beat_forced_precision("float32", :cpu) == ("float32", :cpu, nothing)
    end
end

@testset "forced exterior run equals the CPU float64 run" begin
    mktemp() do path, io
        mesh_file(io, sphere(0.1, SVector(0., 0., 0.), 2))
        r = driver_request(path; backend="cpu"); r["frequencies_hz"] = [50., 100.]
        r["solver_options"]["precision"] = "float64"
        reference = withenv(() -> captured(r), "BLAB_FORCE_FLOAT64" => nothing)
        @test all(a["diagnostics"]["forced_float64"] === nothing for a in reference)
        @test all(a["diagnostics"]["precision"] == "float64" for a in reference)
        unforced32 = begin
            r["solver_options"]["precision"] = "float32"
            withenv(() -> captured(r), "BLAB_FORCE_FLOAT64" => nothing)
        end
        @test all(a["diagnostics"]["precision"] == "float32" for a in unforced32)
        # Float32 request and Float32 request on Metal, both forced to FP64 on the CPU.
        for backend in ("cpu", "metal")
            r["solver_options"]["precision"] = "float32"
            r["solver_options"]["bem_backend"] = backend
            forced = withenv(() -> redirect_stderr(() -> captured(r), devnull),
                             "BLAB_FORCE_FLOAT64" => "1", "BLAB_BEAT_GMRES_KRYLOV_PRECISION" => nothing)
            @test length(forced) == length(reference)
            for (a, b) in zip(forced, reference)
                @test a["diagnostics"]["precision"] == "float64"
                @test a["diagnostics"]["bem_backend"] == "cpu"
                report = a["diagnostics"]["forced_float64"]
                @test report["requested_precision"] == "float32"
                @test report["requested_backend"] == backend && report["effective_backend"] == "cpu"
                @test (report["backend_fallback_reason"] === nothing) == (backend == "cpu")
                actual, expected = quantities(a), quantities(b)
                @test keys(actual) == keys(expected)
                for q in keys(expected)
                    @test actual[q]["values"]["dtype"] == expected[q]["values"]["dtype"]
                    x, y = decoded(actual[q]), decoded(expected[q])
                    # Same FP64 CPU path: agreement at the 1e-12 limit agreed in #26.
                    @test maximum(abs.(x .- y) ./ max.(abs.(y), eps(Float64))) <= 1e-12
                end
            end
        end
        r["solver_options"]["bem_backend"] = "cpu"
        withenv("BLAB_FORCE_FLOAT64" => "1", "BLAB_BEAT_GMRES_KRYLOV_PRECISION" => "f32") do
            @test_throws Exception captured(r)
        end
    end
end

@testset "forced coupled run equals the CPU float64 run (tiny workload and 2-kHz fixture)" begin
    function workload(; tiny::Bool, precision::String)
        request = JSON.parse(JSON.json(coupled_workload_request(; tiny)))
        tiny || (request["frequencies_hz"] = [2000.0])
        request["solver_options"]["precision"] = precision
        request["solver_options"]["bem_backend"] = "cpu"
        return request
    end
    run(request, force) = withenv(coupled_workload_environment(; mumps=false, defaults=:cpu)...,
                                  "BLAB_FORCE_FLOAT64" => force, "BLAB_BEAT_GMRES_KRYLOV_PRECISION" => nothing) do
        solve_coupled_workload(request)
    end
    values(q) = ComplexF64.(copy(reinterpret(q["values"]["dtype"] == "complex64" ? ComplexF32 : ComplexF64,
                                             base64decode(q["values"]["content_base64"]))))
    for tiny in (true, false)
        reference = run(workload(; tiny, precision="float64"), nothing)
        forced = run(workload(; tiny, precision="float32"), "1")
        @test forced.outcome.solved_count == reference.outcome.solved_count == (tiny ? 2 : 1)
        for (a, b) in zip(forced.results, reference.results)
            d = a["diagnostics"]
            @test d["precision"] == "float64" && startswith(d["dense_solver"], "lu_float64")
            @test d["forced_float64"]["requested_precision"] == "float32"
            @test b["diagnostics"]["forced_float64"] === nothing
            # No Float32 solve, so no Float32 output error estimate.
            @test !any(startswith(k, "dense_output_estimated") for k in keys(d))
            ids = sort([q["id"] for q in b["quantities"]])
            @test sort([q["id"] for q in a["quantities"]]) == ids
            for id in ids
                qa = only(q for q in a["quantities"] if q["id"] == id)
                qb = only(q for q in b["quantities"] if q["id"] == id)
                @test qa["values"]["dtype"] == qb["values"]["dtype"]
                x, y = values(qa), values(qb)
                error = maximum(abs.(x .- y) ./ max.(abs.(y), floatmin(Float64)); init=0.0)
                println("  $(tiny ? "tiny" : "2-kHz fixture") $(a["freq_hz"]) Hz $id: max complex rel. error forced vs float64 = $error")
                @test error <= 1e-12
            end
        end
    end
end
end
