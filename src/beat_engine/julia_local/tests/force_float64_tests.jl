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

"""
Pointwise comparison of `x` with the reference `y` (#34 review point 3): the maximum complex
relative error over the non-zero reference values, and separately the maximum absolute error
(in the output's unit) at exact reference zeros. Dividing by `max(|y|, eps)` instead would let a
100 % error at a tiny non-zero value pass.
"""
function pointwise_errors(x, y)
    size(x) == size(y) || error("shape mismatch")
    relative = maximum((abs(a - b) / abs(b) for (a, b) in zip(x, y) if !iszero(b)); init=0.0)
    absolute = maximum((abs(a - b) for (a, b) in zip(x, y) if iszero(b)); init=0.0)
    return relative, absolute
end

"""
Relative error within `limit` at non-zero reference values, and absolute error within
`absolute_limit` at exact reference zeros. `absolute_limit` is in the output's unit (Pa, Pa/m,
A, m/s) and independent of the other values (#34 review 2); its default 0 demands an exact zero,
as expected when the forced and the regular run take the same FP64 CPU path.
"""
function within_limit(x, y, limit; absolute_limit=0.0)
    relative, absolute = pointwise_errors(x, y)
    return relative <= limit && absolute <= absolute_limit
end

@testset "pointwise error helper catches a 100 % error at a tiny value" begin
    y = ComplexF64[1e-30, 1.0, 0.0]
    @test pointwise_errors(2 .* y, y) == (1.0, 0.0)
    @test !within_limit(ComplexF64[2e-30, 1.0, 0.0], y, 1e-12)
    @test !within_limit(ComplexF64[1e-30, 1.0, 1e-3], y, 1e-12)
    @test within_limit(copy(y), y, 1e-12)
end

@testset "absolute error at an exact zero does not depend on the other values (#34 review 2)" begin
    for s in (1.0, 1e6)
        reference = ComplexF64[0, s]
        result = ComplexF64[1e-7, s]
        @test pointwise_errors(result, reference) == (0.0, 1e-7)
        @test !within_limit(result, reference, 1e-12)
        @test !within_limit(result, reference, 1e-12; absolute_limit=1e-8)
        @test within_limit(result, reference, 1e-12; absolute_limit=1e-6)
        @test within_limit(ComplexF64[0, s], reference, 1e-12)
    end
end

# Host test of the exterior field dispatch: only the device call is replaced, the control flow
# is the driver's (#34 review 1: the ROCm result must be returned, not passed on to the CPU path).
struct HostRocmFieldCache end
struct HostCudaFieldCache end
struct HostMetalFieldCache end
const HOST_FIELD_VALUE = ComplexF64[1.5 - 2.5im, -0.25 + 4im]
BeatEngineCore.evaluate_galerkin_field_rocm(points, mesh, p, n, k, ::HostRocmFieldCache) =
    HOST_FIELD_VALUE .* 1
BeatEngineCore.evaluate_galerkin_field_cuda(points, mesh, p, n, k, ::HostCudaFieldCache) =
    HOST_FIELD_VALUE .* 2
BeatEngineCore.evaluate_galerkin_field_metal(points, mesh, p, n, k, ::HostMetalFieldCache) =
    HOST_FIELD_VALUE .* 3

@testset "exterior_field returns the accelerator result (#34 review 1)" begin
    for (backend, cache, factor) in ((:rocm, HostRocmFieldCache(), 1), (:cuda, HostCudaFieldCache(), 2),
                                     (:metal, HostMetalFieldCache(), 3))
        for T in (Float32, Float64)
            points = [SVector{3,T}(0, 0, 1), SVector{3,T}(1, 0, 1)]
            pressure, neumann = zeros(Complex{T}, 3), zeros(Complex{T}, 1)
            @test exterior_field(points, nothing, pressure, neumann, T(1), cache, backend) ==
                  HOST_FIELD_VALUE .* factor
        end
    end
end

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
                    @test within_limit(x, y, 1e-12)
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
                relative, absolute = pointwise_errors(x, y)
                println("  $(tiny ? "tiny" : "2-kHz fixture") $(a["freq_hz"]) Hz $id: max complex rel. error forced vs float64 = $relative, abs. error at exact zeros = $absolute")
                @test within_limit(x, y, 1e-12)
            end
        end
    end
end

@testset "field requests keep their input format under the switch (#34 review point 1)" begin
    mktempdir() do directory
        request_path = joinpath(directory, "request.json")
        function pack(arrays, name, dtype, ::Type{T}, shape, values) where {T}
            # Round through Float32 first, so Float32 and Float64 files hold the same numbers.
            data = T.(values isa AbstractVector{<:Complex} ? ComplexF32.(values) : Float32.(values))
            write(joinpath(directory, name * "_" * dtype), data)
            arrays[name] = Dict{String,Any}("file" => name * "_" * dtype, "offset" => 0, "nbytes" => sizeof(data),
                                            "dtype" => dtype, "shape" => shape, "order" => "C", "byte_order" => "little")
        end
        function request(precision, backend, quantity)
            R = precision == "float64" ? Float64 : Float32
            coordinates = quantity == "pressure_gradient_v1" ? R : Float32
            arrays = Dict{String,Any}()
            pack(arrays, "boundary_points_m", binary_dtype_name(coordinates), coordinates, [3, 3], [0, 1, 0, 1, 1, 0, 0, 2, 0])
            pack(arrays, "boundary_triangles", "int64", Int64, [1, 3], [0, 1, 2])
            pack(arrays, "points_m", binary_dtype_name(coordinates), coordinates, [2, 3], [0.45, 1.3, 0.7, 1.45, 2.3, 1.7])
            pack(arrays, "boundary_pressure", binary_dtype_name(Complex{R}), Complex{R}, [3], [1 + 2im, 2 - 1im, 3 + 1im])
            pack(arrays, "boundary_normal_derivative", binary_dtype_name(Complex{R}), Complex{R}, [1], [2 + 3im])
            return Dict{String,Any}("binary_array_schema_version" => 1, "binary_arrays" => arrays,
                "domain_key" => "probe-$precision-$backend-$quantity", "precision" => precision, "bem_backend" => backend,
                "field_quantity" => quantity, "symmetry" => "off", "quadrature_order" => 4,
                "frequency_hz" => 500.0, "sound_speed_m_per_s" => 343.0, "binary_result_file" => "result.bin")
        end
        evaluate(r, force) = withenv("BLAB_FORCE_FLOAT64" => force, "BLAB_BEAT_GMRES_KRYLOV_PRECISION" => nothing) do
            redirect_stderr(devnull) do
                release_all_bem_field_evaluation_caches!()
                evaluate_bem_field_request(r, request_path), bem_field_forced_float64_report(r)
            end
        end
        for quantity in ("pressure", "pressure_gradient_v1")
            # FP64 reference: the same (exactly representable) data, explicitly requested in FP64.
            reference, none = evaluate(request("float64", "cpu", quantity), nothing)
            @test eltype(reference) == ComplexF64 && none === nothing
            unforced, _ = evaluate(request("float32", "cpu", quantity), nothing)
            @test eltype(unforced) == ComplexF32
            for backend in ("cpu", "metal"), precision in ("float32", "float64")
                values, report = evaluate(request(precision, backend, quantity), "1")
                @test eltype(values) == ComplexF64
                relative, absolute = pointwise_errors(values, reference)
                println("  field $quantity, $precision input, $backend requested: max complex rel. error vs float64 = $relative, abs. at zeros = $absolute")
                @test within_limit(values, reference, 1e-12)
                @test report["input_precision"] == precision && report["effective_precision"] == "float64"
                @test report["requested_backend"] == backend && report["effective_backend"] == "cpu"
                @test (report["backend_fallback_reason"] === nothing) == (backend == "cpu")
                encoded = write_field_binary_result(request(precision, backend, quantity), request_path, values)
                @test encoded["dtype"] == "complex128"
            end
            # Without the switch nothing is promoted or substituted by BLAB_FORCE_FLOAT64: no report,
            # requested Float32. Upstream 0.11.0 (a0f9099) serves Metal pressure gradients by first
            # requiring a functional Metal device and then using the host (CPU) evaluator at the
            # requested precision (BeatEngineCompiledDriver.jl, `cache_backend`), so on a Metal host
            # the values equal the unforced CPU Float32 ones; elsewhere the device check refuses.
            # Metal pressure itself runs on the device and is covered by the Metal CI job.
            if quantity == "pressure_gradient_v1"
                # Device availability decided independently of the call under test (ChatGPT review
                # on PR #38): a request that wrongly succeeds without Metal must fail here.
                metal_available = try
                    BeatEngineCore.metal_module().functional()
                catch
                    false
                end
                metal_request = () -> evaluate(request("float32", "metal", quantity), nothing)
                if metal_available
                    values, report = metal_request()
                    @test report === nothing && eltype(values) == ComplexF32
                    @test values == unforced
                else
                    @test_throws r"requires a functional Metal device|Metal\.jl could not be loaded" metal_request()
                end
            end
        end
    end
end
end
