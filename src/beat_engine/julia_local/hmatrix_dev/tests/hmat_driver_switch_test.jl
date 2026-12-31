# Roadmap step 6: `BLAB_COUPLED_BEM_SOLVER=hmatrix` through the real JSON driver. Loading
# hmatrix_dev/hmat_engine_solver.jl registers the H-matrix solver; the tiny compiled coupled workload
# (Float64) is then solved with the dense path and with the H-matrix path, and every output is compared
# pointwise (complex relative error) against the dense Float64 result. Also checks the per-frequency
# H-matrix diagnostics and the BLAB_HMATRIX_* settings. Run from src/beat_engine/julia_local with FMM3D,
# Krylov, LinearMaps, KernelAbstractions, Adapt on JULIA_LOAD_PATH:
#   julia --project=. hmatrix_dev/tests/hmat_driver_switch_test.jl
# A wiring and accuracy check on a tiny workload, not an h343 qualification and not a performance measurement.
module HMatDriverSwitchTest
using Test, LinearAlgebra
const JL_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const ENGINE_DIR = JL_ROOT  # used by CompiledCoupledWorkload.jl
include(joinpath(JL_ROOT, "BeatEngineCompiledDriver.jl"))
include(joinpath(JL_ROOT, "..", "julia_engine", "CompiledCoupledWorkload.jl"))
include(joinpath(JL_ROOT, "src", "BeatEngineFmm.jl")); using .BeatEngineFmm
include(joinpath(JL_ROOT, "hmatrix_dev", "hmat_engine_solver.jl"))

# Same bound as hmat_engine_hook_test.jl (HMAT_TOL 1e-6, GMRES rtol 1e-9), pointwise for every output.
const SWITCH_BOUND = 1e-4

decode(q) = copy(reinterpret(q["values"]["dtype"] == "complex64" ? ComplexF32 : ComplexF64,
                            base64decode(q["values"]["content_base64"])))

function request64()
    request = JSON.parse(JSON.json(coupled_workload_request(; tiny=true)))
    request["solver_options"]["precision"] = "float64"
    return request
end

@testset "hmatrix settings from the environment" begin
    o = hmatrix_options_from_env(Dict{String,String}())
    @test o == (tol=1e-6, eta=1.0, leaf=48, rtol=1e-9, maxiter=300, batch=8, device="cpu")
    o = hmatrix_options_from_env(Dict("BLAB_HMATRIX_DEVICE" => " Metal "))
    @test o.device == "metal" && o.tol == 1e-5
    @test hmatrix_options_from_env(Dict("BLAB_HMATRIX_DEVICE" => "cuda64")).tol == 1e-6
    @test hmatrix_options_from_env(Dict("BLAB_HMATRIX_DEVICE" => "metal", "BLAB_HMATRIX_TOL" => "1e-5")).tol == 1e-5
    @test hmatrix_options_from_env(Dict("BLAB_HMATRIX_BATCH" => "3")).batch == 3
    @test_throws ArgumentError hmatrix_options_from_env(Dict("BLAB_HMATRIX_DEVICE" => "rocm"))
    @test hmatrix_device_kernel("cpu") == (; entry_type=Float64, todev=identity)
    isnothing(_HMAT_METAL) && @test_throws ErrorException hmatrix_device_kernel("metal")
    isnothing(_HMAT_CUDA) && @test_throws ErrorException hmatrix_device_kernel("cuda")
    o = hmatrix_options_from_env(Dict("BLAB_HMATRIX_TOL" => "1e-8", "BLAB_HMATRIX_LEAF" => "32", "BLAB_HMATRIX_RTOL" => " 1e-12 "))
    @test o.tol == 1e-8 && o.leaf == 32 && o.rtol == 1e-12 && o.eta == 1.0 && o.maxiter == 300
    for (name, value) in (("BLAB_HMATRIX_TOL", "0"), ("BLAB_HMATRIX_TOL", "abc"), ("BLAB_HMATRIX_ETA", "-1"),
                          ("BLAB_HMATRIX_LEAF", "1.5"), ("BLAB_HMATRIX_MAXITER", "0"), ("BLAB_HMATRIX_RTOL", "Inf"),
                          ("BLAB_HMATRIX_BATCH", "0"))
        @test_throws ArgumentError hmatrix_options_from_env(Dict(name => value))
    end
    @test haskey(BeatEngineCoupledCondensed._EXTERNAL_BEM_SOLVERS, "hmatrix")
end

# #52: a CPU instance must not reclaim a device pool, also when Metal.jl / CUDA.jl is loaded.
module CountingPool; const calls = Ref(0); reclaim() = (calls[] += 1; nothing); end
@testset "memory release reclaims only the instance's own device pool" begin
    P = CountingPool
    @test _hmat_pools_to_reclaim("cpu", P, P) == ()
    @test _hmat_pools_to_reclaim("cpu", P, nothing) == ()
    @test _hmat_pools_to_reclaim("cpu", nothing, P) == ()
    @test _hmat_pools_to_reclaim("metal", P, P) == (P,)
    @test _hmat_pools_to_reclaim("metal", nothing, P) == ()
    @test _hmat_pools_to_reclaim("cuda", P, P) == (P,)
    @test _hmat_pools_to_reclaim("cuda64", nothing, P) == (P,)
    @test _hmat_pools_to_reclaim("cuda", P, nothing) == ()
    @test_throws UndefKeywordError hmat_release_memory!("x")
    withenv("BLAB_HMAT_RELEASE" => "0") do
        @test hmat_release_memory!("x"; device="cpu") == false
    end
    withenv("BLAB_HMAT_RELEASE" => nothing, "BLAB_HMAT_MEMLOG" => "0") do
        @test hmat_release_memory!("x"; device="cpu") == true
    end
    @test P.calls[] == 0
end

@testset "BLAB_COUPLED_BEM_SOLVER=hmatrix through the JSON driver" begin
    request = request64()
    withenv(coupled_workload_environment(; mumps=false, defaults=:cpu)...) do
        dense = solve_coupled_workload(request)
        hmat = withenv("BLAB_COUPLED_BEM_SOLVER" => "hmatrix") do
            solve_coupled_workload(request)
        end
        nfreq = length(request["frequencies_hz"])
        @test dense.outcome.solved_count == nfreq && hmat.outcome.solved_count == nfreq
        for (d, h) in zip(dense.results, hmat.results)
            hd = h["diagnostics"]
            @test hd["coupled_bem_solver"] == "hmatrix"
            @test hd["interface_elimination"] == "none"
            @test hd["linear_solver"] == "cpu_umfpack_schur_plus_external_hmatrix" && hd["dense_solver"] === nothing
            @test hd["coupled_sweep_pipeline"] == false
            stats = hd["coupled_bem_solver_diagnostics"]
            @test stats["solver"] == "hmatrix"
            @test stats["build"]["tol"] == 1e-6 && 0 < stats["build"]["storage_A"] <= 1.0
            @test !isempty(stats["gmres_iterations"]) && all(stats["gmres_solved"])
            @test all(r -> r <= 1e-9, stats["gmres_relative_residuals"])
            println("  hmatrix switch $(d["freq_hz"]) Hz: GMRES iterations $(stats["gmres_iterations"]), ",
                    "residuals $(stats["gmres_relative_residuals"]), storage A $(stats["build"]["storage_A"]), ",
                    "storage C $(stats["build"]["storage_C"])")
            @test [q["id"] for q in d["quantities"]] == [q["id"] for q in h["quantities"]]
            for (qd, qh) in zip(d["quantities"], h["quantities"])
                r = ComplexF64.(decode(qd)); c = ComplexF64.(decode(qh))
                nz = .!iszero.(r)
                rel = maximum(abs.(c[nz] .- r[nz]) ./ abs.(r[nz]); init=0.0)
                zero_abs = maximum(abs.(c[.!nz]); init=0.0)
                println("  hmatrix switch $(d["freq_hz"]) Hz $(qd["id"]) ($(qd["unit"])): max complex relative error ",
                        "vs dense Float64 $(rel), entries $(count(nz)), exact zeros $(count(!, nz)) with max abs ",
                        "$(zero_abs) $(qd["unit"])")
                @test rel < SWITCH_BOUND
                @test zero_abs <= SWITCH_BOUND * maximum(abs, r; init=0.0)
            end
        end
        # The tiny workload's BEM mesh has no admissible block pair even at leaf 8 (storage 1.0): this file
        # checks the switch, the settings and the JSON wiring. Compression accuracy against the dense Float64
        # path is covered on the larger fixture by hmat_engine_hook_test.jl.
        tight = withenv("BLAB_COUPLED_BEM_SOLVER" => "hmatrix", "BLAB_HMATRIX_TOL" => "1e-8",
                        "BLAB_HMATRIX_RTOL" => "1e-12", "BLAB_HMATRIX_LEAF" => "8") do
            solve_coupled_workload(request)
        end
        for r in tight.results
            build = r["diagnostics"]["coupled_bem_solver_diagnostics"]["build"]
            println("  hmatrix switch leaf 8 $(r["freq_hz"]) Hz: storage A $(build["storage_A"]), storage C $(build["storage_C"]), ",
                    "GMRES iterations $(r["diagnostics"]["coupled_bem_solver_diagnostics"]["gmres_iterations"])")
            @test build["tol"] == 1e-8 && build["leaf"] == 8 && build["rtol"] == 1e-12 && build["maxiter"] == 300
            @test build["storage_A"] == 1.0  # no compression on this mesh, see above
        end
        for (d, t) in zip(dense.results, tight.results), (qd, qt) in zip(d["quantities"], t["quantities"])
            r = ComplexF64.(decode(qd)); c = ComplexF64.(decode(qt)); nz = .!iszero.(r)
            rel = maximum(abs.(c[nz] .- r[nz]) ./ abs.(r[nz]); init=0.0)
            println("  hmatrix switch tol 1e-8 leaf 8 $(d["freq_hz"]) Hz $(qd["id"]): max complex relative error $(rel)")
            @test rel < 1e-6
        end
    end
end
# Codex P1 on f42c620: the real worker entry coupled_solver.jl (source driver, BLAB_BEAT_ENGINE_BUNDLE=0)
# must load and register the H-matrix solver by itself from BLAB_COUPLED_BEM_SOLVER=hmatrix, with no
# test-side include. Run as a separate process on the same tiny request and compared with the in-process
# dense Float64 run.
@testset "BLAB_COUPLED_BEM_SOLVER=hmatrix through the coupled_solver.jl worker process" begin
    request = request64()
    withenv(coupled_workload_environment(; mumps=false, defaults=:cpu)...) do
        dense = solve_coupled_workload(request)
        lines = mktemp() do path, io
            JSON.print(io, request); close(io)
            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(JL_ROOT) $(joinpath(JL_ROOT, "coupled_solver.jl"))`
            env = copy(ENV)
            env["BLAB_COUPLED_BEM_SOLVER"] = "hmatrix"; env["BLAB_BEAT_ENGINE_BUNDLE"] = "0"
            env["BLAB_HMATRIX_MAXITER"] = "250"
            readlines(pipeline(setenv(cmd, env); stdin=path))
        end
        results = [JSON.parse(l) for l in lines if startswith(l, "{") && occursin("\"freq_hz\"", l)]
        @test length(results) == length(dense.results)
        for (d, h) in zip(dense.results, results)
            hd = h["diagnostics"]
            @test hd["coupled_bem_solver"] == "hmatrix"
            @test hd["linear_solver"] == "cpu_umfpack_schur_plus_external_hmatrix"
            @test hd["coupled_bem_solver_diagnostics"]["build"]["maxiter"] == 250
            @test all(hd["coupled_bem_solver_diagnostics"]["gmres_solved"])
            for (qd, qh) in zip(d["quantities"], h["quantities"])
                r = ComplexF64.(decode(qd)); c = ComplexF64.(decode(qh)); nz = .!iszero.(r)
                rel = maximum(abs.(c[nz] .- r[nz]) ./ abs.(r[nz]); init=0.0)
                println("  hmatrix worker process $(d["freq_hz"]) Hz $(qd["id"]) ($(qd["unit"])): max complex relative ",
                        "error vs dense Float64 $(rel), entries $(count(nz)), exact zeros $(count(!, nz))")
                @test rel < SWITCH_BOUND
            end
        end
    end
end
# Codex P2 on f42c620: a failing H-matrix build must not leave the process-wide BLAS thread count at 1
# (the persistent worker catches the error and keeps serving requests). The batched ACA is replaced by
# one that throws inside the single-threaded region; this test runs last because it redefines it.
@testset "BLAS thread count restored after a failing H-matrix build" begin
    threads = max(2, LinearAlgebra.BLAS.get_num_threads())
    LinearAlgebra.BLAS.set_num_threads(threads)
    Core.eval(@__MODULE__, :(aca_batched(states::Vector{ACAState}, entries, tol::Float64) = error("forced ACA failure")))
    request = request64()
    failure = withenv(coupled_workload_environment(; mumps=false, defaults=:cpu)...,
                      "BLAB_COUPLED_BEM_SOLVER" => "hmatrix") do
        try
            solve_request(request); ""
        catch err
            sprint(showerror, err)
        end
    end
    @test occursin("forced ACA failure", failure)
    @test LinearAlgebra.BLAS.get_num_threads() == threads
end
end
