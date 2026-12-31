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

# #52 review on c0dc099 / 9fa30e9: stand-in device packages that count their calls.
module StandInCuda
const syncs = Ref(0); const reclaims = Ref(0); const queries = Ref(0)
synchronize() = (syncs[] += 1; nothing)
reclaim() = (reclaims[] += 1; nothing)
used_memory() = (queries[] += 1; 20 * 2^20)
end
module FailingMetal
const reclaims = Ref(0)
synchronize() = error("forced device wait failure")
reclaim() = (reclaims[] += 1; nothing)
struct Dev; currentAllocatedSize::Int; end
device() = Dev(3 * 2^20)
end
module MetalWithoutReclaim
synchronize() = nothing
end
@testset "release status: a failed device wait is never reported as done (#52)" begin
    withenv("BLAB_HMAT_RELEASE" => nothing, "BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => nothing,
            "BLAB_HMAT_MEMLOG_FILE" => nothing) do
        empty!(HMAT_MEMLOG)
        ran = @test_logs (:warn, r"sync failed: .*forced device wait failure") match_mode=:any begin
            hmat_release_memory!("probe"; device="metal", metal=FailingMetal, cuda=nothing)
        end
        @test ran == true                  # the GC still ran
        r = only(HMAT_MEMLOG)
        @test r.phase == "released_after_probe" && r.release_ok == false
        @test startswith(r.sync, "failed: ") && occursin("forced device wait failure", r.sync)
        @test r.pool_reclaim == "done" && FailingMetal.reclaims[] == 1
        @test r.device_status == "ok" && r.device_allocated_mb == 3.0
        # A missing optional pool function is not a driver error.
        empty!(HMAT_MEMLOG)
        hmat_release_memory!("probe"; device="metal", metal=MetalWithoutReclaim, cuda=nothing)
        r = only(HMAT_MEMLOG)
        @test r.sync == "done" && r.pool_reclaim == "not_supported" && r.release_ok == true
        @test startswith(r.device_status, "failed: ")   # no `device` function in this stand-in: a query error
        # Device package not loaded, and the CPU instance with a GPU package loaded.
        empty!(HMAT_MEMLOG)
        hmat_release_memory!("probe"; device="metal", metal=nothing, cuda=StandInCuda)
        hmat_release_memory!("probe"; device="cpu", metal=FailingMetal, cuda=StandInCuda)
        r1, r2 = HMAT_MEMLOG
        @test r1.sync == "not_applicable" && r1.pool_reclaim == "not_applicable" && r1.device_status == "unavailable"
        @test r2.sync == "not_applicable" && r2.pool_reclaim == "not_applicable" && r2.device_status == "not_applicable"
        @test r1.release_ok && r2.release_ok
        @test StandInCuda.syncs[] == 0 && StandInCuda.reclaims[] == 0 && StandInCuda.queries[] == 0
        @test FailingMetal.reclaims[] == 1
        empty!(HMAT_MEMLOG)
    end
end
@testset "memory counters belong to the instance's device (#52)" begin
    q0 = StandInCuda.queries[]
    @test _hmat_device_allocated_bytes("cpu"; metal=FailingMetal, cuda=StandInCuda) == (UInt64(0), "not_applicable")
    @test _hmat_device_allocated_bytes("cuda"; metal=nothing, cuda=nothing) == (UInt64(0), "unavailable")
    @test StandInCuda.queries[] == q0
    @test _hmat_device_allocated_bytes("cuda64"; metal=nothing, cuda=StandInCuda) == (UInt64(20 * 2^20), "ok")
    @test StandInCuda.queries[] == q0 + 1
    withenv("BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => nothing, "BLAB_HMAT_MEMLOG_FILE" => nothing) do
        empty!(HMAT_MEMLOG)
        hmat_memlog("p"; cuda=StandInCuda)              # default device: cpu
        hmat_memlog("p"; device="cpu", metal=FailingMetal, cuda=StandInCuda)
        @test all(r -> r.device_status == "not_applicable" && r.device_allocated_mb == 0, HMAT_MEMLOG)
        @test StandInCuda.queries[] == q0 + 1
        empty!(HMAT_MEMLOG)
    end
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
# #52 review on 9fa30e9: the hook keeps its docstring next to the `_hmat_build_A` helper, and every memory
# record of a solve (phase callbacks of the build, preconditioner and GMRES included) uses the counters of
# the instance's device only. Probe registrations with stand-in device packages, through the JSON driver.
@testset "hook docstring and per-instance device counters through the JSON driver (#52)" begin
    @test haskey(Base.Docs.meta(@__MODULE__), Base.Docs.Binding(@__MODULE__, :hmatrix_bem_solver))
    @test occursin("Returns a `bem_solver`", string(@doc hmatrix_bem_solver))
    request = request64()
    BeatEngineCoupledCondensed.register_external_bem_solver!("hmatrix_cpu_probe",
        () -> hmatrix_external_bem_solver(; device="cpu", device_cuda=StandInCuda, device_metal=FailingMetal))
    BeatEngineCoupledCondensed.register_external_bem_solver!("hmatrix_cuda_probe",
        () -> (; bem_solver=hmatrix_bem_solver(; device="cuda", device_cuda=StandInCuda, device_metal=FailingMetal),
               diagnostics=() -> nothing))
    try
        withenv(coupled_workload_environment(; mumps=false, defaults=:cpu)..., "BLAB_HMAT_MEMLOG" => "1",
                "BLAB_HMAT_MEMLOG_GC" => nothing, "BLAB_HMAT_MEMLOG_FILE" => nothing, "BLAB_HMAT_RELEASE" => nothing) do
            s0, r0, q0 = StandInCuda.syncs[], StandInCuda.reclaims[], StandInCuda.queries[]
            empty!(HMAT_MEMLOG)
            cpu = withenv(() -> solve_coupled_workload(request), "BLAB_COUPLED_BEM_SOLVER" => "hmatrix_cpu_probe")
            @test cpu.outcome.solved_count == length(request["frequencies_hz"])
            records = reduce(vcat, [r["diagnostics"]["coupled_bem_solver_diagnostics"]["memlog"] for r in cpu.results])
            phases = Set(r["phase"] for r in records)
            @test all(p -> p in phases, ("frequency_start", "H_A_done", "released_after_H_A", "factorize_start",
                                         "coupled_border_blocks_done", "preconditioner_done", "gmres_chunk_start",
                                         "gmres_chunk_done", "frequency_diagnostics"))
            @test all(r -> r["device_status"] == "not_applicable" && r["device_allocated_mb"] == 0, records)
            @test all(r -> r["sync"] == "not_applicable" && r["release_ok"],
                      filter(r -> startswith(r["phase"], "released_after_"), records))
            @test (StandInCuda.syncs[], StandInCuda.reclaims[], StandInCuda.queries[]) == (s0, r0, q0)
            # Positive control: a cuda instance waits, reclaims and reads its (stand-in) counters.
            empty!(HMAT_MEMLOG)
            cuda = withenv(() -> solve_coupled_workload(request), "BLAB_COUPLED_BEM_SOLVER" => "hmatrix_cuda_probe")
            @test cuda.outcome.solved_count == length(request["frequencies_hz"])
            hook_records = filter(r -> !startswith(r.phase, "gmres_chunk"), HMAT_MEMLOG)
            @test !isempty(hook_records) && all(r -> r.device_status == "ok" && r.device_allocated_mb == 20.0, hook_records)
            @test all(r -> r.sync == "done" && r.pool_reclaim == "done",
                      filter(r -> startswith(r.phase, "released_after_"), HMAT_MEMLOG))
            @test StandInCuda.syncs[] > s0 && StandInCuda.reclaims[] > r0 && StandInCuda.queries[] > q0
            # GMRES records name the instance's device; its real package (not the stand-in) is not loaded here.
            @test all(r -> r.device_status == "unavailable", filter(r -> startswith(r.phase, "gmres_chunk"), HMAT_MEMLOG))
            empty!(HMAT_MEMLOG)
        end
    finally
        BeatEngineCoupledCondensed.unregister_external_bem_solver!("hmatrix_cpu_probe")
        BeatEngineCoupledCondensed.unregister_external_bem_solver!("hmatrix_cuda_probe")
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
