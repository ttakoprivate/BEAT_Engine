# BLAB_DENSE_LU_LIBRARY=metal (issue #39, port 1): host side of the GPU dense LU. The GPU kernel is
# replaced by registered CPU stand-ins that honour the same contract (factors in LAPACK layout written
# into the matrix, LAPACK pivots returned), so dispatch, `info`/`check` semantics, solves and the FP64
# refinement around it are checked on any machine. The Metal kernel itself is tested on the Mac.
isdefined(@__MODULE__, :BeatEngineCoupledCondensed) ||
    include(joinpath(@__DIR__, "coupled_condensed_test_setup.jl"))
using Test, LinearAlgebra, Random

const MDL_CORE = BeatEngineCore

# Stand-in with the contract of the Metal kernel: LAPACK cgetrf, pivots returned.
function mdl_lapack_standin(calls::Ref{Int})
    return A -> begin
        calls[] += 1
        _, ipiv, info = LinearAlgebra.LAPACK.getrf!(A; check=false)
        return Int32.(ipiv)          # the GPU returns 32-bit pivots; the host widens them
    end
end

function with_metal_lu(f, standin)
    previous = MDL_CORE.register_metal_dense_lu!(standin)
    try
        return withenv(f, "BLAB_DENSE_LU_LIBRARY" => "metal")
    finally
        MDL_CORE.register_metal_dense_lu!(previous)
    end
end

@testset "dense LU library switch: metal (host contract)" begin
    rng = MersenneTwister(39)
    previous = MDL_CORE.register_metal_dense_lu!(nothing)
    try
        withenv("BLAB_DENSE_LU_LIBRARY" => "metal") do
            # No registered kernel: an error, never a silent CPU run; the diagnostic does not throw.
            @test_throws ErrorException MDL_CORE.dense_lu_library(ComplexF32; refined=true)
            @test_throws ErrorException MDL_CORE.dense_lu!(randn(rng, ComplexF32, 8, 8) + 4I; refined=true)
            @test startswith(MDL_CORE.dense_lu_library_diagnostic(ComplexF32; refined=true), "unavailable")
            # Unrefined calls never need the kernel (#44 review).
            @test MDL_CORE.dense_lu_library(ComplexF32) == "blas"
            # Other element types and rectangular ComplexF32 keep Julia's LAPACK.
            for T in (Float32, Float64, ComplexF64)
                @test MDL_CORE.dense_lu_library(T; refined=true) == "blas"
                A = randn(rng, T, 12, 12) + 4I
                @test MDL_CORE.dense_lu!(copy(A); refined=true).factors == lu(A).factors
            end
            R = randn(rng, ComplexF32, 9, 6)
            @test MDL_CORE.dense_lu!(copy(R); refined=true).factors == lu(R).factors
        end
    finally
        MDL_CORE.register_metal_dense_lu!(previous)
    end

    calls = Ref(0)
    with_metal_lu(mdl_lapack_standin(calls)) do
        @test MDL_CORE.dense_lu_library(ComplexF32; refined=true) == "metal"
        @test MDL_CORE.dense_lu_library(ComplexF64; refined=true) == "blas"
        @test MDL_CORE.dense_lu_library(ComplexF32) == "blas"

        # Forced row interchange: a zero (1,1) entry needs a pivot.
        A = randn(rng, ComplexF32, 32, 32) + 6I
        A[1, 1] = 0
        A[2, 1] = 10
        reference = lu(A)
        F = MDL_CORE.dense_lu!(copy(A); refined=true)
        @test calls[] == 1
        @test F isa LinearAlgebra.LU{ComplexF32,Matrix{ComplexF32}}
        @test F.ipiv[1] == 2 && F.ipiv == reference.ipiv
        @test issuccess(F) && F.info == 0
        # Forward and adjoint solves with several right-hand sides.
        B = randn(rng, ComplexF32, 32, 3)
        tol = 200 * eps(Float32) * opnorm(A, 1)
        X = F \ B
        @test opnorm(A * X - B, 1) <= tol * opnorm(X, 1)
        Y = F' \ B
        @test opnorm(A' * Y - B, 1) <= tol * opnorm(Y, 1)

        # Two factors of the same order alive at once: A's factor still solves after B's factorization.
        A2 = randn(rng, ComplexF32, 32, 32) + 6I
        F2 = MDL_CORE.dense_lu!(copy(A2); refined=true)
        @test opnorm(A * (F \ B) - B, 1) <= tol * opnorm(F \ B, 1)
        @test opnorm(A' * (F' \ B) - B, 1) <= tol * opnorm(F' \ B, 1)
        @test opnorm(A2 * (F2 \ B) - B, 1) <= tol * opnorm(F2 \ B, 1)

        # A zero last pivot with finite factors: reported through `info`, check semantics kept.
        S = randn(rng, ComplexF32, 16, 16)
        S[:, end] .= S[:, 1] .+ S[:, 2]
        S[end, :] .= 0                       # exactly singular, last pivot exactly zero
        G = MDL_CORE.dense_lu!(copy(S); check=false, refined=true)
        @test all(isfinite, G.factors)
        @test G.info == 16 && !issuccess(G)
        @test_throws SingularException MDL_CORE.dense_lu!(copy(S); refined=true)
        @test_throws SingularException MDL_CORE.dense_lu!(zeros(ComplexF32, 4, 4); refined=true)
        @test MDL_CORE.dense_lu!(zeros(ComplexF32, 4, 4); check=false, refined=true).info == 1
    end

    # Contract violations by the kernel are errors, not a wrong factor.
    with_metal_lu(A -> fill(1, size(A, 1) - 1)) do
        @test_throws ErrorException MDL_CORE.dense_lu!(randn(rng, ComplexF32, 6, 6) + 4I; refined=true)
    end
    with_metal_lu(A -> (LinearAlgebra.LAPACK.getrf!(A); p = collect(1:size(A, 1)); p[3] = 2; p)) do
        @test_throws ErrorException MDL_CORE.dense_lu!(randn(rng, ComplexF32, 6, 6) + 4I; refined=true)
    end
end

@testset "metal dense LU inside the FP64 refinement (RefinedDenseLU)" begin
    rng = MersenneTwister(390)
    n = 120
    matrix = randn(rng, ComplexF64, n, n) ./ sqrt(n) + 2I
    rhs = randn(rng, ComplexF64, n, 2)

    # An inexact GPU factor (factor of a perturbed matrix, ~1e-4 relative) is corrected by refinement.
    perturbed = A -> begin
        A .+= ComplexF32.(1f-4 .* randn(rng, ComplexF32, size(A)) .* maximum(abs, A))
        return LinearAlgebra.LAPACK.getrf!(A)[2]
    end
    with_metal_lu(perturbed) do
        refined = BeatEngineCoupledCondensed.RefinedDenseLU(matrix)
        @test refined.fallback_reason === nothing
        x = refined \ rhs
        @test norm(matrix * x - rhs, Inf) <= 1e3 * eps(Float64) * opnorm(matrix, Inf) * norm(x, Inf)
        @test refined.iterations >= 1
    end

    # A singular GPU factor (zero last pivot, finite factors) falls back to Float64 with a reason.
    zero_last = A -> begin
        ipiv = LinearAlgebra.LAPACK.getrf!(A)[2]
        A[end, end] = 0
        return ipiv
    end
    with_metal_lu(zero_last) do
        refined = @test_logs (:warn, r"singular or not finite") BeatEngineCoupledCondensed.RefinedDenseLU(matrix)
        @test refined.factor === nothing && refined.fallback !== nothing
        x = refined \ rhs
        @test norm(matrix * x - rhs, Inf) <= 1e3 * eps(Float64) * opnorm(matrix, Inf) * norm(x, Inf)
    end

    # Non-finite factors from the GPU also fall back.
    with_metal_lu(A -> (ipiv = LinearAlgebra.LAPACK.getrf!(A)[2]; A[3, 5] = NaN32; ipiv)) do
        refined = @test_logs (:warn, r"singular or not finite") BeatEngineCoupledCondensed.RefinedDenseLU(matrix)
        @test refined.fallback !== nothing
    end
end

@testset "metal dense LU is used only inside the refinement (#44 review)" begin
    rng = MersenneTwister(44)
    calls = Ref(0)
    with_metal_lu(mdl_lapack_standin(calls)) do
        # Direct exterior dense solve (method=:lu, no FP64 refinement): LAPACK, the GPU factor unused.
        A = ComplexF32[2 0; 0 3]
        b = ComplexF32[2, 3]
        x, report = MDL_CORE.beat_solve_dense_system(A, b; method=:lu)
        @test calls[] == 0
        @test report.method === :lu && !report.fell_back
        @test vec(x) == ComplexF32[1, 1]
        B = randn(rng, ComplexF32, 24, 24) + 6I
        @test MDL_CORE.dense_lu!(copy(B)).factors == lu(B).factors
        @test calls[] == 0

        # Both refinement entries use the registered factor.
        n = 90
        matrix = randn(rng, ComplexF64, n, n) ./ sqrt(n) + 2I
        rhs = randn(rng, ComplexF64, n, 2)
        refined = BeatEngineCoupledCondensed.RefinedDenseLU(matrix)
        @test calls[] == 1
        x = refined \ rhs
        @test norm(matrix * x - rhs, Inf) <= 1e3 * eps(Float64) * opnorm(matrix, Inf) * norm(x, Inf)
        @test MDL_CORE.dense_lu_library_diagnostic(ComplexF32; refined=true) == "metal"
        if isdefined(@__MODULE__, :split_fixture)
            f = split_fixture(rng, 160, 12)
            frhs = randn(rng, ComplexF64, f.n, 2)
            before = calls[]
            split = BeatEngineCoupledCondensed.SplitRefinedLU(split_build(f))
            @test calls[] == before + 1
            solution = split \ frhs
            @test isnothing(split.fallback)
            @test norm(solution - BeatEngineCoupledCondensed.RefinedDenseLU(dense_build(f)) \ frhs) /
                  norm(solution) < 1e-10
        end
    end
end

@testset "dense_lu_library names the factor's actual origin (#44 review)" begin
    rng = MersenneTwister(441)
    SDm = BeatEngineCoupledCondensed
    diag_of(f) = SDm._dense_solver_diagnostics((; factorization=f))
    n = 60
    matrix = randn(rng, ComplexF64, n, n) ./ sqrt(n) + 2I
    calls = Ref(0)
    with_metal_lu(mdl_lapack_standin(calls)) do
        d = diag_of(SDm.RefinedDenseLU(copy(matrix)))
        @test calls[] == 1
        @test d["dense_lu_library"] == "metal" && d["dense_lu_library_configured"] == "metal"
        # Float32 range exceeded: no Float32 factor ran, the GPU was not called.
        huge = copy(matrix); huge[1, 1] = 2.0^130
        refined = @test_logs (:warn, r"outside the Float32 range") SDm.RefinedDenseLU(huge)
        d = diag_of(refined)
        @test calls[] == 1
        @test d["dense_solver"] == "lu_float64_fallback"
        @test d["dense_lu_library"] == "none" && d["dense_lu_library_configured"] == "metal"
        # Device-held factor (CUDA path): its origin, not the configured host library.
        A32 = ComplexF32.(matrix)
        host = SDm.SplitDenseMatrix(n, Int[], Int[])
        copyto!(host.hi, A32)
        device_factor = lu(copy(A32))
        split = SDm.SplitRefinedLU(host, x -> ComplexF64.(device_factor \ x), () -> nothing)
        d = diag_of(split)
        @test calls[] == 1
        @test d["dense_lu_library"] == "cuda" && d["dense_lu_library_configured"] == "metal"
    end
    withenv("BLAB_DENSE_LU_LIBRARY" => nothing) do
        @test diag_of(SDm.RefinedDenseLU(copy(matrix)))["dense_lu_library"] == "blas"
    end
end

@testset "dense_lu_with_library! labels calls delegated to Julia's lu! (#44 review)" begin
    F, library = MDL_CORE.dense_lu_with_library!(BigFloat[2 0; 0 3])
    @test library == "julia" && F \ BigFloat[2, 3] == BigFloat[1, 1]
    for W in (Hermitian(ComplexF64[2 0; 0 3]), Symmetric([2.0 0; 0 3]))
        G, origin = MDL_CORE.dense_lu_with_library!(copy(W))
        @test origin == "julia" && G \ [2, 3] ≈ [1, 1]
    end
    @test last(MDL_CORE.dense_lu_with_library!(view(ComplexF64[2 0; 0 3], :, :))) == "blas"
    withenv("BLAB_DENSE_LU_LIBRARY" => nothing) do
        @test last(MDL_CORE.dense_lu_with_library!(ComplexF32[2 0; 0 3]; refined=true)) == "blas"
    end
end
