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
            @test_throws ErrorException MDL_CORE.dense_lu_library(ComplexF32)
            @test_throws ErrorException MDL_CORE.dense_lu!(randn(rng, ComplexF32, 8, 8) + 4I)
            @test startswith(MDL_CORE.dense_lu_library_diagnostic(ComplexF32), "unavailable")
            # Other element types and rectangular ComplexF32 keep Julia's LAPACK.
            for T in (Float32, Float64, ComplexF64)
                @test MDL_CORE.dense_lu_library(T) == "blas"
                A = randn(rng, T, 12, 12) + 4I
                @test MDL_CORE.dense_lu!(copy(A)).factors == lu(A).factors
            end
            R = randn(rng, ComplexF32, 9, 6)
            @test MDL_CORE.dense_lu!(copy(R)).factors == lu(R).factors
        end
    finally
        MDL_CORE.register_metal_dense_lu!(previous)
    end

    calls = Ref(0)
    with_metal_lu(mdl_lapack_standin(calls)) do
        @test MDL_CORE.dense_lu_library(ComplexF32) == "metal"
        @test MDL_CORE.dense_lu_library(ComplexF64) == "blas"

        # Forced row interchange: a zero (1,1) entry needs a pivot.
        A = randn(rng, ComplexF32, 32, 32) + 6I
        A[1, 1] = 0
        A[2, 1] = 10
        reference = lu(A)
        F = MDL_CORE.dense_lu!(copy(A))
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
        F2 = MDL_CORE.dense_lu!(copy(A2))
        @test opnorm(A * (F \ B) - B, 1) <= tol * opnorm(F \ B, 1)
        @test opnorm(A' * (F' \ B) - B, 1) <= tol * opnorm(F' \ B, 1)
        @test opnorm(A2 * (F2 \ B) - B, 1) <= tol * opnorm(F2 \ B, 1)

        # A zero last pivot with finite factors: reported through `info`, check semantics kept.
        S = randn(rng, ComplexF32, 16, 16)
        S[:, end] .= S[:, 1] .+ S[:, 2]
        S[end, :] .= 0                       # exactly singular, last pivot exactly zero
        G = MDL_CORE.dense_lu!(copy(S); check=false)
        @test all(isfinite, G.factors)
        @test G.info == 16 && !issuccess(G)
        @test_throws SingularException MDL_CORE.dense_lu!(copy(S))
        @test_throws SingularException MDL_CORE.dense_lu!(zeros(ComplexF32, 4, 4))
        @test MDL_CORE.dense_lu!(zeros(ComplexF32, 4, 4); check=false).info == 1
    end

    # Contract violations by the kernel are errors, not a wrong factor.
    with_metal_lu(A -> fill(1, size(A, 1) - 1)) do
        @test_throws ErrorException MDL_CORE.dense_lu!(randn(rng, ComplexF32, 6, 6) + 4I)
    end
    with_metal_lu(A -> (LinearAlgebra.LAPACK.getrf!(A); p = collect(1:size(A, 1)); p[3] = 2; p)) do
        @test_throws ErrorException MDL_CORE.dense_lu!(randn(rng, ComplexF32, 6, 6) + 4I)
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
