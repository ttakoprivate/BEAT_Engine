# Regression test for the convergence status of `_hmat_batched_gmres` (ChatGPT review on PR #33):
# a column may only be reported `solved` when its explicitly recomputed relative residual is finite and
# `<= rtol`. Loads just that function from hmat_engine_solver.jl (no FMM3D or H-matrix code needed).
#
#   julia --project=src/beat_engine/julia_local src/beat_engine/julia_local/hmatrix_dev/tests/hmat_gmres_status_test.jl
using LinearAlgebra, Test
BLAS.set_num_threads(1)

let src = read(joinpath(@__DIR__, "..", "hmat_engine_solver.jl"), String)
    found = false
    for ex in Meta.parseall(src).args
        f = ex
        if f isa Expr && f.head === :macrocall           # docstring: Core.@doc "..." function ... end
            f = f.args[end]
        end
        if f isa Expr && f.head === :function && occursin("_hmat_batched_gmres", string(f.args[1]))
            Core.eval(@__MODULE__, f); found = true
        end
    end
    found || error("_hmat_batched_gmres not found in hmat_engine_solver.jl")
end

true_residual(A, X, B, c) = norm(B[:, c] - A * X[:, c]) / norm(B[:, c])

@testset "batched GMRES: solved only from the explicit residual" begin
    # The reproduction from the review: Krylov space exhausted after 2 iterations (breakdown / estimate
    # below rtol) while the true residual was 1.9e-6 > 1e-9 and the column was reported solved.
    A = ComplexF64[1 1; 1 1 + 1e-10]
    B = ComplexF64[1 0 1; 0 0 1]
    for (maxiter, memory) in ((300, 300), (2, 300), (40, 2))
        X, s = _hmat_batched_gmres(V -> A * V, identity, B; rtol=1e-9, maxiter=maxiter, memory=memory)
        @test s[2].solved && s[2].iterations == 0 && iszero(X[:, 2])        # zero column
        for c in (1, 3)
            r = true_residual(A, X, B, c)
            @test isapprox(s[c].residual, r; rtol=1e-6, atol=1e-13)
            @test s[c].iterations <= maxiter
            @test !s[c].solved || (isfinite(s[c].residual) && s[c].residual <= 1e-9)
        end
    end
    # Budget exhausted on purpose: unsolved unless the true residual really meets rtol.
    X, s = _hmat_batched_gmres(V -> A * V, identity, B[:, 1:1]; rtol=1e-14, maxiter=2)
    @test !s[1].solved || s[1].residual <= 1e-14

    # Well-conditioned complex system with a right preconditioner and restarts: all columns converge,
    # and the reported residual is the true one.
    n = 40
    M = Matrix{ComplexF64}(I, n, n) .+ 0.3 .* ComplexF64[sin(i + 2j) + im * cos(3i - j) for i in 1:n, j in 1:n] ./ sqrt(n)
    P = Diagonal(ComplexF64[1 + 0.1i for i in 1:n])
    R = ComplexF64[cos(i * c) + im * sin(i + c) for i in 1:n, c in 1:5]
    for (batch, memory) in ((1, 300), (3, 7), (8, 4))
        X, s = _hmat_batched_gmres(V -> M * V, V -> P \ V, R; rtol=1e-10, maxiter=400, batch=batch, memory=memory)
        for c in 1:5
            @test s[c].solved
            r = true_residual(M, X, R, c)
            @test r <= 1e-10 && isapprox(s[c].residual, r; rtol=1e-3)   # both ~1e-11: rounding
        end
    end

    # Singular projected system in one column (ChatGPT review on PR #42): column 2 has no solution
    # (A b = 0, zero Hessenberg diagonal), column 1 an exact one. The breakdown used to throw
    # SingularException for the whole batch; now column 1 is solved, column 2 reported unsolved with its
    # true residual and iterate, which is what the callers' FmmNotConvergedError path needs.
    As = ComplexF64[1 0; 0 0]
    for (batch, maxiter) in ((8, 4), (1, 4), (8, 300))
        X, s = _hmat_batched_gmres(V -> As * V, identity, ComplexF64[1 0; 0 1]; rtol=1e-9, maxiter=maxiter,
                                   batch=batch)
        @test s[1].solved && s[1].residual <= 1e-9 && X[:, 1] ≈ ComplexF64[1, 0]
        @test !s[2].solved && isapprox(s[2].residual, 1.0; atol=1e-12) && iszero(X[:, 2])
        @test s[2].iterations <= maxiter
    end
    X, s = _hmat_batched_gmres(V -> As * V, identity, ComplexF64[1; 0;;]; rtol=1e-9, maxiter=4)
    @test s[1].solved && s[1].residual == 0 && X[:, 1] == ComplexF64[1, 0]

    # Non-finite operator output: the column stops and is unsolved (no NaN reported as converged).
    X, s = _hmat_batched_gmres(V -> fill(ComplexF64(NaN), size(V)), identity, R[:, 1:2]; rtol=1e-8, maxiter=50)
    @test all(!st.solved for st in s)
    @test all(st.iterations <= 50 for st in s)
end
