# Block low-rank (BLR) LU of the bordered preconditioner's border block Z (issue #47, prototype).
#
# Z (|S2| x |S2|, dense today: 4.36 GB on h245, 17.9 GB on h170) is reordered by a cluster tree of the
# S2 dofs' positions and cut into tiles of about `tile` dofs (the tree's leaves merged in order). Diagonal
# tiles stay dense; an off-diagonal tile is stored as U*V' when that is smaller at tolerance `tol`
# (relative to ||Z||_F). The LU is right-looking over tiles: partial pivoting inside each diagonal tile,
# low-rank panels, and Schur updates that are recompressed after each step. Pivoting does not cross tiles,
# so the factor is an approximation even at tol -> 0 only where a diagonal tile is ill-conditioned; the
# probe below measures how well it solves against the dense LU.
using LinearAlgebra, SparseArrays

mutable struct BLRTile
    dense::Union{Nothing,Matrix{ComplexF64}}
    U::Matrix{ComplexF64}
    V::Matrix{ComplexF64}        # tile = U * V' when dense === nothing
end
BLRTile(D::Matrix{ComplexF64}) = BLRTile(D, zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0))
tile_entries(t::BLRTile) = isnothing(t.dense) ? length(t.U) + length(t.V) : length(t.dense)
tile_matrix(t::BLRTile) = isnothing(t.dense) ? t.U * t.V' : t.dense

struct BLRLU
    perm::Vector{Int}                  # Z[perm, perm] is the tiled matrix
    ranges::Vector{UnitRange{Int}}     # tile ranges in the permuted order
    tiles::Matrix{BLRTile}             # after factorization: L (strictly lower, unit diag), U (upper)
    piv::Vector{Vector{Int}}           # pivots of the diagonal tiles (local)
    tol::Float64
    scale::Float64
    rs::Vector{Float64}                # row scaling (equilibration), Z_eq = diag(rs) Z diag(cs)
    cs::Vector{Float64}
end

# A diagonal tile whose local LU is singular or not finite. Pivoting does not cross tiles, so an invertible Z
# can still have such a tile (e.g. a needed pivot in the neighbouring tile); the build stops here instead of
# returning a factor that fails only when applied (#53, ChatGPT review on 18a214e).
struct BLRPivotError <: Exception
    tile::Int                      # tile number in the factorization order
    range::UnitRange{Int}          # its dofs in the permuted (tiled) order
    dofs::Tuple{Int,Int}           # smallest and largest original index among them
    info::Int                      # LAPACK info (> 0: zero pivot at that local column), 0 when only non-finite
end
Base.showerror(io::IO, e::BLRPivotError) = print(io, "BLR border: diagonal tile ", e.tile, " (permuted dofs ",
    e.range, ", original indices ", e.dofs[1], "..", e.dofs[2], ") has a ",
    e.info > 0 ? "zero pivot at local column $(e.info)" : "non-finite LU",
    "; pivoting does not cross tiles. Use the dense border (BLAB_HMAT_BORDER_FORMAT=dense) for this model.")

# Process-wide BLAS thread count while BLR builds run (#53, ChatGPT review on 64185db). The first build to
# enter records the caller's setting, every active build keeps BLAS single-threaded outside its diagonal
# LU, and the last one to leave restores the recorded value, also when a build throws. A diagonal LU gets
# the recorded thread count only while its build is the only active one.
const _BLR_BLAS_LOCK = ReentrantLock()
const _BLR_BLAS_USERS = Ref(0)
const _BLR_BLAS_SAVED = Ref(1)
function _blr_blas_enter()
    lock(_BLR_BLAS_LOCK) do
        _BLR_BLAS_USERS[] == 0 && (_BLR_BLAS_SAVED[] = BLAS.get_num_threads())
        _BLR_BLAS_USERS[] += 1
        Threads.nthreads() > 1 && BLAS.set_num_threads(1)
    end
    return nothing
end
function _blr_blas_leave()
    lock(_BLR_BLAS_LOCK) do
        _BLR_BLAS_USERS[] -= 1
        _BLR_BLAS_USERS[] == 0 && Threads.nthreads() > 1 && BLAS.set_num_threads(_BLR_BLAS_SAVED[])
    end
    return nothing
end
function _blr_blas_critical(f)
    Threads.nthreads() > 1 || return f()
    lock(_BLR_BLAS_LOCK) do
        _BLR_BLAS_USERS[] == 1 && BLAS.set_num_threads(_BLR_BLAS_SAVED[])
    end
    try
        return f()
    finally
        lock(_BLR_BLAS_LOCK) do
            _BLR_BLAS_USERS[] >= 1 && BLAS.set_num_threads(1)
        end
    end
end

# Truncated low-rank form of a dense block, or nothing when it does not pay off. Adaptive randomized range
# finder (cost O(p q r) instead of a full SVD's O(p q min(p,q))): the sketch width doubles until the rank
# found stays below it and a posterior estimate of ||A - Q Q' A|| (8 probe vectors) is below `abstol`.
# Rank 0 passes the same posterior check (the sketch can miss a singular value just above `abstol`); when
# no sketch width below kmax passes, the tile stays dense. Tiles too small for the first sketch width
# (32 + 8 >= kmax, e.g. square tiles up to 81) take the direct SVD.
function _blr_compress(A::AbstractMatrix, abstol::Float64)
    p, q = size(A)
    kmax = floor(Int, p * q / (p + q))            # at rank >= kmax the dense tile is smaller
    (min(p, q) <= 64 || 32 + 8 >= kmax) && return _blr_compress_svd(A, abstol)
    w = 32
    while w + 8 < kmax
        Q = Matrix(qr(A * randn(ComplexF64, q, w + 8)).Q)
        Bm = Q' * A
        F = svd(Bm)
        k = count(>(abstol), F.S)
        if k < w
            G = randn(ComplexF64, q, 8)
            E = A * G - Q * (Bm * G)
            est = maximum(norm(view(E, :, j)) for j in 1:8) * 10 / sqrt(2 / pi)  # ≈ 10x safety on ||E||_2
            if est <= abstol * max(1.0, sqrt(q) / 8)
                k * (p + q) >= p * q && return nothing
                return (Q * (F.U[:, 1:k] .* F.S[1:k]'), Matrix(F.V[:, 1:k]))
            end
        end
        w *= 2
    end
    return nothing
end

function _blr_compress_svd(A::AbstractMatrix, abstol::Float64)
    p, q = size(A)
    F = svd(A)
    k = count(>(abstol), F.S)
    k * (p + q) >= p * q && return nothing
    return (F.U[:, 1:k] .* F.S[1:k]', Matrix(F.V[:, 1:k]))
end

function _blr_recompress(U, V, abstol)
    size(U, 2) == 0 && return U, V
    QU, RU = qr(U); QV, RV = qr(V)
    F = svd(RU * RV')
    k = count(>(abstol), F.S)
    return Matrix(QU) * (F.U[:, 1:k] .* F.S[1:k]'), Matrix(QV) * F.V[:, 1:k]
end

# Tile ranges: leaves of a cluster tree over the positions, merged in tree order up to `tile` dofs.
function blr_ordering(X::AbstractMatrix, idx::Vector{Int}, tile::Int)
    leafmax = max(8, tile ÷ 4)
    # Promised panel bound: leaves are merged until a range reaches `tile`, so a range started below `tile`
    # grows by at most one normal leaf (<= leafmax dofs): maxw = tile + leafmax - 1. An unsplittable leaf
    # of coincident positions may hold up to `tile` dofs; before appending any leaf that would push the
    # open range past maxw, the open range is closed first (#53, ChatGPT: 15 + 16 coincident -> 31 > 23).
    maxw = tile + leafmax - 1
    root = hcluster(X, idx, leafmax)
    leaves = Vector{Int}[]
    walk(c) = isempty(c.kids) ? push!(leaves, c.idx) : foreach(walk, c.kids)
    walk(root)
    perm = Int[]; ranges = UnitRange{Int}[]; start = 1
    cur = 0
    for l in leaves
        if length(l) > tile
            # A leaf the tree cannot split (coincident positions, e.g. dofs without coordinates that all get
            # the same substitute point): close the open range, then cut the leaf in index order into ranges
            # of `tile` dofs, so no panel and no dense diagonal tile grows past the configured width (#53).
            cur > 0 && (push!(ranges, start:length(perm)); start = length(perm) + 1; cur = 0)
            for c in Iterators.partition(l, tile)
                append!(perm, c)
                if length(c) == tile
                    push!(ranges, start:length(perm)); start = length(perm) + 1
                else
                    cur = length(c)
                end
            end
            continue
        end
        cur > 0 && cur + length(l) > maxw && (push!(ranges, start:length(perm)); start = length(perm) + 1; cur = 0)
        append!(perm, l); cur += length(l)
        if cur >= tile
            push!(ranges, start:length(perm)); start = length(perm) + 1; cur = 0
        end
    end
    start <= length(perm) && push!(ranges, start:length(perm))
    return perm, ranges
end

"""
    blr_lu(Z, perm, ranges; tol) -> BLRLU

Tile Z[perm, perm] by `ranges`, compress off-diagonal tiles at `tol * ||Z||_F` and factor. Reads Z only.
"""
function blr_lu(Z::AbstractMatrix, perm::Vector{Int}, ranges::Vector{UnitRange{Int}}; tol::Float64=1e-8,
        equilibrate::Bool=false, X::Union{Nothing,AbstractMatrix}=nothing, eta::Float64=1.0)
    m = size(Z, 1)
    # Optional row/column equilibration (max-norm): pivoting stays inside diagonal tiles, so rows of very
    # different scale in one tile can make the tile LU unstable; scaling first is cheap and exact.
    rs = ones(m); cs = ones(m)
    if equilibrate
        for i in 1:m
            mx = maximum(abs, @view Z[i, :]); rs[i] = mx > 0 ? 1 / mx : 1.0
        end
        for j in 1:m
            mx = 0.0
            for i in 1:m
                mx = max(mx, rs[i] * abs(Z[i, j]))
            end
            cs[j] = mx > 0 ? 1 / mx : 1.0
        end
    end
    scale = 0.0
    for j in 1:m, i in 1:m
        scale += abs2(rs[i] * Z[i, j] * cs[j])
    end
    return blr_lu_panels((cols, _) -> Matrix{ComplexF64}(Z[:, cols]), m, perm, ranges, rs, cs, sqrt(scale);
        tol=tol, X=X, eta=eta)
end

"""
    blr_lu_panels(panel, m, perm, ranges, rs, cs, scale; tol, X, eta) -> BLRLU

BLR LU of an m x m matrix that is only available by column panels: `panel(cols)` returns the dense columns
`cols` (all m rows). Tiles are cut from one tile column's panel at a time, scaled by `rs`/`cs` and
compressed at `tol * scale` (`scale` ~ ||diag(rs) Z diag(cs)||_F); the full matrix is never held.
"""
function blr_lu_panels(panel, m::Int, perm::Vector{Int}, ranges::Vector{UnitRange{Int}}, rs::Vector{Float64},
        cs::Vector{Float64}, scale::Float64; tol::Float64=1e-8, X::Union{Nothing,AbstractMatrix}=nothing,
        eta::Float64=1.0, timings::Union{Nothing,Dict{String,Float64}}=nothing, batch::Int=1)
    _blr_blas_enter()
    try
        return _blr_lu_panels(panel, m, perm, ranges, rs, cs, scale, tol, X, eta, timings, batch)
    finally
        _blr_blas_leave()
    end
end

function _blr_lu_panels(panel, m, perm, ranges, rs, cs, scale, tol, X, eta, timings, batch)
    t_tiles = time()
    T = length(ranges)
    abstol = tol * scale
    tiles = Matrix{BLRTile}(undef, T, T)
    boxes = isnothing(X) ? nothing : [(vec(minimum(X[:, perm[r]]; dims=2)), vec(maximum(X[:, perm[r]]; dims=2)))
                                      for r in ranges]
    # With positions X, near tile pairs (min diam > eta * dist of their bounding boxes) stay dense: their
    # compression rarely pays off and the failed sketches cost most of the compression time.
    near(i, j) = !isnothing(boxes) && begin
        (la, ha), (lb, hb) = boxes[i], boxes[j]
        d = sqrt(sum(max.(0.0, max.(la .- hb, lb .- ha)) .^ 2))
        min(norm(ha - la), norm(hb - lb)) > eta * d
    end
    # Tile columns in batches of `batch` (issue #47): their panels are formed in parallel (`panel(cols, slot)`,
    # slot = 1..batch, so each slot can use its own solver workspace), then all their tiles are compressed
    # in parallel. Peak extra memory: `batch` panels of m x tile. BLAS is single-threaded (_blr_blas_enter).
    for j0 in 1:batch:T
        js = j0:min(j0 + batch - 1, T)
        Ps = Vector{Matrix{ComplexF64}}(undef, length(js))
        Threads.@threads for q in eachindex(js)
            cols = perm[ranges[js[q]]]                   # m x |tile j|
            Ps[q] = applicable(panel, cols, q) ? panel(cols, q) : panel(cols)
        end
        Threads.@threads for iq in [(i, q) for q in eachindex(js) for i in 1:T]
            i, q = iq; j = js[q]
            ri = perm[ranges[i]]; cj = perm[ranges[j]]
            A = Ps[q][ri, :] .* rs[ri] .* transpose(cs[cj])
            if i == j || near(i, j)
                tiles[i, j] = BLRTile(A)
            else
                c = _blr_compress(A, abstol)
                tiles[i, j] = isnothing(c) ? BLRTile(A) : BLRTile(nothing, c[1], c[2])
            end
        end
        Ps = nothing
    end
    isnothing(timings) || (timings["tiles_s"] = time() - t_tiles)
    t_factor = time()
    # Low-rank updates are accumulated (U/V concatenated) and recompressed only when the accumulated rank
    # doubles or the tile enters a panel: fewer QR+SVD than recompressing after every Schur step.
    lastrank = [isnothing(tiles[i, j].dense) ? size(tiles[i, j].U, 2) : 0 for i in 1:T, j in 1:T]
    settle!(t, i, j) = if isnothing(t.dense) && size(t.U, 2) > lastrank[i, j]
        t.U, t.V = _blr_recompress(t.U, t.V, abstol); lastrank[i, j] = size(t.U, 2)
        if length(t.U) + length(t.V) >= size(t.U, 1) * size(t.V, 1)
            t.dense = t.U * t.V'; t.U = zeros(ComplexF64, 0, 0); t.V = zeros(ComplexF64, 0, 0)
        end
    end
    piv = Vector{Vector{Int}}(undef, T)
    for k in 1:T
        # The diagonal LU is on the critical path: all BLAS threads for it (when no other build runs); the
        # tile loops around it run on Julia threads with single-threaded BLAS (no oversubscription).
        F = _blr_blas_critical(() -> lu!(tiles[k, k].dense; check=false))
        if F.info > 0 || !all(isfinite, F.factors)
            r = ranges[k]
            throw(BLRPivotError(k, r, extrema(view(perm, r)), max(F.info, 0)))
        end
        piv[k] = F.p
        Lkk = UnitLowerTriangular(F.factors); Ukk = UpperTriangular(F.factors)
        # Row panel: U_kj = L_kk \ P_k A_kj
        Threads.@threads for j in k+1:T
            t = tiles[k, j]; settle!(t, k, j)
            if isnothing(t.dense)
                t.U = Lkk \ t.U[F.p, :]
            else
                t.dense = Lkk \ t.dense[F.p, :]
            end
        end
        # Column panel: L_ik = A_ik / U_kk
        Threads.@threads for i in k+1:T
            t = tiles[i, k]; settle!(t, i, k)
            if isnothing(t.dense)
                t.V = (t.V' / Ukk)'
                t.V = Matrix(t.V)
            else
                t.dense = t.dense / Ukk
            end
        end
        # Schur updates A_ij -= L_ik U_kj
        Threads.@threads for ij in [(i, j) for i in k+1:T for j in k+1:T]
            i, j = ij
            L = tiles[i, k]; Uk = tiles[k, j]; t = tiles[i, j]
            if isnothing(L.dense) && isnothing(Uk.dense)
                # (L.U L.V')(Uk.U Uk.V') = L.U (L.V' Uk.U) Uk.V'
                W = L.U * (L.V' * Uk.U); V2 = Uk.V
            elseif isnothing(L.dense)
                W = L.U; V2 = Matrix((L.V' * tile_matrix(Uk))')
            elseif isnothing(Uk.dense)
                W = L.dense * Uk.U; V2 = Uk.V
            else
                W = L.dense * Uk.dense; V2 = nothing
            end
            if isnothing(t.dense)
                if isnothing(V2)
                    t.dense = t.U * t.V' - W
                    c = i == j ? nothing : _blr_compress(t.dense, abstol)
                    if !isnothing(c)
                        t.dense = nothing; t.U = c[1]; t.V = c[2]; lastrank[i, j] = size(t.U, 2)
                    end
                else
                    t.U = hcat(t.U, -W); t.V = hcat(t.V, V2)
                    if size(t.U, 2) > max(2 * lastrank[i, j], 32)
                        t.U, t.V = _blr_recompress(t.U, t.V, abstol); lastrank[i, j] = size(t.U, 2)
                    end
                    if length(t.U) + length(t.V) >= size(t.U, 1) * size(t.V, 1)
                        t.dense = t.U * t.V'; t.U = zeros(ComplexF64, 0, 0); t.V = zeros(ComplexF64, 0, 0)
                    end
                end
            else
                isnothing(V2) ? (t.dense .-= W) : (t.dense .-= W * V2')
            end
        end
    end
    isnothing(timings) || (timings["factor_s"] = time() - t_factor)
    return BLRLU(perm, ranges, tiles, piv, tol, scale, rs, cs)
end

blr_entries(F::BLRLU) = sum(tile_entries, F.tiles)

_tile_mul(t::BLRTile, x) = isnothing(t.dense) ? t.U * (t.V' * x) : t.dense * x

function LinearAlgebra.ldiv!(F::BLRLU, B::AbstractVecOrMat)
    T = length(F.ranges)
    Y = (F.rs .* B)[F.perm, :]
    for k in 1:T                                  # forward: L y = P b
        rk = F.ranges[k]
        Y[rk, :] = Y[rk, :][F.piv[k], :]
        Y[rk, :] = UnitLowerTriangular(F.tiles[k, k].dense) \ Y[rk, :]
        for i in k+1:T
            Y[F.ranges[i], :] .-= _tile_mul(F.tiles[i, k], Y[rk, :])
        end
    end
    for k in T:-1:1                               # backward: U x = y
        rk = F.ranges[k]
        for j in k+1:T
            Y[rk, :] .-= _tile_mul(F.tiles[k, j], Y[F.ranges[j], :])
        end
        Y[rk, :] = UpperTriangular(F.tiles[k, k].dense) \ Y[rk, :]
    end
    B[F.perm, :] = Y
    B .*= F.cs
    return B
end
Base.:\(F::BLRLU, B::AbstractVecOrMat) = ldiv!(F, Matrix{ComplexF64}(B isa AbstractVector ? reshape(B, :, 1) : B)) |>
    (X -> B isa AbstractVector ? vec(X) : X)

# ---- The border block Z of the bordered preconditioner in BLR form (issue #47) ----------------------------
# Z = P_SS - P_SB An⁻¹ P_BS is formed one tile column at a time and compressed on the fly; the dense Z never
# exists. `\` applies the BLR factor with `refine` steps of iterative refinement against the exact Z
# (Z x = P_SS x - P_SB (An \ (P_BS x)), all sparse), so the preconditioner stays close to the dense one.
struct BorderBLR
    F::BLRLU
    PSS::Any
    PSB::Any
    PBS::Any
    fa::Any
    refine::Int
end
Base.eltype(::BorderBLR) = ComplexF64
# Dense copy of a sparse product that keeps its shape: a vector stays a vector (single right-hand side,
# `P \\ b`), a matrix a matrix (the batched GMRES); `Matrix(::Vector)` has no method (#53 review).
_border_dense(Y::AbstractVector) = Vector{ComplexF64}(Y)
_border_dense(Y::AbstractMatrix) = Matrix{ComplexF64}(Y)
_border_zmul(Bz::BorderBLR, X) = Bz.PSS * X - Bz.PSB * (Bz.fa \ _border_dense(Bz.PBS * X))
function Base.:\(Bz::BorderBLR, X::AbstractVecOrMat)
    x = Bz.F \ X
    for _ in 1:Bz.refine
        r = X - _border_zmul(Bz, x)
        x = x + Bz.F \ r
    end
    return x
end

"""
    border_blr(PSS, PSB, PBS, fa, X; tile=1024, tol=1e-8, eta=Inf, refine=1, probes=16) -> BorderBLR

BLR factor of the border block Z from its parts. Row and column scaling come from `probes` random
products with Z and Zᵀ (2-norm estimates; the max-norm equilibration would need all of Z), `X` holds the
positions of the S2 dofs in S2 order (columns of NaN-free coordinates), `eta` the near-tile rule.
"""
function border_blr(PSS, PSB, PBS, fa, X::AbstractMatrix; tile::Int=1024, tol::Float64=1e-8, eta::Float64=Inf,
        refine::Int=1, probes::Int=16)
    m = size(PSS, 1)
    zmul(Y) = PSS * Y - PSB * (fa \ Matrix(PBS * Y))
    ztmul(Y) = transpose(PSS) * Y - transpose(PBS) * (transpose(fa) \ Matrix(transpose(PSB) * Y))
    tm = Dict{String,Float64}()
    t0 = time()
    G = randn(ComplexF64, m, probes)
    rn = vec(sqrt.(sum(abs2, zmul(G); dims=2) ./ probes))
    rs = [x > 0 ? 1 / x : 1.0 for x in rn]
    cn = vec(sqrt.(sum(abs2, ztmul(rs .* randn(ComplexF64, m, probes)); dims=2) ./ probes))
    cs = [x > 0 ? 1 / x : 1.0 for x in cn]
    scale = norm(rs .* zmul(cs .* G)) / sqrt(probes)
    tm["scaling_s"] = time() - t0
    perm, ranges = blr_ordering(X, collect(1:m), tile)
    # Panels in parallel: one solver object per slot, sharing the numeric factor but with its own workspace
    # (UMFPACK's `copy`), since a factor's solves are serialised by its lock. BLAS single-threaded meanwhile.
    # BLAB_HMAT_BORDER_BLR_BATCH (default 1): panels formed at once. Each costs a dense near-solve RHS of
    # n x tile, so memory rises by about batch x n x tile x 16 bytes; measure before raising the default.
    batch = max(1, min(something(tryparse(Int, get(ENV, "BLAB_HMAT_BORDER_BLR_BATCH", "1")), 1),
                       Threads.nthreads(), length(ranges)))
    fas = fa isa SparseArrays.UMFPACK.UmfpackLU ? [q == 1 ? fa : copy(fa) for q in 1:batch] : fill(fa, batch)
    batch = fa isa SparseArrays.UMFPACK.UmfpackLU ? batch : 1
    tpanel = Threads.Atomic{Float64}(0.0)
    panel(cols, q) = (t1 = time(); P = Matrix{ComplexF64}(PSS[:, cols]) - PSB * (fas[q] \ Matrix(PBS[:, cols]));
                      Threads.atomic_add!(tpanel, time() - t1); P)
    F = blr_lu_panels(panel, m, perm, ranges, rs, cs, scale; tol=tol, X=X, eta=eta, timings=tm, batch=batch)
    tm["panels_thread_s"] = tpanel[]; tm["panel_batch"] = batch
    tm["compress_and_panels_s"] = tm["tiles_s"]
    return BorderBLR(F, PSS, PSB, PBS, fa, refine), tm
end
