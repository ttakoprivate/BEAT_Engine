# Block low-rank (BLR) LU of the bordered preconditioner's border block Z (issue #47, prototype).
#
# Z (|S2| x |S2|, dense today: 4.36 GB on h245, 17.9 GB on h170) is reordered by a cluster tree of the
# S2 dofs' positions and cut into tiles of about `tile` dofs (the tree's leaves merged in order). Diagonal
# tiles stay dense; an off-diagonal tile is stored as U*V' when that is smaller at tolerance `tol`
# (relative to ||Z||_F). The LU is right-looking over tiles: partial pivoting inside each diagonal tile,
# low-rank panels, and Schur updates that are recompressed after each step. Pivoting does not cross tiles,
# so the factor is an approximation even at tol -> 0 only where a diagonal tile is ill-conditioned; the
# probe below measures how well it solves against the dense LU.
using LinearAlgebra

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

# Truncated low-rank form of a dense block, or nothing when it does not pay off.
function _blr_compress(A::AbstractMatrix, abstol::Float64)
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
    root = hcluster(X, idx, max(8, tile ÷ 4))
    leaves = Vector{Int}[]
    walk(c) = isempty(c.kids) ? push!(leaves, c.idx) : foreach(walk, c.kids)
    walk(root)
    perm = Int[]; ranges = UnitRange{Int}[]; start = 1
    cur = 0
    for l in leaves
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
        equilibrate::Bool=false)
    T = length(ranges); m = size(Z, 1)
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
    scale = sqrt(scale); abstol = tol * scale
    tiles = Matrix{BLRTile}(undef, T, T)
    for j in 1:T, i in 1:T
        ri = perm[ranges[i]]; cj = perm[ranges[j]]
        A = Matrix{ComplexF64}(Z[ri, cj]) .* rs[ri] .* transpose(cs[cj])
        if i == j
            tiles[i, j] = BLRTile(A)
        else
            c = _blr_compress(A, abstol)
            tiles[i, j] = isnothing(c) ? BLRTile(A) : BLRTile(nothing, c[1], c[2])
        end
    end
    piv = Vector{Vector{Int}}(undef, T)
    for k in 1:T
        F = lu!(tiles[k, k].dense; check=false)
        piv[k] = F.p
        Lkk = UnitLowerTriangular(F.factors); Ukk = UpperTriangular(F.factors)
        # Row panel: U_kj = L_kk \ P_k A_kj
        for j in k+1:T
            t = tiles[k, j]
            if isnothing(t.dense)
                t.U = Lkk \ t.U[F.p, :]
            else
                t.dense = Lkk \ t.dense[F.p, :]
            end
        end
        # Column panel: L_ik = A_ik / U_kk
        for i in k+1:T
            t = tiles[i, k]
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
                        t.dense = nothing; t.U = c[1]; t.V = c[2]
                    end
                else
                    t.U, t.V = _blr_recompress(hcat(t.U, -W), hcat(t.V, V2), abstol)
                    if length(t.U) + length(t.V) >= size(t.U, 1) * size(t.V, 1)
                        t.dense = t.U * t.V'; t.U = zeros(ComplexF64, 0, 0); t.V = zeros(ComplexF64, 0, 0)
                    end
                end
            else
                isnothing(V2) ? (t.dense .-= W) : (t.dense .-= W * V2')
            end
        end
    end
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
