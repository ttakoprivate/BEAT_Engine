# ⚠️ WORK IN PROGRESS (roadmap step 6, part 2): H-matrix BEM solver for the engine hook
# `build_condensed_coupled_system(...; bem_solver=hmatrix_bem_solver())`.
#
# The hook (src/BeatEngineCoupledCondensed.jl) never assembles the dense Burton-Miller blocks; it
# hands this solver the sparse system `rest` without the BEM operator entries. Here the BEM rows are
# applied as H(A) x_B + H(C) (bem_flux x_q + bem_motion_flux x_mech) and the coupled system is solved
# with GMRES and the bordered near-field preconditioner of `BeatEngineFmm.FmmCoupledSolve`
# (exact near blocks). Same code as the offline prototype `tests/hmat_coupled_proto.jl`, wired into
# the hook contract. Not reachable from the engine's normal solve paths and from Boundary Lab.
#
# Load order (like the prototype): BeatEngineCore, BeatEngineCoupled(+Condensed), BeatEngineFmm
# (needs FMM3D, Krylov, LinearMaps; KernelAbstractions and Adapt for hmat_ka.jl), then this file.
using LinearAlgebra, SparseArrays, StaticArrays, Printf, Krylov, LinearMaps
isdefined(@__MODULE__, :BC) || (const BC = BeatEngineCore)  # alias used by hmat_fast.jl
isdefined(@__MODULE__, :HMat) || include(joinpath(@__DIR__, "hmat_core.jl"))
isdefined(@__MODULE__, :FastOracle) || include(joinpath(@__DIR__, "hmat_fast.jl"))
isdefined(@__MODULE__, :KAGeom) || include(joinpath(@__DIR__, "hmat_ka.jl"))
isdefined(@__MODULE__, :hbuild_c_gpu) || include(joinpath(@__DIR__, "hmat_c.jl"))


# ---- Per-phase memory log (issue #47) ------------------------------------------------------------
# `BLAB_HMAT_MEMLOG=1` records the process footprint at fixed phases of the build and the solves into
# `HMAT_MEMLOG` (and one line per phase on stderr); `hmatrix_external_bem_solver` hands the records out
# with the per-frequency diagnostics (`memlog`). `BLAB_HMAT_MEMLOG_GC=1` (diagnostic variant) runs a full
# GC before each record, so live data and garbage not yet collected can be told apart; leave it off for
# the ordinary peak. Fields (MB): footprint = macOS phys_footprint (what Activity Monitor and the
# benchmark worker's sampling see; Linux: VmRSS), rss = resident size, julia_live = Base.gc_live_bytes()
# (Julia heap only: UMFPACK factors, BLAS and Metal buffers are outside it), maxrss = Sys.maxrss().
# Phase extras give the sizes that decide the big blocks (n, |B|, |S2|, flux columns, basis vectors).
const HMAT_MEMLOG = NamedTuple[]
hmat_memlog_enabled() = get(ENV, "BLAB_HMAT_MEMLOG", "0") in ("1", "true", "yes")

function _hmat_footprint_bytes()
    if Sys.isapple()
        # rusage_info_v4 as in benchmark_worker.PeakMemory: 16-byte uuid (buf[1:2]), then UInt64 fields;
        # resident_size and phys_footprint are fields 7 and 8 (0-based) after the uuid.
        buf = zeros(UInt64, 64)
        rc = ccall(:proc_pid_rusage, Cint, (Cint, Cint, Ptr{UInt64}), getpid(), 4, buf)
        rc == 0 && return (footprint=buf[2 + 8], rss=buf[2 + 7])
    elseif Sys.islinux()
        rss = UInt64(0)
        for line in eachline("/proc/self/status")
            startswith(line, "VmRSS:") && (rss = parse(UInt64, split(line)[2]) * 1024)
        end
        return (footprint=rss, rss=rss)
    end
    return (footprint=UInt64(0), rss=UInt64(0))
end

# GPU package of a solver instance's device (`metal`, `cuda`, `cuda64`), given the loaded Metal / CUDA
# modules (`nothing` if not loaded); `nothing` for "cpu", whatever is loaded (#52 review).
function _hmat_instance_pkg(device::AbstractString, metal, cuda)
    device == "metal" && return metal
    device in ("cuda", "cuda64") && return cuda
    return nothing
end

# Device memory the driver holds for this process, for the device of the solver instance only (never the
# package loaded with this file: a CPU instance reports nothing even when CUDA.jl or Metal.jl is loaded,
# #52 review). Metal: MTLDevice.currentAllocatedSize (it counts freed buffers a pool keeps); CUDA: used
# device memory. Returns `(bytes, status)`: status "ok", "not_applicable" (CPU instance, bytes 0),
# "unavailable" (the device's package is not loaded, bytes 0) or "failed: <error>" (the query threw,
# bytes 0). `metal`/`cuda` are injectable for host tests; the modules are resolved when called.
function _hmat_device_allocated_bytes(device::AbstractString; metal=_HMAT_METAL, cuda=_HMAT_CUDA)
    device in ("metal", "cuda", "cuda64") || return (UInt64(0), "not_applicable")
    pkg = _hmat_instance_pkg(device, metal, cuda)
    isnothing(pkg) && return (UInt64(0), "unavailable")
    try
        bytes = device == "metal" ? Base.invokelatest(getfield(pkg, :device)).currentAllocatedSize :
                                    Base.invokelatest(getfield(pkg, :used_memory))
        return (UInt64(bytes), "ok")
    catch err
        return (UInt64(0), "failed: " * first(sprint(showerror, err), 200))
    end
end

"""
    hmat_release_memory!(phase; device, metal=_HMAT_METAL, cuda=_HMAT_CUDA)

Return the garbage of a build phase now instead of at some later collection: a full GC (it also runs
the finalizers of dead device arrays and UMFPACK factors, whose memory Julia's heap does not count, so
its own heuristics would wait too long) and, only when this solver instance builds on that GPU
(`device` = `"metal"`, `"cuda"` or `"cuda64"`), a wait for the device queue before the GC and the driver
pool's reclaim after it. A `device="cpu"` instance never touches a device, also when Metal.jl or CUDA.jl
was loaded for another instance (#52). Switch off with `BLAB_HMAT_RELEASE=0`; it moves memory only,
never a result. Returns `true` if the GC ran (`false` with the switch off).

The record `released_after_<phase>` (log on) states what ran: `sync` and `pool_reclaim` are "done",
"not_applicable" (CPU instance, or the device's package not loaded), "not_supported" (the package has
no `synchronize` / `reclaim`) or "failed: <error>" (a driver error); `release_ok` is `false` when either
failed, so a phase whose queue wait failed is never read as "queue drained" (#52 review). A failure
is also reported as a warning; the GC still runs and the solve goes on (the release moves memory only).
"""
function hmat_release_memory!(phase::AbstractString; device::AbstractString, metal=_HMAT_METAL, cuda=_HMAT_CUDA)
    hmat_release_enabled() || return false
    pkg = _hmat_instance_pkg(device, metal, cuda)
    # Finish this instance's device queue first: pending command buffers keep the host arrays of their
    # kernel arguments rooted, so a GC before the queue drains cannot free them (issue #47).
    sync = _hmat_device_call(pkg, :synchronize)
    GC.gc(true)
    GC.gc(true)                              # finalizers released by the first pass free their memory
    pool_reclaim = isempty(_hmat_pools_to_reclaim(device, metal, cuda)) ?
        (isnothing(pkg) ? "not_applicable" : "not_supported") : _hmat_device_call(pkg, :reclaim)
    release_ok = !startswith(sync, "failed") && !startswith(pool_reclaim, "failed")
    release_ok || @warn "H-matrix memory release after $phase on $device: sync $sync, pool reclaim $pool_reclaim"
    hmat_memlog("released_after_" * phase; device=device, metal=metal, cuda=cuda, sync=sync,
                pool_reclaim=pool_reclaim, release_ok=release_ok)
    return true
end
# One call of a device package function for the release: "done", "not_applicable" (no package),
# "not_supported" (the package has no such function) or "failed: <error>".
function _hmat_device_call(pkg, name::Symbol)
    isnothing(pkg) && return "not_applicable"
    isdefined(pkg, name) || return "not_supported"
    try
        Base.invokelatest(getfield(pkg, name))
        return "done"
    catch err
        return "failed: " * first(sprint(showerror, err), 200)
    end
end
# The device pools a solver instance on `device` may reclaim, given the loaded Metal / CUDA modules
# (`nothing` if not loaded): at most the one it builds on, none for "cpu".
function _hmat_pools_to_reclaim(device::AbstractString, metal, cuda)
    device == "metal" && !isnothing(metal) && isdefined(metal, :reclaim) && return (metal,)
    device in ("cuda", "cuda64") && !isnothing(cuda) && return (cuda,)
    return ()
end
hmat_release_enabled() = !(get(ENV, "BLAB_HMAT_RELEASE", "1") in ("0", "false", "no"))

"""
    hmat_border_type()

Precision of the bordered preconditioner's dense |S2| x |S2| block Z (`BLAB_HMAT_BORDER_PRECISION`:
`float64`, the default, or `float32`). Z is only the preconditioner: GMRES still works on the exact
operator to `rtol`, so float32 can cost iterations, not accuracy; it halves the largest dense block.
Measured on a real 20 kHz model (h245, |S2| = 16 506, issue #47): with float32 GMRES does not converge
(scaled residuals > 1 after 300 iterations, the solve stops with FmmNotConvergedError); Z is too
ill-conditioned for a ComplexF32 LU there. Experimental, keep float64.
"""
function hmat_border_type()
    v = lowercase(get(ENV, "BLAB_HMAT_BORDER_PRECISION", "float64"))
    v in ("float64", "f64") && return ComplexF64
    v in ("float32", "f32") && return ComplexF32
    error("BLAB_HMAT_BORDER_PRECISION must be float64 or float32 (got $(repr(v))).")
end

# `device`: the solver instance's device; its counters only (see `_hmat_device_allocated_bytes`).
# Every call site passes it (the hook binds it in `mlog`); `metal`/`cuda` are injectable for host tests.
function hmat_memlog(phase::AbstractString; device::AbstractString="cpu", metal=_HMAT_METAL, cuda=_HMAT_CUDA,
                     extra...)
    hmat_memlog_enabled() || return nothing
    get(ENV, "BLAB_HMAT_MEMLOG_GC", "0") in ("1", "true", "yes") && GC.gc(true)
    m = _hmat_footprint_bytes()
    mb(x) = round(Float64(x) / 2^20; digits=1)
    dev_bytes, dev_status = _hmat_device_allocated_bytes(device; metal=metal, cuda=cuda)
    rec = (; phase=String(phase), t=time(), footprint_mb=mb(m.footprint), rss_mb=mb(m.rss),
           julia_live_mb=mb(Base.gc_live_bytes()), maxrss_mb=mb(Sys.maxrss()),
           device_allocated_mb=mb(dev_bytes), device_status=dev_status, extra...)
    push!(HMAT_MEMLOG, rec)
    # BLAB_HMAT_MEMLOG_FILE: every record also as one JSON-ish line in that file (warm-up included).
    file = get(ENV, "BLAB_HMAT_MEMLOG_FILE", "")
    isempty(file) || open(io -> println(io, "[hmat-mem] ", phase, " footprint=", rec.footprint_mb, "MB rss=",
        rec.rss_mb, "MB julia_live=", rec.julia_live_mb, "MB device=", rec.device_allocated_mb, "MB ",
        isempty(extra) ? "" : string(NamedTuple(extra))), file, "a")
    println(stderr, "[hmat-mem] ", phase, " footprint=", rec.footprint_mb, "MB rss=", rec.rss_mb,
            "MB julia_live=", rec.julia_live_mb, "MB", isempty(extra) ? "" : " " * string(NamedTuple(extra)))
    return nothing
end

# Admissibility min(diam a, diam b) <= eta dist(a, b) against the cluster and all its symmetry images.
function _hmat_admissible(images, pad::Float64)
    return (a, b, eta) -> begin
        db = hdiam(b) + 2pad
        min(hdiam(a), db) <= eta * hdist(a, HCluster(b.idx, b.lo .- pad, b.hi .+ pad, HCluster[])) || return false
        for iv in images
            P = reduce(hcat, iv[b.idx])
            bb = HCluster(b.idx, vec(minimum(P, dims=2)) .- pad, vec(maximum(P, dims=2)) .+ pad, HCluster[])
            min(hdiam(a), db) <= eta * hdist(a, bb) || return false
        end
        true
    end
end

# Bytes of a CSC matrix: values, row indices and column pointers (`nothing` for other types).
_hmat_csc_bytes(A::SparseMatrixCSC{T,Ti}) where {T,Ti} =
    nnz(A) * (sizeof(T) + sizeof(Ti)) + (size(A, 2) + 1) * sizeof(Ti)
_hmat_csc_bytes(A) = A isa AbstractMatrix && isbitstype(eltype(A)) ? sizeof(eltype(A)) * length(A) : 0

# GB of the L and U factors of an UMFPACK LU (entries, row indices, column pointers), or `nothing`.
function _hmat_umfpack_gb(F)
    F isa SparseArrays.UMFPACK.UmfpackLU || return nothing
    try
        lnz, unz, nrow, ncol, _ = SparseArrays.UMFPACK.umf_lunz(F)
        T = eltype(F); Ti = Int
        return ((lnz + unz) * (sizeof(T) + sizeof(Ti)) + (nrow + ncol + 2) * sizeof(Ti)) / 1e9
    catch
        return nothing
    end
end

"""Coupled solve object for the hook: `size` and `\\` like `SplitGMRES` / `FmmCoupledSolve`."""
struct HMatCoupledSolve
    base::FmmCoupledSolve          # rest, ranges, flux maps, bordered near preconditioner, row scale
    HA::HMat{ComplexF64}           # H(A), P1 x P1
    HC::HMat{ComplexF64}           # H(-C) on the DP0 columns `colsdof` (BeatEngineFmm sign convention)
    colsdof::Vector{Int}
    stats::Vector{NamedTuple}
    build::NamedTuple              # build diagnostics (storage ratios, block counts, seconds)
    batch::Int                     # right-hand sides solved side by side (`_hmat_batched_gmres`)
end
Base.size(S::HMatCoupledSolve, d::Integer) = size(S.base, d)
Base.size(S::HMatCoupledSolve) = size(S.base)

function _hmat_coupled_mul(S::HMatCoupledSolve, x::AbstractVector)
    b = S.base
    y = b.rest * x
    data = isempty(b.Q) ? zeros(ComplexF64, size(b.flux, 1)) : b.flux * x[b.Q]
    isempty(b.M) || (data .+= b.motion_flux * x[b.M])
    y[b.B] .+= hmul(S.HA, x[b.B]) .- hmul(S.HC, data[S.colsdof])
    return y
end

# The same product for a matrix of vectors: the sparse parts and every H block act on all columns at
# once (one matrix-matrix product per block instead of one matrix-vector product per block and column).
function _hmat_coupled_mul(S::HMatCoupledSolve, X::AbstractMatrix)
    b = S.base
    Y = Matrix{ComplexF64}(b.rest * X)
    data = isempty(b.Q) ? zeros(ComplexF64, size(b.flux, 1), size(X, 2)) : b.flux * X[b.Q, :]
    isempty(b.M) || (data .+= b.motion_flux * X[b.M, :])
    Y[b.B, :] .+= _hmul_mat(S.HA, X[b.B, :]) .- _hmul_mat(S.HC, data[S.colsdof, :])
    return Y
end

"""
    _hmul_mat(H, X) -> H * X

H-matrix times a matrix. The blocks are split into one contiguous chunk per thread; each chunk adds
into its own result and the results are summed, so no two tasks write the same rows. Every buffer a
task uses (its result, the gathered block columns, the block product, the rank-k intermediate) is
allocated before the tasks start, so the tasks themselves do not allocate; BLAS runs single-threaded
while the tasks run (one BLAS call per task, no oversubscription) and its thread count is restored
afterwards. For a vector `hmul` (hmat_core.jl) is the reference; this agrees with it column by column
up to rounding.
"""
function _hmul_mat(H::HMat, X::AbstractMatrix)
    k = size(X, 2)
    nd = length(H.dense); nl = length(H.lr); total = nd + nl
    total == 0 && return zeros(ComplexF64, H.n, k)
    Xd = X isa Matrix{ComplexF64} ? X : Matrix{ComplexF64}(X)
    maxr = 0; maxc = 0; maxk = 0
    for b in H.dense; maxr = max(maxr, length(b.rows)); maxc = max(maxc, length(b.cols)); end
    for b in H.lr; maxr = max(maxr, length(b.rows)); maxc = max(maxc, length(b.cols)); maxk = max(maxk, size(b.U, 2)); end
    nt = max(1, min(Threads.nthreads(), cld(total, 64)))
    ranges = collect(Iterators.partition(1:total, cld(total, nt)))
    acc = [zeros(ComplexF64, H.n, k) for _ in ranges]
    xbuf = [Matrix{ComplexF64}(undef, maxc, k) for _ in ranges]
    ybuf = [Matrix{ComplexF64}(undef, maxr, k) for _ in ranges]
    tbuf = [Matrix{ComplexF64}(undef, max(maxk, 1), k) for _ in ranges]
    blas_threads = BLAS.get_num_threads()
    length(ranges) > 1 && BLAS.set_num_threads(1)
    try
        @sync for (t, r) in enumerate(ranges)
            Threads.@spawn _hmul_mat_chunk!(acc[t], xbuf[t], ybuf[t], tbuf[t], H, Xd, r, nd)
        end
    finally
        BLAS.set_num_threads(blas_threads)
    end
    out = acc[1]
    for t in 2:length(ranges); out .+= acc[t]; end
    return out
end

# One task of `_hmul_mat`: blocks `r` (dense first, then low-rank) into `acc`, with preallocated buffers.
function _hmul_mat_chunk!(acc, xbuf, ybuf, tbuf, H::HMat, X::Matrix{ComplexF64}, r, nd::Int)
    k = size(X, 2)
    for q in r
        blk = q <= nd ? H.dense[q] : H.lr[q - nd]
        rows = blk.rows; cols = blk.cols
        nr = length(rows); nc = length(cols)
        xb = view(xbuf, 1:nc, :); yb = view(ybuf, 1:nr, :)
        @inbounds for j in 1:k, p in 1:nc
            xb[p, j] = X[cols[p], j]
        end
        if q <= nd
            mul!(yb, blk.M, xb)
        else
            rk = size(blk.U, 2)
            tb = view(tbuf, 1:rk, :)
            mul!(tb, adjoint(blk.V), xb)
            mul!(yb, blk.U, tb)
        end
        @inbounds for j in 1:k, p in 1:nr
            acc[rows[p], j] += yb[p, j]
        end
    end
    return nothing
end

# Bordered near-field preconditioner (BeatEngineFmm.FmmBorderedPreconditioner) applied to a matrix of
# vectors: the same three solves as its vector `\`, each with all columns in one call.
function _hmat_precond_ldiv(P, R::AbstractMatrix)
    rB = R[P.B, :]; rS = R[P.S2, :]
    Y = P.fa \ rB
    XS = BeatEngineFmm._border_ldiv(P.fz, rS .- P.PSB * Y)
    XB = Y .- P.fa \ (P.PBS * XS)
    out = zeros(ComplexF64, size(R))
    out[P.B, :] = XB; out[P.S2, :] = XS
    return out
end

"""
    _hmat_batched_gmres(apply, precond, R; rtol, maxiter, batch=8, memory=300) -> (X, stats)

Right-preconditioned GMRES for every column of `R` (x0 = 0, modified Gram-Schmidt, Givens rotations,
restart every `memory` iterations when `maxiter > memory`), the columns run side by side: each step
calls `apply(V)` (the operator) and `precond(V)` (the right preconditioner) once on the matrix of the
columns still iterating, so the H-matrix product and the near-field factor solves are matrix
operations. Each column keeps its own Krylov basis, Hessenberg matrix and stopping test
`||r|| <= rtol ||b||` (the test of `Krylov.gmres` with `atol = 0`), so its iterate is that of a separate
GMRES run up to rounding. Columns go in chunks of `batch` (memory: one basis vector per column and
iteration). `stats[c] = (iterations, solved, residual, seconds, apply_s, precond_s)`: `residual` is the
true relative residual `||b - A x|| / ||b||`, `seconds` the column's share of its chunk, `apply_s` and
`precond_s` its share of the time spent in `apply` and `precond`. Zero columns give zero with
0 iterations. `solved` comes only from the explicitly recomputed residual after each cycle (finite and
`<= rtol`): when the Arnoldi estimate or a basis breakdown ends a cycle early but the true residual is
still too large, the column restarts from that residual while it has iterations left, otherwise it is
reported unsolved. A non-finite residual stops the column (unsolved), and so does a breakdown of the
projected system (zero diagonal) whose true residual still misses rtol; other columns go on.
"""
function _hmat_batched_gmres(apply, precond, R::AbstractMatrix; rtol::Float64, maxiter::Int, batch::Int=8,
        memory::Int=300, memlog=hmat_memlog)
    n, k = size(R)
    X = zeros(ComplexF64, n, k)
    stats = Vector{NamedTuple}(undef, k)
    todo = Int[]
    for c in 1:k
        if iszero(view(R, :, c))
            stats[c] = (iterations=0, solved=true, residual=0.0, seconds=0.0, apply_s=0.0, precond_s=0.0)
        else
            push!(todo, c)
        end
    end
    mem = max(1, min(memory, maxiter))
    for chunk in Iterators.partition(todo, max(1, batch))
        cols = collect(chunk); m = length(cols)
        t_apply = Ref(0.0); t_prec = Ref(0.0)
        memlog("gmres_chunk_start"; n=n, columns=m, memory=mem)
        A_ = V -> (t0 = time(); Y = apply(V); t_apply[] += time() - t0; Y)
        P_ = V -> (t0 = time(); Y = precond(V); t_prec[] += time() - t0; Y)
        t = @elapsed begin
            B = ComplexF64.(R[:, cols])
            bnorm = [norm(view(B, :, i)) for i in 1:m]
            Xc = zeros(ComplexF64, n, m)
            iters = zeros(Int, m); done = falses(m)
            dead = falses(m)                                 # non-finite true residual: stop, unsolved
            Rres = copy(B)                                   # current residual (x0 = 0)
            while true
                fill!(done, false)                           # `done` inside a cycle = Arnoldi estimate only
                for i in 1:m
                    rn = norm(view(Rres, :, i))
                    isfinite(rn) || (dead[i] = true)
                    done[i] = isfinite(rn) && rn <= rtol * bnorm[i]
                end
                cycle = [i for i in 1:m if !done[i] && !dead[i] && iters[i] < maxiter]
                isempty(cycle) && break
                beta = [norm(view(Rres, :, i)) for i in cycle]
                V = [[Rres[:, i] ./ beta[q]] for (q, i) in enumerate(cycle)]
                Hc = [Vector{Vector{ComplexF64}}() for _ in cycle]
                cs = [Float64[] for _ in cycle]; sn = [ComplexF64[] for _ in cycle]
                g = [ComplexF64[beta[q]] for q in eachindex(cycle)]
                live = collect(eachindex(cycle)); j = 0
                while !isempty(live) && j < mem
                    j += 1
                    W = A_(P_(reduce(hcat, [V[q][end] for q in live])))
                    still = Int[]
                    for (p, q) in enumerate(live)
                        i = cycle[q]
                        w = W[:, p]
                        h = zeros(ComplexF64, j + 1)
                        for l in 1:j
                            h[l] = dot(V[q][l], w)
                            w .-= h[l] .* V[q][l]
                        end
                        h[j + 1] = norm(w)
                        hnext = real(h[j + 1])
                        for l in 1:(j - 1)
                            a = cs[q][l] * h[l] + sn[q][l] * h[l + 1]
                            h[l + 1] = -conj(sn[q][l]) * h[l] + cs[q][l] * h[l + 1]
                            h[l] = a
                        end
                        G, rr = givens(h[j], h[j + 1], 1, 2)
                        h[j] = rr; h[j + 1] = 0
                        push!(cs[q], G.c); push!(sn[q], G.s)
                        push!(g[q], -conj(G.s) * g[q][j]); g[q][j] = G.c * g[q][j]
                        push!(Hc[q], h[1:j])
                        iters[i] += 1
                        converged = abs(g[q][j + 1]) <= rtol * bnorm[i] || hnext == 0
                        if converged
                            done[i] = true
                        elseif iters[i] < maxiter
                            push!(V[q], w ./ hnext)
                            push!(still, q)
                        end
                    end
                    live = still
                end
                # x += P \ (V y) with H y = g for every column of this cycle, then the true residual
                # Per column: a zero (or non-finite) diagonal of the rotated Hessenberg matrix is a
                # breakdown of the projected system; that column uses only the Krylov directions before
                # it, and if its true residual still misses rtol it stops unsolved instead of throwing for
                # the whole batch (ChatGPT review on PR #42).
                U = zeros(ComplexF64, n, length(cycle))
                broken = falses(length(cycle))
                for q in eachindex(cycle)
                    jj = length(Hc[q])
                    for l in 1:jj
                        d = Hc[q][l][l]
                        if iszero(d) || !isfinite(d)
                            jj = l - 1; broken[q] = true; break
                        end
                    end
                    jj == 0 && continue
                    Hm = zeros(ComplexF64, jj, jj)
                    for l in 1:jj; Hm[1:l, l] = Hc[q][l]; end
                    y = UpperTriangular(Hm) \ g[q][1:jj]
                    for l in 1:jj; U[:, q] .+= y[l] .* V[q][l]; end
                end
                Xc[:, cycle] .+= P_(U)
                # The status is decided from this true residual at the top of the loop: a column whose
                # estimate (or a breakdown) ended the cycle but whose true residual exceeds rtol restarts
                # from it while it has iterations left (ChatGPT review on PR #33).
                Rres[:, cycle] = B[:, cycle] .- A_(Xc[:, cycle])
                for (q, i) in enumerate(cycle)
                    broken[q] && !(norm(view(Rres, :, i)) <= rtol * bnorm[i]) && (dead[i] = true)
                end
            end
            memlog("gmres_chunk_done"; n=n, columns=m, max_iterations=maximum(iters; init=0))
            for (q, i) in enumerate(cols)
                X[:, i] = Xc[:, q]
            end
        end
        for (q, i) in enumerate(cols)
            residual = norm(view(Rres, :, q)) / bnorm[q]
            stats[i] = (iterations=iters[q], solved=done[q], residual=residual, seconds=t / m,
                        apply_s=t_apply[] / m, precond_s=t_prec[] / m)
        end
    end
    return X, stats
end

function Base.:\(S::HMatCoupledSolve, rhs::AbstractVecOrMat)
    b = S.base
    D = Diagonal(b.row_scale)
    R = rhs isa AbstractVector ? reshape(rhs, :, 1) : rhs
    apply = V -> D * _hmat_coupled_mul(S, V)
    precond = V -> _hmat_precond_ldiv(b.precond, D \ V)
    # Memory records of the solve carry the counters of the instance's device (#52 review).
    dev = S.build.device
    X, st = _hmat_batched_gmres(apply, precond, D * ComplexF64.(R); rtol=b.rtol, maxiter=b.maxiter,
                                batch=S.batch, memlog=(phase; extra...) -> hmat_memlog(phase; device=dev, extra...))
    append!(S.stats, st)
    failed = [c for c in eachindex(st) if !st[c].solved]
    isempty(failed) || throw(FmmNotConvergedError(failed, [st[c].residual for c in failed], X))
    return rhs isa AbstractVector ? vec(X) : X
end

# H(A) of one frequency: oracle, device geometry, cluster tree and the build (see the call site).
function _hmat_build_A(bem, p1, dp0, k, rule, op, symmetry, entry_type, todev, leaf, eta, tol)
    o = FastOracle(bem, p1, dp0, k, rule, op, symmetry)
    g = ka_geom(o, entry_type, todev)
    nB = length(bem.vertices)
    X = reduce(hcat, bem.vertices); root = hcluster(X, collect(1:nB), leaf)
    transforms = BeatEngineCore.symmetry_image_transforms(BeatEngineCore.normalized_symmetry_mode(symmetry))
    imgV = [[BeatEngineCore.reflect_point(t, v) for v in bem.vertices] for t in transforms]
    admA = _hmat_admissible(imgV, 0.0)
    t_A = @elapsed (HA, _, _) = hbuild_gpu(o, g, todev, root, (a, b) -> admA(a, b, eta), tol, nB)
    return o, g, root, transforms, HA, t_A
end

"""
    hmatrix_bem_solver(; tol=1e-6, eta=1.0, leaf=48, rtol=1e-9, maxiter=300, entry_type=Float64,
                       todev=identity, device="cpu", batch=8, solves=nothing)

Returns a `bem_solver` for `build_condensed_coupled_system`. `tol`: ACA/recompression tolerance;
`eta`: admissibility; `leaf`: cluster leaf size; `rtol`: GMRES relative residual of the row-scaled
system. `entry_type`/`todev` select the entry kernel of the build (Float64 on the CPU; Float32 and
`Metal.MtlArray` on Apple GPUs, see `hmatrix_options_from_env`); the near-field entries the build
corrects exactly stay Float64 and the H blocks, the solve and the preconditioner are ComplexF64 in
every case. `device` is reported and selects the only device whose queue, pool and memory counters
the release and the memory log of this instance touch (`device_metal`/`device_cuda`: the packages loaded
with this file; never consulted for `device="cpu"`, #52). `batch`: right-hand sides that GMRES solves side by side
(`_hmat_batched_gmres`). If `solves` is a vector, every `HMatCoupledSolve` is pushed to it
(iterations, residuals and build diagnostics for tests and reports). The returned hook also has
`exterior_solve` (A \\ R on H(A), used by `retain_interface_radiation`); if `exterior_stats` is a vector,
each of its GMRES columns pushes `(iterations, solved, residual, seconds)` there. The near-field LU of
the exterior solve is factored once per frequency and kept for all its calls. Once H(C) exists,
`flux_operator_mul` applies it to right-hand sides whose normal data lie on its columns (the replay of
`interface_radiation_traces`); other right-hand sides keep the exact direct sum.
"""
function hmatrix_bem_solver(; tol::Float64=1e-6, eta::Float64=1.0, leaf::Int=48, rtol::Float64=1e-9,
        maxiter::Int=300, entry_type::Type=Float64, todev=identity, device::AbstractString="cpu", batch::Int=8,
        solves=nothing, exterior_stats=nothing, device_metal=_HMAT_METAL, device_cuda=_HMAT_CUDA)
    # Memory records and releases of this instance use its own device only (`device_metal`/`device_cuda`:
    # the GPU packages loaded with this file, injectable for host tests; never consulted for "cpu", #52).
    dev = String(device)
    mlog(phase; extra...) = hmat_memlog(phase; device=dev, metal=device_metal, cuda=device_cuda, extra...)
    release!(phase) = hmat_release_memory!(phase; device=dev, metal=device_metal, cuda=device_cuda)
    return context -> begin
        T = context.scalar_type
        # The coupled system stays Float64 (on the Metal backend too: entry_type only sets the precision of
        # the device entry kernel of the build, never of the stored blocks or of the solve).
        T === Float64 || error("The H-matrix BEM solver is validated with Float64 systems only (got $T).")
        bem = context.bem_mesh; prepared = context.prepared; k = context.wavenumber
        symmetry = context.symmetry_mode
        p1 = prepared.p1; dp0 = prepared.dp0; rule = prepared.rule
        # The previous frequency's system was released by the driver, but its garbage is still on the
        # heap (Julia lebend 12.5 GB at the next frequency_start in the warm-up, issue #47): collect it
        # before this frequency's builds instead of stacking the new allocations on top of it.
        released = release!("previous_frequency")
        # Baseline of the size balance below: the live Julia heap after a full GC, before this frequency's
        # builds (with BLAB_HMAT_RELEASE=0 the GC runs here, only while the log is on).
        baseline_live = if hmat_memlog_enabled()
            released || GC.gc(true)
            Base.gc_live_bytes()
        else
            0
        end
        mlog("frequency_start"; k=k, bem_vertices=length(bem.vertices))
        t_op = @elapsed op = fmm_burton_miller_operator(bem, p1, dp0, k, rule;
            identity_p1_p1=prepared.identity_p1_p1, identity_p1_dp0=prepared.identity_p1_dp0,
            singular_order=context.singular_order, symmetry_mode=symmetry, eps=1e-10)
        mlog("operator_done")
        nB = length(bem.vertices)
        # The build runs in its own function, so its temporaries that nothing else references are garbage
        # once it returns (issue #47: built inline, the Metal build kept ~7 GB more live heap than the CPU
        # build until the hook returned). The data it returns (oracle, geometry, cluster tree, transforms,
        # H(A)) stay reachable for H(C) and the solves. It also ends one shared variable: inline, the
        # coordinate matrix and exterior_solve's result were the same captured `X` (#52 review). Same calls,
        # same order: same H(A) (h245 on Metal bit-identical to f2c04c6, live heap after H(A) unchanged).
        (o, g, root, transforms, HA, t_A) = _hmat_build_A(bem, p1, dp0, k, rule, op, symmetry, entry_type,
            todev, leaf, eta, tol)
        mlog("H_A_done"; H_A_entries=hstorage(HA))
        # Which objects hold the live heap right after the H(A) build (issue #47: 13.9 GB live after a
        # full GC, of which H(A) is about 2 GB). Base.summarysize walks the objects; only with the log on.
        # The five sizes are counted from each object separately, so data they share (the oracle keeps
        # op.correction, hmat_fast.jl) appear in more than one; the balance is the joint size
        # `joint_GB` (each object once) against the gain of the live heap over `baseline_live_GB`
        # (after a full GC at frequency start, before the builds; garbage of the builds is not yet
        # collected here, released_after_H_A follows).
        hmat_memlog_enabled() && mlog("H_A_sizes"; op_GB=Base.summarysize(op) / 1e9,
            oracle_GB=Base.summarysize(o) / 1e9, geometry_GB=Base.summarysize(g) / 1e9,
            H_A_GB=Base.summarysize(HA) / 1e9, prepared_GB=Base.summarysize(prepared) / 1e9,
            joint_GB=Base.summarysize((op, o, g, HA, prepared)) / 1e9, baseline_live_GB=baseline_live / 1e9,
            live_gain_GB=(Int(Base.gc_live_bytes()) - Int(baseline_live)) / 1e9)
        release!("H_A")
        dofof = [el.dp0_dof for el in op.elements]
        # H(C) and its DP0 columns once `factorize` has built them (per frequency, like this closure).
        hc_ref = Ref{Any}(nothing)
        # C * Q for prescribed BEM normal data (hook sign: C = -fmm_rhs). A column whose normal data lie
        # on the columns of H(C) uses H(C) (the same operator as in the coupled solve: -C ~ H(C)); any
        # other column, and every column before `factorize`, the exact direct sum.
        flux_operator_mul = Q -> begin
            out = zeros(ComplexF64, nB, size(Q, 2))
            viah = Int[]
            hc = hc_ref[]
            for c in axes(Q, 2)
                q = view(Q, :, c)
                iszero(q) && continue
                if !isnothing(hc) && all(d -> hc.oncols[d] || iszero(q[d]), eachindex(q))
                    push!(viah, c)
                else
                    out[:, c] .= .-rhs_direct(op, ComplexF64.(Q[:, c:c]))
                end
            end
            isempty(viah) || (out[:, viah] .= .-_hmul_mat(hc.HC, ComplexF64.(Q[hc.colsdof, viah])))
            out
        end
        base_ref = Ref{Any}(nothing)        # the coupled solve's FmmCoupledSolve, once factorize built it
        factorize = (rest, layout) -> begin
            mlog("factorize_start"; system_order=size(rest, 1), rest_nnz=nnz(rest))
            isnothing(o) && error("The H-matrix BEM solver factorizes once per frequency (its build data are released).")
            B = collect(layout.bem_range); Qr = collect(layout.flux_range)
            Mr = collect(layout.mechanical_range)
            flux = sparse(ComplexF64.(layout.bem_flux))
            motion = isempty(Mr) ? spzeros(ComplexF64, size(flux, 1), 0) : sparse(ComplexF64.(layout.bem_motion_flux))
            used = falses(dp0.global_dof_count)
            used[unique(rowvals(flux))] .= true
            isempty(Mr) || (used[unique(rowvals(motion))] .= true)
            cols = [fc for fc in eachindex(op.elements) if used[dofof[fc]]]
            isempty(cols) && error("The H-matrix BEM solver needs at least one face carrying interface or motion flux.")
            colsdof = dofof[cols]
            XF = reduce(hcat, [vec(sum(o.pts[1][e], dims=2)) ./ size(o.pts[1][e], 2) for e in cols])
            colroot = hcluster(XF, collect(1:length(cols)), leaf)
            imgF = [[BeatEngineCore.reflect_point(t, SVector{3,Float64}(XF[:, j])) for j in axes(XF, 2)] for t in transforms]
            hpad = maximum(sqrt(2 * e.area) for e in op.elements)
            admC = _hmat_admissible(imgF, hpad)
            t_C = @elapsed HC = hbuild_c_gpu(o, op, g, todev, root, colroot, cols, (a, b) -> admC(a, b, eta), tol)
            mlog("H_C_done"; H_C_entries=hstorage(HC), flux_columns=length(cols))
            # The oracle and its device geometry serve the builds only (flux_operator_mul and
            # exterior_solve use op, H(A) and H(C)): let them go before the preconditioner's dense block.
            o = nothing; g = nothing
            release!("H_C")
            t_P = @elapsed base = FmmCoupledSolve(op, rest, B, Qr, Mr, flux, motion; rtol=rtol, maxiter=maxiter,
                memlog=mlog, border_type=hmat_border_type())
            mlog("preconditioner_done"; B=length(base.B), S2=length(base.precond.S2))
            build = (operator_s=t_op, build_A_s=t_A, build_C_s=t_C, preconditioner_s=t_P,
                     storage_A=hstorage(HA) / nB^2, storage_C=hstorage(HC) / (nB * length(cols)),
                     flux_columns=length(cols), tol=tol, eta=eta, leaf=leaf, rtol=rtol, maxiter=maxiter,
                     device=String(device), entry_type=string(entry_type), batch=batch,
                     # memory picture (GB). H_*: entry payload of the H blocks (16 B per stored ComplexF64,
                     # no block headers). precond_dense: the bordered preconditioner's dense |S2| x |S2|
                     # factor. *_csc: full CSC storage (values, row indices and column pointers) of `rest`
                     # and of the border blocks P_BS / P_SB. near_lu: UMFPACK L and U of the near-field
                     # block from umf_lunz (entries + row indices + column pointers; UMFPACK's own
                     # workspace not included; `nothing` if not available). None of these is a process
                     # peak: that is `memory_mb` of the benchmark run.
                     border_order=length(base.precond.S2), H_A_GB=16 * hstorage(HA) / 1e9,
                     H_C_GB=16 * hstorage(HC) / 1e9,
                     precond_dense_GB=sizeof(eltype(base.precond.fz)) * length(base.precond.S2)^2 / 1e9,
                     border_precision=string(eltype(base.precond.fz)),
                     rest_nnz=nnz(base.rest), rest_csc_GB=_hmat_csc_bytes(base.rest) / 1e9,
                     border_csc_GB=(_hmat_csc_bytes(base.precond.PBS) + _hmat_csc_bytes(base.precond.PSB)) / 1e9,
                     near_lu_GB=_hmat_umfpack_gb(base.precond.fa))
            oncols = falses(dp0.global_dof_count); oncols[colsdof] .= true
            hc_ref[] = (; HC, colsdof, oncols)
            S = HMatCoupledSolve(base, HA, HC, colsdof, NamedTuple[], build, batch)
            base_ref[] = base
            isnothing(solves) || push!(solves, S)
            release!("preconditioner")
            S
        end
        # A \ R for the interface radiation replay (`retain_interface_radiation`): GMRES on H(A) alone,
        # right-preconditioned with the near-field LU of A and row-scaled like the coupled solve.
        exterior_ref = Ref{Any}(nothing)
        exterior_solve = R -> begin
            if isnothing(exterior_ref[])
                An, _ = fmm_near_blocks(op)
                mlog("exterior_near_lu_start"; reuse=!isnothing(base_ref[]))
                # The coupled solve's preconditioner already holds lu(An) of the same near-field block
                # (fmm_near_blocks is deterministic for one operator): reuse it instead of a second copy.
                F = isnothing(base_ref[]) ? lu(An) : base_ref[].precond.fa
                exterior_ref[] = (F=F, D=Diagonal(1 ./ max.(vec(sqrt.(sum(abs2, An; dims=2))), floatmin(Float64))))
            end
            F = exterior_ref[].F; D = exterior_ref[].D
            mlog("exterior_solve_start"; rhs=size(R, 2))
            X, st = _hmat_batched_gmres(V -> D * _hmul_mat(HA, V), V -> F \ (D \ V), D * ComplexF64.(R);
                                        rtol=rtol, maxiter=maxiter, batch=batch, memlog=mlog)
            mlog("exterior_solve_done")
            isnothing(exterior_stats) || append!(exterior_stats, st)
            failed = [c for c in eachindex(st) if !st[c].solved]
            isempty(failed) || throw(FmmNotConvergedError(failed, [st[c].residual for c in failed], X))
            X
        end
        (; flux_operator_mul, factorize, exterior_solve)
    end
end

"""
    hmatrix_options_from_env(env=ENV)

H-matrix settings for the driver switch `BLAB_COUPLED_BEM_SOLVER=hmatrix`: `BLAB_HMATRIX_TOL` (1e-6 with
Float64 entries, 1e-5 with Float32 entries), `BLAB_HMATRIX_ETA` (1.0), `BLAB_HMATRIX_LEAF` (48),
`BLAB_HMATRIX_RTOL` (1e-9), `BLAB_HMATRIX_MAXITER` (300), `BLAB_HMATRIX_BATCH` (8, right-hand sides per
GMRES batch) and `BLAB_HMATRIX_DEVICE`: where the entries of the build are computed, `cpu` (Float64),
`metal` (Apple GPU, Float32), `cuda` (NVIDIA GPU, Float32) or `cuda64` (NVIDIA GPU, Float64). The GPU
devices need Metal.jl or CUDA.jl on JULIA_LOAD_PATH, and the variable must be set before this file is
loaded. Float32 entries cannot resolve 1e-6; on h343 (Metal, 27./28.12.2026) tol 1e-4 gave a max complex
error of 2.5e-2 at 20 kHz, tol 1e-5 gave 4.0e-3. The defaults are the values of the hook tests and of
that check; they are not a qualified accuracy setting.
"""
function hmatrix_options_from_env(env=ENV)
    read(name, T, default) = begin
        raw = strip(String(get(env, name, "")))
        isempty(raw) && return default
        value = tryparse(T, raw)
        (isnothing(value) || !(value > 0) || (T === Float64 && !isfinite(value))) &&
            throw(ArgumentError("$name must be a positive $(T === Int ? "integer" : "finite number"), got \"$raw\"."))
        value
    end
    device = lowercase(strip(String(get(env, "BLAB_HMATRIX_DEVICE", "cpu"))))
    device in ("", "cpu") && (device = "cpu")
    device in ("cpu", "metal", "cuda", "cuda64") ||
        throw(ArgumentError("BLAB_HMATRIX_DEVICE must be cpu, metal, cuda or cuda64, got \"$(get(env, "BLAB_HMATRIX_DEVICE", ""))\"."))
    return (tol=read("BLAB_HMATRIX_TOL", Float64, device in ("metal", "cuda") ? 1e-5 : 1e-6), eta=read("BLAB_HMATRIX_ETA", Float64, 1.0),
            leaf=read("BLAB_HMATRIX_LEAF", Int, 48), rtol=read("BLAB_HMATRIX_RTOL", Float64, 1e-9),
            maxiter=read("BLAB_HMATRIX_MAXITER", Int, 300), batch=read("BLAB_HMATRIX_BATCH", Int, 8), device=device)
end

# BLAB_HMATRIX_DEVICE=metal: Metal.jl is loaded when this file is loaded (at top level, before the first
# request, so its device methods are visible to the requests: world age), never in the middle of a request.
const _HMAT_DEVICE_AT_LOAD = lowercase(strip(String(get(ENV, "BLAB_HMATRIX_DEVICE", "cpu"))))
const _HMAT_METAL = _HMAT_DEVICE_AT_LOAD == "metal" ?
    (Core.eval(@__MODULE__, :(import Metal)); getfield(@__MODULE__, :Metal)) : nothing
const _HMAT_CUDA = _HMAT_DEVICE_AT_LOAD in ("cuda", "cuda64") ?
    (Core.eval(@__MODULE__, :(import CUDA)); getfield(@__MODULE__, :CUDA)) : nothing

"""Entry kernel of the build for `device`: `(; entry_type, todev)`."""
function hmatrix_device_kernel(device::AbstractString)
    device == "cpu" && return (; entry_type=Float64, todev=identity)
    if device == "metal"
        isnothing(_HMAT_METAL) && error("BLAB_HMATRIX_DEVICE=metal must be set before hmat_engine_solver.jl is " *
                                        "loaded (Metal.jl is loaded with it).")
        mtl = _HMAT_METAL.MtlArray
        return (; entry_type=Float32, todev=x -> mtl(x))
    end
    if device in ("cuda", "cuda64")
        isnothing(_HMAT_CUDA) && error("BLAB_HMATRIX_DEVICE=$device must be set before hmat_engine_solver.jl is " *
                                       "loaded (CUDA.jl is loaded with it).")
        cu = _HMAT_CUDA.CuArray
        return (; entry_type=device == "cuda" ? Float32 : Float64, todev=x -> cu(x))
    end
    throw(ArgumentError("Unknown H-matrix device \"$device\" (cpu, metal, cuda or cuda64)."))
end

"""
    hmatrix_external_bem_solver(; options...)

Factory result for `register_external_bem_solver!`: `(; bem_solver, diagnostics)`. `diagnostics()`
reports the frequency solved since its previous call (build seconds and storage ratios of H(A) and
H(C), GMRES iterations, residuals and seconds per right-hand side, and the same for the exterior
replay solve) and then forgets it, so every frequency carries only its own values.
"""
function hmatrix_external_bem_solver(; device::AbstractString="cpu", options...)
    solves = HMatCoupledSolve[]
    exterior = NamedTuple[]
    kernel = hmatrix_device_kernel(device)
    hook = hmatrix_bem_solver(; options..., device=device, entry_type=kernel.entry_type, todev=kernel.todev,
                              solves=solves, exterior_stats=exterior)
    diagnostics = () -> begin
        hmat_memlog("frequency_diagnostics"; device=device)
        isempty(solves) && isempty(exterior) && isempty(HMAT_MEMLOG) && return nothing
        d = Dict{String,Any}("solver" => "hmatrix")
        if !isempty(solves)
            S = solves[end]
            d["build"] = Dict{String,Any}(String(k) => v for (k, v) in pairs(S.build))
            d["gmres_iterations"] = [s.iterations for s in S.stats]
            d["gmres_relative_residuals"] = [s.residual for s in S.stats]
            d["gmres_solved"] = [s.solved for s in S.stats]
            d["gmres_s"] = [s.seconds for s in S.stats]
            d["gmres_apply_s"] = sum(s.apply_s for s in S.stats; init=0.0)
            d["gmres_precond_s"] = sum(s.precond_s for s in S.stats; init=0.0)
        end
        if !isempty(HMAT_MEMLOG)
            d["memlog"] = [Dict{String,Any}(String(k) => v for (k, v) in pairs(r)) for r in HMAT_MEMLOG]
            empty!(HMAT_MEMLOG)
        end
        d["exterior_gmres_iterations"] = [s.iterations for s in exterior]
        d["exterior_gmres_relative_residuals"] = [s.residual for s in exterior]
        d["exterior_gmres_s"] = [s.seconds for s in exterior]
        d["exterior_gmres_apply_s"] = sum(s.apply_s for s in exterior; init=0.0)
        d["exterior_gmres_precond_s"] = sum(s.precond_s for s in exterior; init=0.0)
        empty!(solves); empty!(exterior)
        d
    end
    return (; bem_solver=hook, diagnostics)
end

# Loading this file makes `BLAB_COUPLED_BEM_SOLVER=hmatrix` available to the driver; settings are read
# from the environment once per request (`hmatrix_options_from_env`).
BeatEngineCoupledCondensed.register_external_bem_solver!("hmatrix",
    () -> hmatrix_external_bem_solver(; hmatrix_options_from_env()...))
