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
isdefined(@__MODULE__, :BLRLU) || include(joinpath(@__DIR__, "hmat_blr.jl"))
isdefined(@__MODULE__, :hbuild_c_gpu) || include(joinpath(@__DIR__, "hmat_c.jl"))


# ---- Per-phase memory log (issue #47) ------------------------------------------------------------
# `BLAB_HMAT_MEMLOG=1` records the process footprint at fixed phases of the build and the solves into the
# record buffer of the solver instance (and one line per phase on stderr); `hmatrix_external_bem_solver`
# hands the records out with the per-frequency diagnostics (`memlog`). The buffer belongs to one solver
# instance and is cleared when that instance starts a frequency, so an aborted build never leaks its
# records into another instance or into the next frequency; every record carries the wavenumber `k`. `BLAB_HMAT_MEMLOG_GC=1` (diagnostic variant) runs a full
# GC before each record, so live data and garbage not yet collected can be told apart; leave it off for
# the ordinary peak. Fields (MB): footprint = macOS phys_footprint (what Activity Monitor and the
# benchmark worker's sampling see; Linux: VmRSS), rss = resident size, julia_live = Base.gc_live_bytes()
# (Julia heap only: UMFPACK factors, BLAS and Metal buffers are outside it), maxrss = Sys.maxrss().
# Phase extras give the sizes that decide the big blocks (n, |B|, |S2|, flux columns, basis vectors).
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

# Stored entries of a block for the log: nnz of a sparse matrix, every entry of a dense one.
_hmat_stored(A::SparseArrays.AbstractSparseArray) = nnz(A)
_hmat_stored(A::AbstractArray) = length(A)

_hmat_mb(x) = round(Float64(x) / 2^20; digits=1)
_hmat_short_error(err) = first(sprint(showerror, err), 200)

# Backend of an instance's device for the log ("cpu", "metal", "cuda"; cuda64 is CUDA), and its GPU
# package: the one loaded with this file (constants below, resolved when called), `nothing` on the CPU.
function _hmat_device_backend(device::AbstractString)
    d = lowercase(strip(String(device)))
    d in ("", "cpu") && return "cpu"
    d == "metal" && return "metal"
    d in ("cuda", "cuda64") && return "cuda"
    throw(ArgumentError("Unknown H-matrix device \"$device\" (cpu, metal, cuda or cuda64)."))
end
function _hmat_device_pkg(device::AbstractString)
    b = _hmat_device_backend(device)
    return b == "metal" ? _HMAT_METAL : b == "cuda" ? _HMAT_CUDA : nothing
end

# One device counter for the log: `(value_mb, status)`. status "ok" with a number (a measured 0 stays 0),
# "unavailable" when the API returns `missing`/`nothing` (CUDA without the stream-ordered allocator),
# "failed: <error>" when the query throws. A missing or failed value is `nothing` (JSON null), never 0.
function _hmat_device_counter(query)
    v = try
        query()
    catch err
        return (nothing, "failed: " * _hmat_short_error(err))
    end
    (v === nothing || v === missing) && return (nothing, "unavailable")
    return (_hmat_mb(v), "ok")
end

"""
    _hmat_device_memory(device="cpu", pkg=_hmat_device_pkg(device))

Device memory of this process for the log, for the device of the solver instance (`device` as in
`hmatrix_bem_solver`, never the package loaded with this file: a CPU instance reports the CPU even when
CUDA.jl or Metal.jl was loaded, PR #50 review). `pkg` is the GPU package of that device (injectable for
host tests); it is ignored for `device="cpu"`. Two counters, each with value (MB or `nothing`), source
and status:

- `device_allocated_*`: Metal `MTLDevice.currentAllocatedSize` (every buffer the driver holds for the
  device, freed buffers a pool keeps included; Metal.jl exposes no separate pool counter); CUDA
  `used_memory()` (the part of the stream-ordered pool in use).
- `device_reserved_*`: CUDA `cached_memory()` (memory the pool has reserved, unused capacity included);
  Metal: status "unavailable".

On the CPU path both have status "not_applicable". A GPU device whose package is not loaded reports its
backend with both counters "unavailable". The queries run in the latest world, like the pool reclaim.
"""
function _hmat_device_memory(device::AbstractString="cpu", pkg=_hmat_device_pkg(device))
    backend = _hmat_device_backend(device)
    if backend == "cpu"
        return (; device_backend="cpu", device_allocated_mb=nothing, device_allocated_status="not_applicable",
                device_allocated_source=nothing, device_reserved_mb=nothing,
                device_reserved_status="not_applicable", device_reserved_source=nothing)
    elseif isnothing(pkg)
        return (; device_backend=backend, device_allocated_mb=nothing, device_allocated_status="unavailable",
                device_allocated_source=nothing, device_reserved_mb=nothing,
                device_reserved_status="unavailable", device_reserved_source=nothing)
    elseif backend == "metal"
        a, sa = _hmat_device_counter(() -> Base.invokelatest(getfield(pkg, :device)).currentAllocatedSize)
        return (; device_backend="metal", device_allocated_mb=a, device_allocated_status=sa,
                device_allocated_source="MTLDevice.currentAllocatedSize", device_reserved_mb=nothing,
                device_reserved_status="unavailable", device_reserved_source=nothing)
    else
        a, sa = _hmat_device_counter(() -> Base.invokelatest(getfield(pkg, :used_memory)))
        r, sr = _hmat_device_counter(() -> Base.invokelatest(getfield(pkg, :cached_memory)))
        return (; device_backend="cuda", device_allocated_mb=a, device_allocated_status=sa,
                device_allocated_source="CUDA.used_memory (pool in use)", device_reserved_mb=r,
                device_reserved_status=sr, device_reserved_source="CUDA.cached_memory (pool reserved)")
    end
end

# One optional function of the instance's device package for the release (`:reclaim`, `:synchronize`):
# "done", "not_supported" (the package has no such function, e.g. `reclaim` in Metal.jl 1.11.1),
# "failed: <error>" (a driver error), or "not_applicable" without a package. Latest world: the package
# may be loaded after this file.
function _hmat_device_call!(pkg, name::Symbol)
    isnothing(pkg) && return "not_applicable"
    isdefined(pkg, name) || return "not_supported"
    try
        Base.invokelatest(getfield(pkg, name))
        return "done"
    catch err
        return "failed: " * _hmat_short_error(err)
    end
end
_hmat_pool_reclaim!(pkg) = _hmat_device_call!(pkg, :reclaim)

"""
    hmat_release_memory!(mlog, phase; device="cpu", pkg=_hmat_device_pkg(device))

Return the garbage of a build phase now instead of at some later collection: a full GC (it also runs
the finalizers of dead device arrays and UMFPACK factors, whose memory Julia's heap does not count, so
its own heuristics would wait too long) and, on a GPU device, a wait for the device queue before the GC
and the driver pool's reclaim after it. Queue and pool are those of the instance's `device`; on
`device="cpu"` no device is touched, whatever package is loaded. Switch off with `BLAB_HMAT_RELEASE=0`;
it moves memory only, never a result. The record `released_after_<phase>` (with the log on) states what
ran: `gc` = "full" or "off"; `sync` and `pool_reclaim` = "done", "not_supported" (the package lacks the
optional function, e.g. `reclaim` in Metal.jl 1.11.1), "failed: ...", "not_applicable" (CPU) or "off";
`release_ok` is `false` when either failed, so a phase whose queue wait failed is never read as "queue
drained" (PR #52 review). A failure is also reported as a warning; the solve goes on. Returns that tuple.
"""
function hmat_release_memory!(mlog, phase::AbstractString; device::AbstractString="cpu",
                              pkg=_hmat_device_pkg(device))
    if get(ENV, "BLAB_HMAT_RELEASE", "1") in ("0", "false", "no")
        status = (gc="off", sync="off", pool_reclaim="off", release_ok=true)
    else
        gpu = _hmat_device_backend(device) != "cpu"
        # Finish this instance's device queue first: pending command buffers keep the host arrays of their
        # kernel arguments rooted, so a GC before the queue drains could not free them (issue #47).
        sync = gpu ? _hmat_device_call!(pkg, :synchronize) : "not_applicable"
        for _ in 1:3                         # let device completion callbacks drop their references
            yield(); sleep(0.001)
        end
        GC.gc(true)
        GC.gc(true)                          # finalizers released by the first pass free their memory
        reclaim = gpu ? _hmat_pool_reclaim!(pkg) : "not_applicable"
        ok = !startswith(sync, "failed") && !startswith(reclaim, "failed")
        ok || @warn "H-matrix memory release after $phase on $device: sync $sync, pool reclaim $reclaim"
        status = (gc="full", sync=sync, pool_reclaim=reclaim, release_ok=ok)
    end
    isnothing(mlog) || mlog("released_after_" * phase; status...)
    return status
end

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

# `buffer`: the instance's record vector, or `nothing` (stderr line only). Call sites with costly extras
# guard them with `hmat_memlog_enabled()` so nothing is evaluated while the log is off.
# `device`/`device_pkg`: the instance's device (see `_hmat_device_memory`).
function hmat_memlog(buffer::Union{Nothing,AbstractVector}, phase::AbstractString; device::AbstractString="cpu",
                     device_pkg=_hmat_device_pkg(device), extra...)
    hmat_memlog_enabled() || return nothing
    get(ENV, "BLAB_HMAT_MEMLOG_GC", "0") in ("1", "true", "yes") && GC.gc(true)
    m = _hmat_footprint_bytes()
    mb(x) = round(Float64(x) / 2^20; digits=1)
    rec = (; phase=String(phase), t=time(), footprint_mb=mb(m.footprint), rss_mb=mb(m.rss),
           julia_live_mb=mb(Base.gc_live_bytes()), maxrss_mb=mb(Sys.maxrss()),
           _hmat_device_memory(device, device_pkg)..., extra...)
    isnothing(buffer) || push!(buffer, rec)
    # BLAB_HMAT_MEMLOG_FILE: every record also as one line in that file (warm-up included).
    file = get(ENV, "BLAB_HMAT_MEMLOG_FILE", "")
    isempty(file) || open(io -> println(io, "[hmat-mem] ", phase, " footprint=", rec.footprint_mb, "MB rss=",
        rec.rss_mb, "MB julia_live=", rec.julia_live_mb, "MB device=", rec.device_backend, ":",
        something(rec.device_allocated_mb, "n/a"), "MB ", isempty(extra) ? "" : string(NamedTuple(extra))),
        file, "a")
    println(stderr, "[hmat-mem] ", phase, " footprint=", rec.footprint_mb, "MB rss=", rec.rss_mb,
            "MB julia_live=", rec.julia_live_mb, "MB device=", rec.device_backend, ":",
            something(rec.device_allocated_mb, rec.device_allocated_status),
            isempty(extra) ? "" : " " * string(NamedTuple(extra)))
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
    memlog::Any                    # per-phase memory logger of the solver instance, or `nothing`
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
function _hmat_batched_gmres(apply, precond, R::AbstractMatrix; rtol::Float64, maxiter::Int, batch::Int=8, memlog=nothing,
        memory::Int=300)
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
        isnothing(memlog) || memlog("gmres_chunk_start"; n=n, columns=m, memory=mem)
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
            isnothing(memlog) || memlog("gmres_chunk_done"; n=n, columns=m, max_iterations=maximum(iters; init=0))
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
    X, st = _hmat_batched_gmres(apply, precond, D * ComplexF64.(R); rtol=b.rtol, maxiter=b.maxiter,
                                batch=S.batch, memlog=S.memlog)
    append!(S.stats, st)
    failed = [c for c in eachindex(st) if !st[c].solved]
    isempty(failed) || throw(FmmNotConvergedError(failed, [st[c].residual for c in failed], X))
    return rhs isa AbstractVector ? vec(X) : X
end

# H(A) of one frequency: oracle, device geometry, cluster tree and the build (see the call site).
# ---- Compressibility probe of the border block Z (issue #47, opt-in, changes nothing) --------------------
"""
    hmat_z_probe(Z, S2, coordof; leaf=64, eta=1.0, maxblocks=2000, cap=512)

Feasibility probe for storing the preconditioner's dense border block Z as an H-matrix (`BLAB_HMAT_Z_PROBE=1`).
`coordof` maps system dofs to a position: interface-flux columns get the centroid of their DP0 faces, FEM
interface dofs the mean position of the flux columns they couple to in `rest`; dofs without a position
(mechanical, electrical) are kept as dense rows and columns. On the flux dofs a cluster tree (`leaf`) and the
standard admissibility `min(diam) <= eta * dist` give the block partition. For at most `maxblocks`
admissible blocks (largest first) the numerical rank is measured, relative to ||Z||_F (global) and to the
block's own largest singular value, at 1e-6, 1e-8 and 1e-10; blocks wider than `cap` on both sides use a
randomized range sketch that is widened until no rank reaches its width (up to the full SVD). Reports, per
tolerance and criterion, how many probed blocks are numerically full rank, and the probed share of the
admissible entries (the rest is extrapolated with the probed ratio). Returns numbers only.
"""
function hmat_z_probe(Z::AbstractMatrix, S2, coordof::AbstractDict; leaf::Int=64, eta::Float64=1.0,
        maxblocks::Int=2000, cap::Int=512)
    t0 = time()
    geo = Int[]; other = Int[]
    for (i, d) in enumerate(S2)
        haskey(coordof, d) ? push!(geo, i) : push!(other, i)
    end
    X = zeros(3, length(S2))
    for i in geo
        X[:, i] .= coordof[S2[i]]
    end
    normZ = sqrt(sum(abs2, Z))
    root = hcluster(X, geo, leaf)
    adm = Tuple{HCluster,HCluster}[]; dense_entries = 0
    function rec(a, b)
        if min(hdiam(a), hdiam(b)) <= eta * hdist(a, b)
            push!(adm, (a, b))
        elseif isempty(a.kids) || isempty(b.kids)
            dense_entries += length(a.idx) * length(b.idx)
        else
            for ca in a.kids, cb in b.kids; rec(ca, cb); end
        end
    end
    rec(root, root)
    m = length(S2); ng = length(geo)
    other_entries = m^2 - ng^2               # rows/columns of the non-flux dofs: stored dense
    adm_entries = sum((length(a.idx) * length(b.idx) for (a, b) in adm); init=0)
    order = sortperm([length(a.idx) * length(b.idx) for (a, b) in adm]; rev=true)
    probed = order[1:min(maxblocks, length(order))]
    tols = (1e-6, 1e-8, 1e-10)
    lr_glob = zeros(length(tols)); lr_loc = zeros(length(tols)); probed_entries = 0
    sat_glob = zeros(Int, length(tols)); sat_loc = zeros(Int, length(tols)); widened = 0
    for t in probed
        a, b = adm[t]
        Bk = Z[a.idx, b.idx]
        p, q = size(Bk); mn = min(p, q)
        # Sketch adaptively (ChatGPT review on #47): a range sketch of width w can show at most w singular
        # values, so whenever a rank under any criterion reaches w the sketch is widened (doubled) until the
        # ranks stay below it or the full SVD is taken. A rank at the final width counts as saturated.
        w = min(cap, mn); sv = Float64[]
        while true
            sv = w >= mn ? svdvals(Bk) : svdvals(Matrix(qr(Bk * randn(ComplexF64, q, w)).Q)' * Bk)
            w >= mn && break
            hit = any(count(>(tl * normZ), sv) >= w || count(>(tl * sv[1]), sv) >= w for tl in tols)
            hit || break
            w = min(2w, mn); widened += 1
        end
        probed_entries += p * q
        for (k, tl) in enumerate(tols)
            rg = count(>(tl * normZ), sv); rl = count(>(tl * sv[1]), sv)
            rg >= mn && (sat_glob[k] += 1); rl >= mn && (sat_loc[k] += 1)
            lr_glob[k] += min(rg * (p + q), p * q); lr_loc[k] += min(rl * (p + q), p * q)
        end
    end
    # Unprobed admissible blocks are extrapolated with the probed blocks' compression ratio.
    scale = probed_entries == 0 ? 0.0 : adm_entries / probed_entries
    res = Dict{String,Any}("S2" => m, "geometric_dofs" => ng, "other_dofs" => length(other),
        "dense_GB_CF64" => 16 * m^2 / 1e9, "admissible_blocks" => length(adm),
        "probed_blocks" => length(probed), "admissible_share" => adm_entries / m^2,
        "inadmissible_entries" => dense_entries + other_entries, "widened_sketches" => widened,
        "probed_share_of_admissible" => adm_entries == 0 ? 0.0 : probed_entries / adm_entries,
        "seconds" => round(time() - t0; digits=1))
    for (k, tl) in enumerate(tols)
        res["full_rank_blocks_global_$(tl)"] = sat_glob[k]; res["full_rank_blocks_local_$(tl)"] = sat_loc[k]
        for (name, acc) in (("global", lr_glob[k]), ("local", lr_loc[k]))
            est = dense_entries + other_entries + acc * scale
            res["GB_CF64_$(name)_$(tl)"] = round(16 * est / 1e9; digits=3)
            res["ratio_$(name)_$(tl)"] = round(est / m^2; digits=4)
        end
    end
    return res
end
"""
    hmat_z_blr_probe(Z, S2, coordof; nrhs=4, refine_steps=3, variants=HMAT_Z_BLR_VARIANTS)
    hmat_z_blr_probe(Z, S2, coordof; tile, tols, equilibrate=true, nrhs=4, refine_steps=3)

Block low-rank LU of Z (hmat_blr.jl) as a feasibility probe (`BLAB_HMAT_Z_BLR_PROBE=1`, issue #47): per
variant `(tile, equilibrate, tol[, eta])` the factor's storage against dense, the factorization time and
the relative residual ||Z x - b|| / ||b|| (raw and row-equilibrated) of its solve for `nrhs` random
right-hand sides, after 0, 1, ..., `refine_steps` steps of iterative refinement `x += F \\ (b - Z x)`,
aggregated and per right-hand side. Contraction is read from these consecutive residuals, never
extrapolated from one step. `tile`/`tols` (given together, not with `variants`) build the variants
`(tile, equilibrate, tol)` for each `tol`. A variant whose factorization or solve throws is recorded
under `<key>_error` (exception type and message) and the probe continues with the next variant.
Reads Z only; numbers only.
"""
const HMAT_Z_BLR_VARIANTS = ((1024, true, 1e-8, Inf), (2048, true, 1e-8, Inf), (1024, true, 1e-8, 3.0),
    (2048, true, 1e-10, Inf))

function hmat_z_blr_variants(; tile=nothing, tols=nothing, equilibrate::Bool=true, variants=nothing)
    if tile === nothing && tols === nothing
        return variants === nothing ? HMAT_Z_BLR_VARIANTS : Tuple(variants)
    end
    variants === nothing || throw(ArgumentError("hmat_z_blr_probe: give either `variants` or `tile`/`tols`, not both"))
    (tile === nothing || tols === nothing) &&
        throw(ArgumentError("hmat_z_blr_probe: `tile` and `tols` must be given together (or use `variants`)"))
    (tile isa Integer && tile > 0) || throw(ArgumentError("hmat_z_blr_probe: `tile` must be a positive integer, got $(repr(tile))"))
    isempty(tols) && throw(ArgumentError("hmat_z_blr_probe: `tols` is empty"))
    all(t -> t isa Real && t > 0, tols) || throw(ArgumentError("hmat_z_blr_probe: every tolerance must be positive, got $(repr(tols))"))
    return Tuple((Int(tile), equilibrate, Float64(t), Inf) for t in tols)
end

"""
    hmat_z_blr_parse_variants(spec) -> Tuple or nothing

`BLAB_HMAT_Z_BLR_VARIANTS="tile:tol:eta,..."` (eta `inf` = no near-tile skip) as probe variants
`(tile, true, tol, eta)`; empty -> `nothing` (default variants). Every entry must have exactly three
fields (positive integer tile, positive tol, positive or `inf` eta), otherwise an `ArgumentError` naming
the entry.
"""
function hmat_z_blr_parse_variants(spec::AbstractString)
    isempty(strip(spec)) && return nothing
    vs = Tuple{Int,Bool,Float64,Float64}[]
    for entry in split(spec, ",")
        f = split(strip(entry), ":")
        bad(why) = throw(ArgumentError("BLAB_HMAT_Z_BLR_VARIANTS: entry $(repr(String(entry))) $why " *
                                       "(expected tile:tol:eta, e.g. 1024:1e-8:inf)"))
        length(f) == 3 || bad("has $(length(f)) field(s), not 3")
        tile = tryparse(Int, f[1]); tol = tryparse(Float64, f[2])
        eta = lowercase(f[3]) == "inf" ? Inf : tryparse(Float64, f[3])
        (tile isa Int && tile > 0) || bad("has no positive integer tile")
        (tol isa Float64 && isfinite(tol) && tol > 0) || bad("has no positive tolerance")
        (eta isa Float64 && eta > 0) || bad("has no positive eta (or inf)")
        push!(vs, (tile, true, tol, eta))
    end
    return Tuple(vs)
end

function hmat_z_blr_probe(Z::AbstractMatrix, S2, coordof::AbstractDict; tile=nothing, tols=nothing,
        equilibrate::Bool=true, nrhs::Int=4, refine_steps::Int=3, variants=nothing)
    refine_steps >= 1 || throw(ArgumentError("hmat_z_blr_probe: refine_steps must be >= 1"))
    vars = hmat_z_blr_variants(; tile, tols, equilibrate, variants)
    m = length(S2)
    X = zeros(3, m); far = 0.0
    for (i, d) in enumerate(S2)
        haskey(coordof, d) && (X[:, i] .= coordof[d]; far = max(far, maximum(abs, coordof[d])))
    end
    for (i, d) in enumerate(S2)          # dofs without a position: far away, one tile of their own
        haskey(coordof, d) || (X[:, i] .= 10 * (far + 1))
    end
    b = randn(ComplexF64, m, nrhs)
    # Residuals raw and in row-equilibrated form (rows of Z can differ by many orders of magnitude;
    # the equilibrated residual is the one comparable with the tolerance).
    rsc = [1 / max(maximum(abs, @view Z[i, :]), floatmin()) for i in 1:m]
    nb = norm(b); nbs = norm(rsc .* b)
    colnorm(A) = [norm(@view A[:, j]) for j in 1:size(A, 2)]
    nbc = colnorm(b); nbsc = colnorm(rsc .* b)
    res = Dict{String,Any}()
    res["blr_refine_steps"] = refine_steps
    for v in vars
        tl_size, eq, tl = v[1], v[2], v[3]; eta = length(v) >= 4 ? v[4] : Inf
        key = "blr_t$(tl_size)_$(eq ? "eq" : "raw")_$(tl)" * (isfinite(eta) ? "_eta$(eta)" : "")
        F = nothing
        try
            perm, ranges = blr_ordering(X, collect(1:m), tl_size)
            t = @elapsed F = blr_lu(Z, perm, ranges; tol=tl, equilibrate=eq, X=X, eta=eta)
            res[key * "_GB_CF64"] = round(16 * blr_entries(F) / 1e9; digits=3)
            res[key * "_ratio"] = round(blr_entries(F) / m^2; digits=4)
            res[key * "_factor_s"] = round(t; digits=1)
            # Step 0 is the plain solve; steps 1.. are refinement steps with the same factor.
            raw = Float64[]; eqr = Float64[]; rawc = Vector{Float64}[]; eqc = Vector{Float64}[]
            x = F \ b
            for s in 0:refine_steps
                s > 0 && (x .+= F \ (b - Z * x))
                r = Z * x - b; rs = rsc .* r
                push!(raw, norm(r) / nb); push!(eqr, norm(rs) / nbs)
                push!(rawc, colnorm(r) ./ nbc); push!(eqc, colnorm(rs) ./ nbsc)
            end
            res[key * "_rel_residual"] = raw[1]
            res[key * "_rel_residual_refined"] = raw[2]
            res[key * "_eq_residual"] = eqr[1]
            res[key * "_eq_residual_refined"] = eqr[2]
            res[key * "_rel_residual_steps"] = raw
            res[key * "_eq_residual_steps"] = eqr
            res[key * "_rel_residual_steps_per_rhs"] = rawc
            res[key * "_eq_residual_steps_per_rhs"] = eqc
            # Largest ratio of consecutive equilibrated residuals over all steps and right-hand sides:
            # < 1 means every observed step contracted for every right-hand side.
            res[key * "_eq_max_step_ratio"] = maximum(eqc[s+1][j] / max(eqc[s][j], floatmin())
                for s in 1:refine_steps for j in 1:nrhs)
        catch e
            e isa InterruptException && rethrow()
            res[key * "_error"] = string(nameof(typeof(e))) * ": " * first(sprint(showerror, e), 300)
        end
        F = nothing; GC.gc()
    end
    return res
end

"""
    hmat_border_format()

`BLAB_HMAT_BORDER_FORMAT`: `dense` (default) keeps the dense border block Z and its LU; `blr` forms Z by tile
columns into a block low-rank LU (hmat_blr.jl, issue #47) with `BLAB_HMAT_BORDER_BLR` = "tile:tol:eta:refine"
(default "1024:1e-8:inf:1"; eta `inf` = compress every off-diagonal tile, e.g. 3 keeps near tiles dense:
faster, more memory).
"""
function hmat_border_format()
    v = lowercase(get(ENV, "BLAB_HMAT_BORDER_FORMAT", "dense"))
    v in ("dense", "blr") || error("BLAB_HMAT_BORDER_FORMAT must be dense or blr (got $(repr(v))).")
    return Symbol(v)
end
# Every field is checked when read (#53 review): tile a positive integer, tol positive and finite, eta
# positive (finite or `inf`; NaN, -inf and 0 are rejected, so the report names the near rule that ran),
# refine a non-negative integer. An invalid value is an ArgumentError naming the variable and the field.
function hmat_border_blr_params()
    v = get(ENV, "BLAB_HMAT_BORDER_BLR", "1024:1e-8:inf:1")
    bad(what) = throw(ArgumentError("BLAB_HMAT_BORDER_BLR=$(repr(v)): $what (expected tile:tol:eta:refine, " *
                                    "e.g. 1024:1e-8:inf:1)"))
    f = split(v, ":")
    length(f) == 4 || bad("needs exactly four fields")
    tile = tryparse(Int, f[1]); (tile isa Int && tile > 0) || bad("tile must be a positive integer")
    tol = tryparse(Float64, f[2]); (tol isa Float64 && isfinite(tol) && tol > 0) || bad("tol must be positive and finite")
    eta = lowercase(f[3]) == "inf" ? Inf : tryparse(Float64, f[3])
    (eta isa Float64 && !isnan(eta) && eta > 0) || bad("eta must be positive or inf")
    refine = tryparse(Int, f[4]); (refine isa Int && refine >= 0) || bad("refine must be a non-negative integer")
    return (tile=tile, tol=tol, eta=eta, refine=refine)
end

hmat_z_probe_enabled() = get(ENV, "BLAB_HMAT_Z_PROBE", "0") in ("1", "true", "yes")
const HMAT_Z_PROBE = Dict{String,Any}[]
const HMAT_HEAPSNAP_DONE = Ref(false)

# The once-per-process marker is set only after the snapshot was written: a failed write (missing
# directory, full disk) is reported on stderr and does not use up the single attempt (#53, ChatGPT).
# A diagnostic never aborts the solve, so the error is reported and not rethrown.
function _hmat_take_heap_snapshot(snap::AbstractString)
    try
        @eval Main import Profile
        t = @elapsed Base.invokelatest(Main.Profile.take_heap_snapshot, snap; streaming=true)
        HMAT_HEAPSNAP_DONE[] = true
        println(stderr, "[hmat-mem] heap snapshot written to ", snap, " in ", round(t; digits=1), " s")
        return true
    catch err
        println(stderr, "[hmat-mem] heap snapshot FAILED for ", snap, ": ", sprint(showerror, err))
        return false
    end
end
const HMAT_BORDER_BLR_STATS = NamedTuple[]
const HMAT_Z_BLR_DONE = Ref(false)

"""
    hmat_z_blr_maybe_probe!(r, Z, S2, coordof) -> r

The BLR part of the Z probe callback. The variants are expensive (minutes each): once per process, i.e.
in the first warm-up frequency, with `BLAB_HMAT_Z_BLR_PROBE=1`, for every frequency with `=all`. Variants
from `BLAB_HMAT_Z_BLR_VARIANTS="tile:tol:eta,..."` (eta `inf` = no near-tile skip). An invalid setting is
recorded as `blr_variants_error` and does not use up the once-per-process probe; the once-marker is set
only after a completed probe.
"""
function hmat_z_blr_maybe_probe!(r::AbstractDict, Z, S2, coordof)
    blr = get(ENV, "BLAB_HMAT_Z_BLR_PROBE", "0")
    (blr == "all" || (blr in ("1", "true", "yes") && !HMAT_Z_BLR_DONE[])) || return r
    vs = try
        hmat_z_blr_parse_variants(get(ENV, "BLAB_HMAT_Z_BLR_VARIANTS", ""))
    catch e
        e isa ArgumentError || rethrow()
        r["blr_variants_error"] = sprint(showerror, e)
        return r
    end
    merge!(r, isnothing(vs) ? hmat_z_blr_probe(Z, S2, coordof) : hmat_z_blr_probe(Z, S2, coordof; variants=vs))
    HMAT_Z_BLR_DONE[] = true
    return r
end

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
every case. `device` is reported and selects the GPU package whose memory counters and pool reclaim the memory
log and the phase releases use (`device_pkg`, the package loaded with this file by default; never
consulted for `device="cpu"`). `batch`: right-hand sides that GMRES solves side by side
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
        solves=nothing, exterior_stats=nothing, memlog_buffer=nothing, device_pkg=_hmat_device_pkg(device),
        border_stats=HMAT_BORDER_BLR_STATS, z_probe_stats=HMAT_Z_PROBE)
    dev = String(device)
    release!(mlog, phase) = hmat_release_memory!(mlog, phase; device=dev, pkg=device_pkg)
    return context -> begin
        T = context.scalar_type
        # The coupled system stays Float64 (on the Metal backend too: entry_type only sets the precision of
        # the device entry kernel of the build, never of the stored blocks or of the solve).
        T === Float64 || error("The H-matrix BEM solver is validated with Float64 systems only (got $T).")
        bem = context.bem_mesh; prepared = context.prepared; k = context.wavenumber
        symmetry = context.symmetry_mode
        p1 = prepared.p1; dp0 = prepared.dp0; rule = prepared.rule
        # Records of this instance belong to this frequency only (an aborted earlier one is dropped).
        isnothing(memlog_buffer) || empty!(memlog_buffer)
        mlog = hmat_memlog_enabled() ? ((phase; extra...) -> hmat_memlog(memlog_buffer, phase; device=dev, device_pkg=device_pkg, k=k, extra...)) :
            nothing
        # The previous frequency's system was released by the driver, but its garbage is still on the
        # heap (Julia live 12.5 GB at the next frequency_start in the warm-up, issue #47): collect it
        # before this frequency's builds instead of stacking the new allocations on top of it.
        released = release!(mlog, "previous_frequency")
        # Baseline of the size balance below: the live Julia heap after a full GC, before this frequency's
        # builds (with BLAB_HMAT_RELEASE=0 the GC runs here, only while the log is on).
        baseline_live = if !isnothing(mlog)
            released.gc == "full" || GC.gc(true)
            Base.gc_live_bytes()
        else
            0
        end
        isnothing(mlog) || mlog("frequency_start"; bem_vertices=length(bem.vertices))
        t_op = @elapsed op = fmm_burton_miller_operator(bem, p1, dp0, k, rule;
            identity_p1_p1=prepared.identity_p1_p1, identity_p1_dp0=prepared.identity_p1_dp0,
            singular_order=context.singular_order, symmetry_mode=symmetry, eps=1e-10)
        isnothing(mlog) || mlog("operator_done")
        nB = length(bem.vertices)
        # The build runs in its own function, so its temporaries that nothing else references are garbage
        # once it returns (issue #47: built inline, the Metal build kept ~7 GB more live heap than the CPU
        # build until the hook returned). The data it returns (oracle, geometry, cluster tree, transforms,
        # H(A)) stay reachable for H(C) and the solves. It also ends one shared variable: inline, the
        # coordinate matrix and exterior_solve's result were the same captured `X` (PR #52 review). Same
        # calls, same order: same H(A) (h245 on Metal bit-identical to f2c04c6, live heap after H(A) unchanged).
        (o, g, root, transforms, HA, t_A) = _hmat_build_A(bem, p1, dp0, k, rule, op, symmetry, entry_type,
            todev, leaf, eta, tol)
        isnothing(mlog) || mlog("H_A_done"; H_A_entries=hstorage(HA))
        # Which objects hold the live heap right after the H(A) build (issue #47: 13.9 GB live after a
        # full GC, of which H(A) is about 2 GB). Base.summarysize walks the objects; only with the log on.
        # The five sizes are counted from each object separately, so data they share (the oracle keeps
        # op.correction, hmat_fast.jl) appear in more than one; the balance is the joint size `joint_GB`
        # (each object once) against the gain of the live heap over `baseline_live_GB` (after a full GC
        # at frequency start, before the builds; garbage of the builds is not yet collected here,
        # released_after_H_A follows).
        isnothing(mlog) || mlog("H_A_sizes"; op_GB=Base.summarysize(op) / 1e9,
            oracle_GB=Base.summarysize(o) / 1e9, geometry_GB=Base.summarysize(g) / 1e9,
            H_A_GB=Base.summarysize(HA) / 1e9, prepared_GB=Base.summarysize(prepared) / 1e9,
            joint_GB=Base.summarysize((op, o, g, HA, prepared)) / 1e9, baseline_live_GB=baseline_live / 1e9,
            live_gain_GB=(Int(Base.gc_live_bytes()) - Int(baseline_live)) / 1e9)
        release!(mlog, "H_A")
        # Opt-in diagnostic (issue #47): a Julia heap snapshot right after the H(A) release, once per process,
        # to find what keeps the Metal build's live surplus reachable. Only type statistics are read from it.
        snap = get(ENV, "BLAB_HMAT_HEAPSNAPSHOT", "")
        isempty(snap) || HMAT_HEAPSNAP_DONE[] || _hmat_take_heap_snapshot(snap)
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
            isnothing(mlog) || mlog("factorize_start"; system_order=size(rest, 1), rest_nnz=_hmat_stored(rest))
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
            isnothing(mlog) || mlog("H_C_done"; H_C_entries=hstorage(HC), flux_columns=length(cols))
            # The oracle and its device geometry serve the builds only (flux_operator_mul and
            # exterior_solve use op, H(A) and H(C)): let them go before the preconditioner's dense block.
            # Interface-flux columns' positions (centroid of their DP0 faces) for the opt-in Z probe.
            zprobe = nothing; zbuilder = nothing
            if hmat_z_probe_enabled() || hmat_border_format() === :blr
                cent = Dict(dofof[fc] => vec(sum(o.pts[1][fc], dims=2)) ./ size(o.pts[1][fc], 2)
                            for fc in eachindex(op.elements))
                coordof = Dict{Int,Vector{Float64}}()
                for (j, q) in enumerate(Qr)
                    rs = rowvals(flux)[nzrange(flux, j)]
                    isempty(rs) || (coordof[q] = sum(cent[r] for r in rs) ./ length(rs))
                end
                gset = Set(layout.gamma_range); acc = Dict{Int,Tuple{Vector{Float64},Int}}()
                for q in Qr
                    haskey(coordof, q) || continue
                    for p in nzrange(rest, q)
                        r = rowvals(rest)[p]
                        r in gset || continue
                        v, c = get(acc, r, (zeros(3), 0)); acc[r] = (v .+ coordof[q], c + 1)
                    end
                end
                for (r, (v, c)) in acc
                    coordof[r] = v ./ c
                end
                if hmat_border_format() === :blr
                    bp = hmat_border_blr_params()
                    zbuilder = (PSS, PSB, PBS, fa, S2) -> begin
                        m = length(S2); Xs = zeros(3, m); far = 0.0
                        for (i, d) in enumerate(S2)
                            haskey(coordof, d) && (Xs[:, i] .= coordof[d]; far = max(far, maximum(abs, coordof[d])))
                        end
                        for (i, d) in enumerate(S2)
                            haskey(coordof, d) || (Xs[:, i] .= 10 * (far + 1))
                        end
                        t = @elapsed (Bz, tm) = border_blr(PSS, PSB, PBS, fa, Xs; tile=bp.tile, tol=bp.tol,
                                                           eta=bp.eta, refine=bp.refine)
                        push!(border_stats, (border_blr_s=t, border_blr_GB=16 * blr_entries(Bz.F) / 1e9,
                            border_dense_GB=16 * m^2 / 1e9, tiles=length(Bz.F.ranges), tile=bp.tile, tol=bp.tol,
                            eta=isfinite(bp.eta) ? bp.eta : "inf", refine=bp.refine,   # JSON has no Inf
                            panel_batch=Int(tm["panel_batch"])))   # effective batch (capped by threads, UMFPACK)
                        isnothing(mlog) || mlog("border_blr_done"; seconds=round(t; digits=1),
                            GB=16 * blr_entries(Bz.F) / 1e9, (Symbol(k) => round(v; digits=1) for (k, v) in tm)...)
                        Bz
                    end
                end
                zprobe = !hmat_z_probe_enabled() ? nothing : (Z, S2) -> begin
                    r = hmat_z_probe(Z, S2, coordof; leaf=leaf, eta=eta)
                    hmat_z_blr_maybe_probe!(r, Z, S2, coordof)
                    push!(z_probe_stats, r)
                    isnothing(mlog) || mlog("z_probe"; (Symbol(k) => v for (k, v) in r)...)
                    println(stderr, "[hmat-zprobe] ", r)
                end
            end
            o = nothing; g = nothing
            release!(mlog, "H_C")
            t_P = @elapsed base = FmmCoupledSolve(op, rest, B, Qr, Mr, flux, motion; rtol=rtol, maxiter=maxiter,
                memlog=mlog, border_type=hmat_border_type(), z_probe=zprobe, border_builder=zbuilder)
            isnothing(mlog) || mlog("preconditioner_done"; B=length(base.B), S2=length(base.precond.S2))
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
            S = HMatCoupledSolve(base, HA, HC, colsdof, NamedTuple[], build, batch, mlog)
            base_ref[] = base
            isnothing(solves) || push!(solves, S)
            release!(mlog, "preconditioner")
            S
        end
        # A \ R for the interface radiation replay (`retain_interface_radiation`): GMRES on H(A) alone,
        # right-preconditioned with the near-field LU of A and row-scaled like the coupled solve.
        exterior_ref = Ref{Any}(nothing)
        exterior_solve = R -> begin
            if isnothing(exterior_ref[])
                An, _ = fmm_near_blocks(op)
                isnothing(mlog) || mlog("exterior_near_lu_start"; reuse=!isnothing(base_ref[]))
                # The coupled solve's preconditioner already holds lu(An) of the same near-field block
                # (fmm_near_blocks is deterministic for one operator): reuse it instead of a second copy.
                F = isnothing(base_ref[]) ? lu(An) : base_ref[].precond.fa
                exterior_ref[] = (F=F, D=Diagonal(1 ./ max.(vec(sqrt.(sum(abs2, An; dims=2))), floatmin(Float64))))
            end
            F = exterior_ref[].F; D = exterior_ref[].D
            isnothing(mlog) || mlog("exterior_solve_start"; rhs=size(R, 2))
            X, st = _hmat_batched_gmres(V -> D * _hmul_mat(HA, V), V -> F \ (D \ V), D * ComplexF64.(R);
                                        rtol=rtol, maxiter=maxiter, batch=batch, memlog=mlog)
            isnothing(mlog) || mlog("exterior_solve_done")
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
    records = NamedTuple[]         # this instance's memory log (BLAB_HMAT_MEMLOG=1), one frequency at a time
    borders = NamedTuple[]         # this instance's BLR border records (not the process-wide buffer, #53)
    zprobes = Dict{String,Any}[]   # this instance's Z-probe records
    kernel = hmatrix_device_kernel(device)
    hook = hmatrix_bem_solver(; options..., device=device, entry_type=kernel.entry_type, todev=kernel.todev,
                              solves=solves, exterior_stats=exterior, memlog_buffer=records,
                              border_stats=borders, z_probe_stats=zprobes)
    diagnostics = () -> begin
        # Only a frequency this instance started has records; the closing record carries its wavenumber.
        isempty(records) || hmat_memlog(records, "frequency_diagnostics"; device=device, k=records[end].k)
        isempty(solves) && isempty(exterior) && isempty(records) && isempty(borders) && isempty(zprobes) && return nothing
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
        if !isempty(borders)
            d["border_blr"] = [Dict{String,Any}(String(k) => v for (k, v) in pairs(r)) for r in borders]
            empty!(borders)
        end
        if !isempty(zprobes)
            d["z_probe"] = copy(zprobes)
            empty!(zprobes)
        end
        if !isempty(records)
            d["memlog"] = [Dict{String,Any}(String(k) => v for (k, v) in pairs(r)) for r in records]
            empty!(records)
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
