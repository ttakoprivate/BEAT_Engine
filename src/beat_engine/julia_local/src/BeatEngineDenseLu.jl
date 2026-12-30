# Dense LU library switch: Julia's BLAS/LAPACK (OpenBLAS) or Apple Accelerate's ILP64 new-LAPACK
# getrf (macOS 13.3+). Included by BeatEngineCore before the dense solvers.
#
# `BLAB_DENSE_LU_LIBRARY`:
#   blas        (default) Julia's LAPACK, as before.
#   accelerate  Accelerate's getrf for host Float32/Float64/ComplexF32/ComplexF64 matrices; an error
#               when the entry point is missing.
#   auto        Accelerate only on chips with SME (M4 and later, `hw.optional.arm.FEAT_SME`), where
#               Accelerate uses the matrix unit that OpenBLAS cannot reach; Julia's LAPACK elsewhere.
#   metal       a pivoted dense LU on the Apple GPU, only for square host `Matrix{ComplexF32}` factored
#               with `dense_lu!(A; refined=true)`, i.e. the Float32 factor inside the FP64 refinement of
#               `RefinedDenseLU` / `SplitRefinedLU` (acceptance test and Float64 fallback). Every other
#               call (direct solves without refinement, other element types or shapes) keeps Julia's
#               LAPACK (#44 review). The GPU kernel is registered by the Metal
#               environment with `register_metal_dense_lu!`; without it the setting is an error, never a
#               silent CPU run. Port of the pivoted path of beat-metal-experimental (BumelantPZA,
#               commit 018f150, GPL-3.0), see issue #39.
# On an M1 Max (no SME) Accelerate's cgetrf measured 340-500 GFLOP/s against OpenBLAS's
# 520-570 GFLOP/s at n = 4096-24576, hence the default. Only the factorization changes library;
# the factors are an ordinary `LU` and every solve with them uses Julia's LAPACK.

const _ACCELERATE_GETRF = Dict{Symbol,Ptr{Cvoid}}()
const _ACCELERATE_GETRF_PID = Ref{Int}(0)
const _ACCELERATE_GETRF_LOCK = ReentrantLock()
const _SME_PRESENT = Ref{Tuple{Int,Bool}}((0, false))

_getrf_name(::Type{Float32}) = :sgetrf
_getrf_name(::Type{Float64}) = :dgetrf
_getrf_name(::Type{ComplexF32}) = :cgetrf
_getrf_name(::Type{ComplexF64}) = :zgetrf

# Pointers are looked up per process (a package image may carry stale ones from precompilation).
function _accelerate_getrf(::Type{T}) where {T}
    lock(_ACCELERATE_GETRF_LOCK) do
        if _ACCELERATE_GETRF_PID[] != getpid()
            empty!(_ACCELERATE_GETRF)
            if Sys.isapple() && Sys.ARCH === :aarch64
                handle = Base.Libc.Libdl.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate";
                    throw_error=false)
                if handle !== nothing
                    for S in (Float32, Float64, ComplexF32, ComplexF64)
                        name = string(_getrf_name(S), "\$NEWLAPACK\$ILP64")
                        symbol = Base.Libc.Libdl.dlsym(handle, name; throw_error=false)
                        symbol === nothing || (_ACCELERATE_GETRF[_getrf_name(S)] = symbol)
                    end
                end
            end
            _ACCELERATE_GETRF_PID[] = getpid()
        end
        return get(_ACCELERATE_GETRF, _getrf_name(T), C_NULL)
    end
end

function _sme_present()
    cached = _SME_PRESENT[]
    cached[1] == getpid() && return cached[2]
    present = false
    if Sys.isapple() && Sys.ARCH === :aarch64
        try
            present = strip(read(`sysctl -n hw.optional.arm.FEAT_SME`, String)) == "1"
        catch
            present = false
        end
    end
    _SME_PRESENT[] = (getpid(), present)
    return present
end

function _dense_lu_library_setting()
    raw = lowercase(strip(get(ENV, "BLAB_DENSE_LU_LIBRARY", "blas")))
    raw == "openblas" && return "blas"
    raw in ("blas", "accelerate", "auto", "metal") ||
        error("Unsupported BLAB_DENSE_LU_LIBRARY value: $raw. Expected blas, accelerate, auto, or metal.")
    return raw
end

# GPU factor for `BLAB_DENSE_LU_LIBRARY=metal`. Contract of the registered function `f(A)`:
# `A::Matrix{ComplexF32}` is square; on return `A` holds L (unit diagonal, not stored) and U in
# LAPACK getrf layout and `f` returns the LAPACK row-interchange vector (1-based, `ipiv[k] >= k`).
# The host derives `info` itself (first exactly zero pivot of U), so a zero last pivot is never
# reported as success, and keeps Julia's `check=true`/`check=false` semantics.
const _METAL_DENSE_LU = Ref{Any}(nothing)

"""
    register_metal_dense_lu!(f) -> previous

Register (or with `nothing` remove) the GPU factor used by `BLAB_DENSE_LU_LIBRARY=metal`; see the
contract above. Returns the previously registered function.
"""
function register_metal_dense_lu!(f)
    previous = _METAL_DENSE_LU[]
    _METAL_DENSE_LU[] = f
    return previous
end

# LAPACK `info` of a factored square matrix: index of the first exactly zero diagonal entry of U.
function _lu_zero_pivot_info(A::AbstractMatrix)
    for k in 1:minimum(size(A))
        iszero(A[k, k]) && return k
    end
    return 0
end

function _metal_dense_lu!(A::Matrix{ComplexF32}, check::Bool)
    f = _METAL_DENSE_LU[]
    f === nothing && error("BLAB_DENSE_LU_LIBRARY=metal, but no Metal dense LU is registered.")
    n = size(A, 1)
    ipiv = f(A)
    length(ipiv) == n || error("Metal dense LU returned $(length(ipiv)) pivots for order $n.")
    pivots = Vector{LinearAlgebra.BlasInt}(undef, n)
    for k in 1:n
        p = ipiv[k]
        k <= p <= n || error("Metal dense LU returned an invalid pivot ipiv[$k] = $p (order $n).")
        pivots[k] = p
    end
    # Non-finite factors are returned as they are, like LAPACK: the refinement callers test
    # `all(isfinite, factors)` and fall back to Float64.
    info = _lu_zero_pivot_info(A)
    factorization = LinearAlgebra.LU{ComplexF32,Matrix{ComplexF32},Vector{LinearAlgebra.BlasInt}}(
        A, pivots, LinearAlgebra.BlasInt(info))
    check && LinearAlgebra.checknonsingular(info)
    return factorization
end

"""
`"blas"`, `"accelerate"` or `"metal"`: the library `dense_lu!` uses for a square host matrix of element
type `T`. Throws for an invalid setting, for `accelerate` without Accelerate's entry point, and for
`metal` with `T == ComplexF32`, `refined=true` but no registered Metal dense LU. `refined=true` asks
for the factor of a refined solve; `metal` applies only there, every other call uses `"blas"`.
"""
function dense_lu_library(::Type{T}=ComplexF32; refined::Bool=false) where {T}
    setting = _dense_lu_library_setting()
    setting == "blas" && return "blas"
    if setting == "metal"
        (refined && T === ComplexF32) || return "blas"
        _METAL_DENSE_LU[] === nothing &&
            error("BLAB_DENSE_LU_LIBRARY=metal, but no Metal dense LU is registered (Metal environment not loaded).")
        return "metal"
    end
    T <: Union{Float32,Float64,ComplexF32,ComplexF64} || return "blas"
    available = _accelerate_getrf(T) != C_NULL
    if setting == "accelerate"
        available || error("BLAB_DENSE_LU_LIBRARY=accelerate, but Accelerate's new-LAPACK getrf is not available.")
        return "accelerate"
    end
    return available && _sme_present() ? "accelerate" : "blas"
end

"""
A diagnostic string for the dense LU library; never throws (`"unavailable: <reason>"`).
"""
function dense_lu_library_diagnostic(::Type{T}=ComplexF32; refined::Bool=false) where {T}
    try
        return dense_lu_library(T; refined=refined)
    catch exception
        return "unavailable: " * sprint(showerror, exception)
    end
end

"""
    dense_lu!(A; check=true, refined=false) -> LU

`lu!(A; check)` with the library chosen by `BLAB_DENSE_LU_LIBRARY` (see the file header). Matrices
that are not host `Matrix{<:BlasFloat}` always use `lu!`. Pass `refined=true` only where the caller
corrects the factor by FP64 refinement with an acceptance test and a Float64 fallback; only such
calls may use the `metal` library.
"""
dense_lu!(A::AbstractMatrix; check::Bool=true, refined::Bool=false) = lu!(A; check=check)

dense_lu!(A::Matrix{<:Union{Float32,Float64,ComplexF32,ComplexF64}}; check::Bool=true, refined::Bool=false) =
    first(dense_lu_with_library!(A; check=check, refined=refined))

"""
    dense_lu_with_library!(A; check=true, refined=false) -> (LU, library)

`dense_lu!` that also returns the library that computed the factor (`"blas"`, `"accelerate"`,
`"metal"`, or `"julia"` when the call was delegated to Julia's `lu!` for a matrix that is not a
strided BLAS matrix), for diagnostics that must name the factor's actual origin (#44 review).
"""
# Without a library choice: "blas" for strided BLAS element types (LAPACK getrf); for any other
# matrix (BigFloat, Hermitian/Symmetric wrappers, ...) Julia's `lu!` picks the implementation, which
# may be LAPACK or the generic LU, so the label is "julia" (delegated, origin not asserted; #44 review).
dense_lu_with_library!(A::AbstractMatrix; check::Bool=true, refined::Bool=false) =
    (lu!(A; check=check), _lu_origin(A))
_lu_origin(A::StridedMatrix{<:LinearAlgebra.BlasFloat}) = "blas"
_lu_origin(::AbstractMatrix) = "julia"

function dense_lu_with_library!(A::Matrix{T}; check::Bool=true, refined::Bool=false) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    if refined && T === ComplexF32 && size(A, 1) != size(A, 2) && _dense_lu_library_setting() == "metal"
        return lu!(A; check=check), "blas"   # the GPU factor is square only: rectangular stays on LAPACK
    end
    library = dense_lu_library(T; refined=refined)
    library == "metal" && return _metal_dense_lu!(A, check), "metal"
    library == "accelerate" || return lu!(A; check=check), "blas"
    symbol = _accelerate_getrf(T)
    m, n = size(A)
    ipiv = Vector{Int64}(undef, min(m, n))
    info = Ref{Int64}(0)
    ccall(symbol, Cvoid, (Ref{Int64}, Ref{Int64}, Ptr{T}, Ref{Int64}, Ptr{Int64}, Ref{Int64}),
          m, n, A, max(1, stride(A, 2)), ipiv, info)
    info[] < 0 && throw(ArgumentError("Accelerate getrf: invalid argument $(-info[])"))
    factorization = LinearAlgebra.LU{T,Matrix{T},Vector{Int64}}(A, ipiv, LinearAlgebra.BlasInt(info[]))
    check && LinearAlgebra.checknonsingular(info[])
    return factorization, "accelerate"
end
