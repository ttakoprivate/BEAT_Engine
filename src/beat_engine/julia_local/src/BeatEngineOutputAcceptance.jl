"""
    BeatEngineOutputAcceptance

Acceptance of an output group (one polar arc, one set of field points, the driver quantities ...)
against the owner's criterion (issue #20 / #25): at most `main_db` (0.1 dB) level error against the
Float64 reference for points within `floor_db` (20 dB) of the group maximum, at most `null_db`
(1 dB) in the deeper nulls. Per excitation (a column).

Two uses:
- `offline_acceptance(candidate, reference)`: the true errors against a known reference (mask from
  the reference, as in the issue #20 evaluation).
- `online_acceptance(values, error_bound)`: from a componentwise absolute error bound of the
  computed values (Pa, m/s, A), without a reference. A point whose membership of the main region
  is not certain under the bound must meet the main criterion; a point whose bound is unknown (NaN)
  or as large as its value is not released (`missing` verdict = undetermined, never "pass").

The level error of one point with |p - p_ref| <= ε is at most `-20 log10(1 - ε/|p_ref|)` (the
decrease side is the larger one, issue #25 comment of ChatGPT); without the reference
`|p_ref| >= |p| - ε` gives `-20 log10(1 - ε/(|p| - ε))`.
"""
module BeatEngineOutputAcceptance

export offline_acceptance, online_acceptance, level_error_bound, normalized_group_error

const DEFAULT_MAIN_DB = 0.1
const DEFAULT_FLOOR_DB = 20.0
const DEFAULT_NULL_DB = 1.0

"""Largest level change in dB of a value with reference magnitude `reference` and error `error`."""
function level_error_bound(error::Real, reference::Real)
    (isnan(error) || isnan(reference)) && return NaN
    error >= reference && return Inf
    return -20 * log10(1 - error / reference)
end

"""`max_i ε_i / max_i |p_i|` per column: the group error normalized to the group maximum."""
normalized_group_error(error::AbstractMatrix, magnitude::AbstractMatrix) =
    [begin
         m = maximum(view(magnitude, :, j); init=0.0)
         e = maximum(view(error, :, j); init=0.0)
         any(isnan, view(error, :, j)) ? NaN : iszero(m) ? (iszero(e) ? 0.0 : Inf) : e / m
     end for j in axes(error, 2)]

_matrix(x::AbstractVector) = reshape(x, :, 1)
_matrix(x::AbstractMatrix) = x

"""
    offline_acceptance(candidate, reference; main_db, floor_db, null_db) -> NamedTuple

True errors of `candidate` (points × excitations) against `reference`. Per excitation:
`main_db_error` (largest level error in dB of the points within `floor_db` of the reference
maximum), `null_db_error` (same for the deeper points, excluding exact reference zeros),
`zero_reference_abs_error` (largest |candidate| where the reference is exactly 0), `normalized_error`
(max |Δ| / max |reference|), `max_relative_error` (largest pointwise complex relative error, so a
phase error stays visible), `main_points`, `pass` (both criteria met; `false` for non-finite values;
`missing` = undecided when a reference zero has a non-zero error and no `zero_abs_tolerance`, in the
unit of the values, is given).
"""
function offline_acceptance(candidate, reference; main_db=DEFAULT_MAIN_DB, floor_db=DEFAULT_FLOOR_DB,
                            null_db=DEFAULT_NULL_DB, zero_abs_tolerance=nothing)
    c = ComplexF64.(_matrix(candidate)); r = ComplexF64.(_matrix(reference))
    size(c) == size(r) || throw(DimensionMismatch("candidate $(size(c)) vs reference $(size(r))"))
    isempty(r) && throw(ArgumentError("no values to compare"))
    magnitude = abs.(r); delta = abs.(c .- r)
    k = size(r, 2)
    main_error = zeros(k); null_error = zeros(k); zero_abs = zeros(k); rel = zeros(k); count = zeros(Int, k)
    floor = 10^(-floor_db / 20)
    for j in 1:k
        M = maximum(view(magnitude, :, j); init=0.0)
        for i in axes(r, 1)
            a = magnitude[i, j]
            if iszero(a)
                zero_abs[j] = max(zero_abs[j], delta[i, j])
                continue
            end
            level = abs(20 * log10(abs(c[i, j]) / a))
            rel[j] = max(rel[j], delta[i, j] / a)
            if a >= floor * M
                main_error[j] = max(main_error[j], level); count[j] += 1
            else
                null_error[j] = max(null_error[j], level)
            end
        end
    end
    normalized = normalized_group_error(delta, magnitude)
    # non-finite values never pass; a non-zero error at an exact reference zero has no dB statement:
    # it passes only under an explicit absolute tolerance (same unit as the values), else undecided
    pass = Vector{Union{Missing,Bool}}(undef, k)
    for j in 1:k
        finite = all(isfinite, view(c, :, j)) && all(isfinite, view(r, :, j))
        dB_ok = finite && main_error[j] <= main_db && null_error[j] <= null_db
        pass[j] = !dB_ok ? false :
                  iszero(zero_abs[j]) ? true :
                  isnothing(zero_abs_tolerance) ? missing : zero_abs[j] <= zero_abs_tolerance
    end
    return (; main_db_error=main_error, null_db_error=null_error, zero_reference_abs_error=zero_abs,
            normalized_error=normalized, max_relative_error=rel, main_points=count, pass)
end

"""
    online_acceptance(values, error_bound; main_db, floor_db, null_db) -> NamedTuple

Release decision per excitation from a componentwise absolute error bound (same units as
`values`), without a reference. `released[j]` is `true` when the bound proves both criteria,
`false` when the bound is finite but does not prove them (recompute in Float64 suggested), and
`missing` when undetermined (unknown bound, or a point not resolved by its bound: ε_i >= |p_i|,
except an exact zero with a zero bound, which is resolved).
`false` is not a proof of failure. Also `main_db_bound`, `null_db_bound` (largest level bound in
each region; points not certainly in a null count to the main region), `normalized_error`
(max ε / max |p|) and `uncertain_points` (membership of the main region not certain).
"""
function online_acceptance(values, error_bound; main_db=DEFAULT_MAIN_DB, floor_db=DEFAULT_FLOOR_DB,
                           null_db=DEFAULT_NULL_DB)
    v = abs.(ComplexF64.(_matrix(values))); e = Float64.(_matrix(error_bound))
    size(v) == size(e) || throw(DimensionMismatch("values $(size(v)) vs bound $(size(e))"))
    isempty(v) && throw(ArgumentError("no values to judge"))
    any(x -> x < 0, e) && throw(ArgumentError("an error bound must not be negative"))
    k = size(v, 2); floor = 10^(-floor_db / 20)
    main_bound = zeros(k); null_bound = zeros(k); uncertain = zeros(Int, k)
    released = Vector{Union{Missing,Bool}}(undef, k)
    for j in 1:k
        if any(!isfinite, view(e, :, j)) || any(!isfinite, view(v, :, j))
            main_bound[j] = NaN; null_bound[j] = NaN; released[j] = missing; continue
        end
        M = maximum(view(v, :, j); init=0.0); E = maximum(view(e, :, j); init=0.0)
        # the reference maximum lies in [M - E, M + E]; |p_ref,i| in [|p_i| - ε_i, |p_i| + ε_i]
        undetermined = false
        for i in axes(v, 1)
            lower = v[i, j] - e[i, j]
            # an exact zero with an exact (zero) bound is proven: |p_ref,i| = 0, no level error
            # (REVIEW-27-80d5edb P2)
            bound = lower > 0 ? level_error_bound(e[i, j], lower) :
                    (iszero(v[i, j]) && iszero(e[i, j]) ? 0.0 : Inf)
            certainly_null = v[i, j] + e[i, j] < floor * (M - E)
            certainly_main = lower >= floor * (M + E)
            if certainly_null
                null_bound[j] = max(null_bound[j], bound)
            else
                certainly_main || (uncertain[j] += 1)
                main_bound[j] = max(main_bound[j], bound)
            end
            # a point whose value is not resolved by its bound cannot be judged
            isinf(bound) && (undetermined = true)
        end
        released[j] = undetermined ? missing : (main_bound[j] <= main_db && null_bound[j] <= null_db)
    end
    return (; released, main_db_bound=main_bound, null_db_bound=null_bound,
            normalized_error=normalized_group_error(e, v), uncertain_points=uncertain)
end

end
