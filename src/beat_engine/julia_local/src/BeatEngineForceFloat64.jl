module BeatEngineForceFloat64

export BEAT_FORCE_FLOAT64_ENV, beat_force_float64, beat_forced_precision

"""
`BLAB_FORCE_FLOAT64=1`: run the whole computation in FP64, whatever `solver_options.precision`
says (#26). Float32 stays the default; the switch is for reference runs and for hardware with
fast FP64.

Unset, `0`, `off`, `false` or `no` leave the request alone; `1`, `on`, `true` or `yes` force
FP64. Anything else is an error rather than a silent default.
"""
const BEAT_FORCE_FLOAT64_ENV = "BLAB_FORCE_FLOAT64"

# Float32 Krylov basis of the dense GMRES (`BeatEngineDenseSolve.BEAT_GMRES_KRYLOV_PRECISION_ENV`).
const _KRYLOV_PRECISION_ENV = "BLAB_BEAT_GMRES_KRYLOV_PRECISION"

function beat_force_float64(value::AbstractString=get(ENV, BEAT_FORCE_FLOAT64_ENV, ""))
    text = lowercase(strip(value))
    (isempty(text) || text in ("0", "off", "false", "no")) && return false
    text in ("1", "on", "true", "yes") && return true
    error("Unsupported $BEAT_FORCE_FLOAT64_ENV value: $(repr(value)). Expected 1/on or 0/off.")
end

"""
    beat_forced_precision(precision_name, backend; force=beat_force_float64(), krylov=ENV[...])
        -> (precision_name, backend, report)

Apply `BLAB_FORCE_FLOAT64` to a request's precision and BEM backend.

Without the switch the inputs come back unchanged and `report === nothing`. With it the precision
is `"float64"`, and

- **Metal** has no FP64: the backend becomes `:cpu`, announced on stderr and in `report`, never
  silently;
- **CPU, CUDA, ROCm** keep their backend. Their condensed paths only use a Float32 factor or
  Float32 FEM matrices when the scalar type is Float32 (`BLAB_COUPLED_DENSE_REFINEMENT`,
  `BLAB_COUPLED_FEM_FLOAT64`, the CUDA dense refinement), so `precision=float64` switches those
  stages off;
- an explicit Float32 Krylov basis (`BLAB_BEAT_GMRES_KRYLOV_PRECISION=f32`) contradicts the switch
  and is an error.

`report` lists the requested and effective precision and backend and the fallback reason; the
driver puts it into the diagnostics as `forced_float64`.
"""
function beat_forced_precision(precision_name::AbstractString, backend::Symbol;
                               force::Bool=beat_force_float64(),
                               krylov::AbstractString=get(ENV, _KRYLOV_PRECISION_ENV, ""),
                               announce::Bool=true)
    force || return String(precision_name), backend, nothing
    lowercase(strip(krylov)) in ("f32", "float32", "single") && error(
        "$BEAT_FORCE_FLOAT64_ENV=1 contradicts $_KRYLOV_PRECISION_ENV=$(strip(krylov)); unset one of them.",
    )
    effective_backend = backend == :metal ? :cpu : backend
    reason = backend == :metal ?
        "Metal has no FP64; $BEAT_FORCE_FLOAT64_ENV=1 runs the BEM on the CPU instead" : nothing
    announce && reason !== nothing && println(stderr, "BEAT: ", reason, ".")
    report = Dict{String,Any}(
        "switch" => BEAT_FORCE_FLOAT64_ENV,
        "requested_precision" => String(precision_name),
        "effective_precision" => "float64",
        "requested_backend" => String(backend),
        "effective_backend" => String(effective_backend),
        "backend_fallback_reason" => reason,
    )
    return "float64", effective_backend, report
end

end
