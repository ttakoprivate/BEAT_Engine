module AirOnlyPinnedTests
# Air-only requests must still match BEAT Engine v0.7.0 (c82bb7a) after the porous region work:
# interior P1/P2 tubes and the tiny coupled FEM-BEM workload (condensed and monolithic), each
# pinned to the first value, last value and sum of squares of every output array that c82bb7a
# produced. The pins hold to rounding, not to the bit: the coupled dense solves change in the
# last bits with the BLAS thread count, the CPU's BLAS kernels and upstream reorderings (about
# 4e-15 relative), so bit-identical digests failed off the reference machine. Any change to the
# physics or the assembly moves these values far beyond AIR_ONLY_RTOL.
using Test, LinearAlgebra
const ENGINE_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ENGINE_DIR, "BeatEngineCompiledDriver.jl"))
include(joinpath(ENGINE_DIR, "..", "julia_engine", "CompiledCoupledWorkload.jl"))
include(joinpath(@__DIR__, "porous_tube_helpers.jl"))  # also porous_reference.jl

# --- pinned requests (also used to regenerate the pins with the c82bb7a engine) ---
function air_only_pinned_requests()
    lossy = Dict{String,Any}("bulk_loss_factor" => 0.05)
    p1, _ = porous_tube_request(lossy, 20; length_m=0.1, frequencies=(400.0, 1700.0))
    p2, _ = porous_tube_request(Dict{String,Any}(), 8; length_m=0.1, frequencies=(400.0, 1700.0), order=2)
    minus = deepcopy(p1)
    minus["solver_options"]["phasor_convention"] = "exp(-i omega t)"
    coupled(condensed) = begin
        request = JSON.parse(JSON.json(coupled_workload_request(; tiny=true)))
        request["solver_options"]["precision"] = "float64"
        request["solver_options"]["static_condensation"] = condensed
        push!(request["outputs"], Dict("id" => "pressure", "quantity" => "fem_nodal_pressure",
            "target_ids" => [], "options" => Dict()))
        request
    end
    return ["interior P1 lossy air tube" => p1, "interior P1 tube, exp(-i omega t)" => minus,
            "interior P2 air tube" => p2, "coupled tiny condensed" => coupled(true),
            "coupled tiny monolithic" => coupled(false)]
end

"""
Per result and quantity, in order: frequency, quantity id, and the output array's first value,
last value and sum of squares, the array read as raw Float64 (complex values interleaved).
"""
air_only_summary(results) = [
    (Float64(result["freq_hz"]), String(quantity["id"]), values[1], values[end], sum(abs2, values))
    for result in results for quantity in result["quantities"]
    for values in (reinterpret(Float64, base64decode(quantity["values"]["content_base64"])),)]
# --- end pinned requests ---

# Produced by engine c82bb7a (v0.7.0) on Linux x86_64 (Julia 1.12, OpenBLAS, 2 Julia and 2 BLAS
# threads): include the c82bb7a BeatEngineCompiledDriver.jl and CompiledCoupledWorkload.jl, then
# porous_tube_helpers.jl and this file's pinned-request block, and print
# air_only_summary(solve_coupled_workload(request).results) per request. These values reproduce
# the SHA-256 digests this test pinned before (851b9d93..., d8e952dd..., 70fd3dae..., d4c14cff...,
# 4ab65b4c...).
const AIR_ONLY_GOLDEN = Dict(
    "interior P1 lossy air tube" => [
        (400.0, "pressure", -28.454364725753525, 619.5584281553703, 2.6977934449021306e7),
        (1700.0, "pressure", -4717.6453473245565, 1885.4189962289843, 1.0978737608432252e9),
    ],
    "interior P1 tube, exp(-i omega t)" => [
        (400.0, "pressure", -28.454364725753525, -619.5584281553703, 2.6977934449021306e7),
        (1700.0, "pressure", -4717.6453473245565, -1885.4189962289843, 1.0978737608432252e9),
    ],
    "interior P2 air tube" => [
        (400.0, "pressure", 0.0, 619.8124996885452, 4.920404339230952e7),
        (1700.0, "pressure", 0.0, 14805.83164881208, 1.8303674672791985e10),
    ],
    "coupled tiny condensed" => [
        (500.0, "ui:exterior-pressure", 0.15192164788031703, -0.07268293957727888, 0.046724329691806454),
        (500.0, "mechanical:diaphragm-velocity", -0.0061265397167563004, 0.0522627376353323, 0.002768928234040571),
        (500.0, "electrical:voice-coil-current", 0.8425636272651099, 0.10750059580130479, 0.7214698440877746),
        (500.0, "acoustic:interface-average-normal-velocity", 0.01021844317840733, -0.07888700563770319, 0.006327576239473355),
        (500.0, "pressure", -3.3674788064338, -2.2154476600435182, 3117.545828378238),
        (1000.0, "ui:exterior-pressure", 0.4084982368623414, -0.7542102616108738, 1.9446013898918053),
        (1000.0, "mechanical:diaphragm-velocity", -0.007606485766232077, 0.02408251559003878, 0.0006378261828563521),
        (1000.0, "electrical:voice-coil-current", 0.695557332403677, 0.32640595578910264, 0.5903408506351169),
        (1000.0, "acoustic:interface-average-normal-velocity", 0.22022037745979642, 0.16369925705530422, 0.07529446140899378),
        (1000.0, "pressure", 19.301360539224483, -67.92437737401603, 81281.93639101839),
    ],
    "coupled tiny monolithic" => [
        (500.0, "ui:exterior-pressure", 0.15192164788031579, -0.07268293957727896, 0.046724329691806094),
        (500.0, "mechanical:diaphragm-velocity", -0.006126539716756297, 0.05226273763533231, 0.0027689282340405724),
        (500.0, "electrical:voice-coil-current", 0.8425636272651099, 0.10750059580130479, 0.7214698440877746),
        (500.0, "acoustic:interface-average-normal-velocity", 0.010218443178407408, -0.07888700563770291, 0.006327576239473312),
        (500.0, "pressure", -3.3674788064338794, -2.215447660043587, 3117.5458283781736),
        (1000.0, "ui:exterior-pressure", 0.4084982368623401, -0.7542102616108748, 1.9446013898918146),
        (1000.0, "mechanical:diaphragm-velocity", -0.007606485766232072, 0.02408251559003878, 0.000637826182856352),
        (1000.0, "electrical:voice-coil-current", 0.695557332403677, 0.32640595578910264, 0.5903408506351169),
        (1000.0, "acoustic:interface-average-normal-velocity", 0.22022037745979736, 0.16369925705530386, 0.07529446140899407),
        (1000.0, "pressure", 19.30136053922446, -67.92437737401622, 81281.9363910187),
    ],
)

# Rounding moves the coupled outputs by up to about 4e-15 relative (BLAS thread count, CPU
# kernels); the bound leaves two orders of margin and still fails on any numerical change.
const AIR_ONLY_RTOL = 1e-12

"""Whether a summary entry matches its pin: the first and last value to AIR_ONLY_RTOL of the
array's norm, and the sum of squares to twice AIR_ONLY_RTOL."""
function matches_pin(entry, pinned)
    scale = sqrt(pinned[5])
    return isapprox(entry[3], pinned[3]; atol=AIR_ONLY_RTOL * scale) &&
           isapprox(entry[4], pinned[4]; atol=AIR_ONLY_RTOL * scale) &&
           isapprox(entry[5], pinned[5]; rtol=2AIR_ONLY_RTOL)
end

@testset "air-only outputs match v0.7.0 (c82bb7a) to rounding" begin
    for (name, request) in air_only_pinned_requests()
        summary = air_only_summary(solve_coupled_workload(request).results)
        pinned = AIR_ONLY_GOLDEN[name]
        @test (name, length(summary)) == (name, length(pinned))
        for (entry, pin) in zip(summary, pinned)
            @test (name, entry[1:2]..., matches_pin(entry, pin)) == (name, pin[1:2]..., true)
        end
    end
end

end # module
