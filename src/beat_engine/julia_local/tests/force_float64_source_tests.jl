# BLAB_FORCE_FLOAT64 (#26, part 2): the source/legacy and deploy schemas of BeatEngineDriver.jl
# run only in Float32. With the switch on they must refuse the request instead of returning
# Float32 results under an FP64 promise; with the switch off nothing may change.
module ForceFloat64SourceTests
using Test
using ..BeatEngineCore
include(joinpath(@__DIR__, "..", "BeatEngineDriver.jl"))

const DEPLOY_SCHEMAS = ("boundary_lab_deploy_solve", "boundary_lab_deploy_rom",
                        "boundary_lab_deploy_microphone_sweep", "boundary_lab_deploy_field")

function with_switch(f, value)
    previous = get(ENV, BEAT_FORCE_FLOAT64_ENV, nothing)
    try
        value === nothing ? delete!(ENV, BEAT_FORCE_FLOAT64_ENV) : (ENV[BEAT_FORCE_FLOAT64_ENV] = value)
        return f()
    finally
        previous === nothing ? delete!(ENV, BEAT_FORCE_FLOAT64_ENV) : (ENV[BEAT_FORCE_FLOAT64_ENV] = previous)
    end
end

error_text(f) = try
    f()
    ""
catch exc
    sprint(showerror, exc)
end

@testset "BLAB_FORCE_FLOAT64 refuses the Float32-only source and deploy paths" begin
    @testset "guard" begin
        for schema in (DEPLOY_SCHEMAS..., "", "boundary_lab_solve")
            @test refuse_forced_float64_source_request(schema; force=false) === nothing
            text = error_text(() -> refuse_forced_float64_source_request(schema; force=true))
            @test occursin("BLAB_FORCE_FLOAT64=1", text)
            @test occursin("Float32", text)
            @test occursin("compiled driver", text)
            @test occursin(schema in DEPLOY_SCHEMAS ? "deploy schema" : "source/legacy", text)
        end
    end

    # Through the public entry point: the refusal comes before any request field is read, so an
    # otherwise invalid request shows which check fired.
    @testset "solve_request, switch $value" for value in ("1", "on", "true", "yes")
        for schema in (DEPLOY_SCHEMAS..., "")
            request = Dict{String,Any}("schema" => schema)
            text = with_switch(() -> error_text(() -> solve_request(request)), value)
            @test occursin("cannot honour it", text)
        end
    end

    @testset "switch off leaves the dispatch unchanged ($(repr(value)))" for value in (nothing, "0", "off")
        for schema in (DEPLOY_SCHEMAS..., "")
            request = Dict{String,Any}("schema" => schema)
            text = with_switch(() -> error_text(() -> solve_request(request)), value)
            @test !isempty(text)                  # the empty request still fails, ...
            @test !occursin("cannot honour it", text)  # ... but in the path itself, as before
        end
    end

    @testset "invalid switch value is an error, not a silent default" begin
        text = with_switch(() -> error_text(() -> solve_request(Dict{String,Any}("schema" => ""))), "maybe")
        @test occursin("Unsupported BLAB_FORCE_FLOAT64 value", text)
    end
end

end
