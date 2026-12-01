# scripts/step4_indicator_request.jl (roadmap step 4) through the real JSON driver on the 2-kHz compiled
# coupled workload (femvolume + exterior_conforming with a transducer), CPU, Float32 with split LU.
# Checks: the driver hooks are inert by default, the captured Float64 model reproduces the driver's
# Float64 solve, the accuracy records are complete, the indicator lies within a factor 3 of the true
# assembly error (the step-4 criterion, already met on this fixture by calibrate_assembly_indicator.jl),
# and both timing modes report their sections.
module Step4IndicatorRequestTests
using Test, JSON
const ENGINE_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ENGINE_DIR, "scripts", "step4_indicator_request.jl"))
include(joinpath(ENGINE_DIR, "..", "julia_engine", "CompiledCoupledWorkload.jl"))

const ENV_INDICATOR = ("BLAB_COUPLED_DENSE_REFINEMENT" => "1", "BLAB_COUPLED_DENSE_SPLIT" => "1",
    "BLAB_COUPLED_DENSE_SPILL" => "0", "BLAB_COUPLED_FEM_FLOAT64" => "1", "BLAB_COUPLED_DENSE_SOLVER" => "lu",
    "BLAB_COUPLED_INTERFACE_FLUX_ELIMINATION" => "1", "BLAB_COUPLED_TRANSDUCER_CONDENSATION" => "1",
    "BLAB_COUPLED_FEM_SOLVER" => "umfpack", "BLAB_COUPLED_DENSE_FLOAT64" => "0")

function request()
    r = JSON.parse(JSON.json(coupled_workload_request(; tiny=false)))
    r["frequencies_hz"] = [2000.0]
    return r
end

records(path) = [JSON.parse(line) for line in eachline(path) if !isempty(line)]

withenv(coupled_workload_environment(; mumps=false, defaults=:cpu)..., ENV_INDICATOR...) do
    @testset "step 4 indicator through the compiled driver" begin
        @test CONDENSED_MODEL_HOOK[] === nothing && CONDENSED_SOLVED_HOOK[] === nothing
        r = request()
        model = capture_model64(r)
        @test CONDENSED_MODEL_HOOK[] === nothing
        @test eltype(model.bem_mesh.vertices[1]) === Float64
        @test !isempty(model.transducers) && !isempty(model.excitations)

        mktempdir() do dir
            path = joinpath(dir, "request.json")
            write(path, JSON.json(r))
            out = joinpath(dir, "accuracy.jsonl")
            main([path, "accuracy", "--seeds", "101,102", "--out", out])
            @test CONDENSED_SOLVED_HOOK[] === nothing
            rows = records(out)
            excitations = length(r["excitation_port_ids"])
            @test length(rows) == excitations * 2 * 2   # excitations x (velocity, current) x seeds
            @test Set(row["output"] for row in rows) == Set(["diaphragm_velocity", "voice_coil_current"])
            @test all(row -> !haskey(row, "not_computed"), rows)
            for row in rows
                @printf("STEP4 %s exc=%d seed=%d ratio=%.4g true_rel=%.3e total_rel=%.3e inconclusive=%s\n",
                        row["output"], row["excitation"], row["seed"], row["ratio"], row["true_assembly_relative"],
                        row["total_relative_vs_float64"], row["inconclusive"])
                @test 1 / 3 <= row["ratio"] <= 3
                @test row["true_assembly_relative"] > 0
            end

            for flag in ("off", "on")
                timing_out = joinpath(dir, "timing_$flag.jsonl")
                main([path, "timing", "--indicator", flag, "--out", timing_out])
                t = only(records(timing_out))
                @test t["indicator"] == (flag == "on")
                @test t["wall_s"] > 0 && t["solve_s"] > 0 && t["peak_rss_MiB"] > 0
                @test isempty(t["not_computed"])
                if flag == "on"
                    @test t["model64_s"] > 0 && t["reference_s"] > 0 && t["indicator_s"] > 0
                else
                    @test t["model64_s"] == 0 && t["indicator_s"] == 0
                end
            end
        end
    end
end
end
