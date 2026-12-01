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
            all_rows = records(out)
            manifest = only(row for row in all_rows if row["kind"] == "manifest")
            rows = [row for row in all_rows if row["kind"] == "entry"]
            excitations = length(r["excitation_port_ids"])
            @test manifest["excitations"] == excitations && manifest["seeds"] == [101, 102]
            @test manifest["drivers"] == Dict("diaphragm_velocity" => 1, "voice_coil_current" => 1)
            @test length(rows) == excitations * 2 * 2   # excitations x (velocity, current) x seeds

            # The total-error reference is the Float64 dense solution with the Float64 excitation, checked
            # against a separate Float64 driver solve (review of 01e7f49, finding 2).
            separate = Ref{Any}(nothing)
            CONDENSED_SOLVED_HOOK[] = point -> (separate[] = point.solutions)
            try
                solve_request_impl(variant(r, "float64"; backend="cpu"))
            finally
                CONDENSED_SOLVED_HOOK[] = nothing
            end
            for row in rows
                y = getproperty(separate[][row["excitation"]], Symbol(row["output"]))[row["driver"]]
                @test isapprox(complex(row["reference_re"], row["reference_im"]), y; rtol=1e-10)
            end
            @test Set(row["output"] for row in rows) == Set(["diaphragm_velocity", "voice_coil_current"])
            @test all(row -> !haskey(row, "not_computed"), rows)
            for row in rows
                @printf("STEP4 %s exc=%d seed=%d ratio=%.6g true_rel=%.6e total_rel=%.6e inconclusive=%s\n",
                        row["output"], row["excitation"], row["seed"], row["ratio"], row["true_assembly_relative"],
                        row["total_relative_vs_float64"], row["inconclusive"])
                @test 1 / 3 <= row["ratio"] <= 3
                @test row["true_assembly_relative"] > 0
            end

            for flag in ("off", "on")
                timing_out = joinpath(dir, "timing_$flag.jsonl")
                main([path, "timing", "--indicator", flag, "--repeat", "2", "--out", timing_out])
                sweeps = records(timing_out)
                @test [t["sweep"] for t in sweeps] == [1, 2]
                for t in sweeps
                    @test t["indicator"] == (flag == "on")
                    @test t["wall_s"] > 0 && t["solve_s"] > 0 && t["peak_footprint_MiB"] > 0
                    @test t["footprint_metric"] == (Sys.isapple() ? "phys_footprint" : "VmRSS")
                    @test t["repeat"] == 2 && t["frequency_hz"] == 2000.0
                    @test isempty(t["not_computed"])
                    if flag == "on"
                        @test t["model64_s"] > 0 && t["reference_s"] > 0 && t["indicator_s"] > 0 && t["capture_s"] > 0
                    else
                        @test t["model64_s"] == 0 && t["indicator_s"] == 0
                    end
                end
            end
        end
    end
end
end
