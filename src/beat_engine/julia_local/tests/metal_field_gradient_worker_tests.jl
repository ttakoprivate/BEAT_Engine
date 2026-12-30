module MetalFieldGradientWorkerTests
using Test, LinearAlgebra, StaticArrays
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))
BeatEngineCore._require_metal!()
include("retained_gradient_worker_checks.jl")
@testset "METAL retained gradient requests" begin
    check_retained_gradients("metal")
end
end
