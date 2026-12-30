module RocmFieldGradientWorkerTests
using Test, LinearAlgebra, StaticArrays
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))
BeatEngineCore._require_rocm!()
include("retained_gradient_worker_checks.jl")
@testset "ROCM retained gradient requests" begin
    check_retained_gradients("rocm")
end
end
