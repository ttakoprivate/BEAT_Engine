# Required CPU numerical extraction gate; no Boundary Lab imports or assets.
using Test, StaticArrays, LinearAlgebra

# This entrypoint deliberately runs the full references, regardless of ambient
# opt-in settings. Accelerator qualification has separate hardware gates.
ENV["BLAB_RUN_COUPLED_REFERENCE"] = "1"
ENV["BLAB_RUN_COUPLED_CUDA"] = "0"
ENV["BLAB_RUN_COUPLED_ROCM"] = "0"
ENV["BLAB_RUN_COUPLED_METAL"] = "0"
ENV["BLAB_COUPLED_QUADRATURE_ORDER"] = "1"
ENV["BLAB_COUPLED_SINGULAR_ORDER"] = "1"
cuda_available() = false
rocm_available() = false
metal_available() = false

include(joinpath(@__DIR__, "fixture_integrity_tests.jl"))
include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "cpu_refinement_tests.jl"))
include(joinpath(@__DIR__, "compiled_ground_contract_tests.jl"))
include(joinpath(@__DIR__, "source_ground_contract_tests.jl"))
include(joinpath(@__DIR__, "analytical_exterior_tests.jl"))
include(joinpath(@__DIR__, "scattering_assembly_tests.jl"))
include(joinpath(@__DIR__, "absorbed_power_tests.jl"))
include(joinpath(@__DIR__, "field_gradient_tests.jl"))
include(joinpath(@__DIR__, "coupled_solver_tests.jl"))
include(joinpath(@__DIR__, "coupled_condensed_tests.jl"))
include(joinpath(@__DIR__, "phasor_tests.jl"))
include(joinpath(@__DIR__, "axial_source_tests.jl"))

include(joinpath(@__DIR__, "interface_velocity_tests.jl"))
include(joinpath(@__DIR__, "deploy_mixed_rom_tests.jl"))

include(joinpath(@__DIR__, "thermoviscous_tests.jl"))
include(joinpath(@__DIR__, "thermoviscous_driver_tests.jl"))
include(joinpath(@__DIR__, "continuous_speaker_export_tests.jl"))
include(joinpath(@__DIR__, "continuous_rom_gate_tests.jl"))
