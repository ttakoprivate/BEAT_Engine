module ContinuousRomGateTests
# Regression for issue #24: the continuous speaker ROM acceptance gate must see
# the coil current and use pointwise errors per output and excitation. Small
# linear model from ChatGPT's review of PR #19 (29.11.2026): the reduction drops a
# weakly excited interior pressure DOF; with voltage and back EMF nearly cancelling,
# the old norm-based gate passed (max 0.387 %) while the current error was 311.71 %.
using LinearAlgebra, SparseArrays, Test
# Explicit test impedances (1 N s/m, 1 ohm) and positive-time convention.
mechanical_impedance(d,w,rho,c) = 1.0
electrical_impedance(d,w) = 1.0
propagation_sign() = 1.0
neumann_scale(rho,w) = -im*rho*w
include(joinpath(@__DIR__, "..", "continuous_speaker_rom.jl"))

@testset "Continuous ROM gate sees coil current (issue #24)" begin
    f = 1.0; scale = -2pi*im
    surface = reshape([1.,0.2,0.001],3,1)
    full = (;K=Matrix(1.0I,3,3),M=zeros(3,3),loss=zeros(3,3),walls=[],
        gram=ones(1,1),trace=ones(1,1),flux=ones(1,1),surface,force=surface,
        bem_velocity=zeros(1,1),bem_force=zeros(1,1),drive=ones(1,1),drivers=[(;bl_n_per_a=1.)],rho=1.,c=343.)
    V,red = continuous_project(full,zeros(2,1),reshape([1.,0.],2,1),1)
    # Independently assembled unreduced interior, mechanical and electrical equations.
    L = ComplexF64[1 0 -scale*.2 0; 0 1 -scale*.001 0; -.2 -.001 1 -1; 0 0 1 1]
    p = reshape([(1-scale*(.2^2+.001^2))*(1-1e-6)-1e-6,1],1,2)
    u = reshape([1.,0.],1,2)
    X = L\vcat(zeros(2,2),p,u)
    v = X[3:3,:]; current = X[4:4,:]; field = vcat(p,X[1:2,:]); q = p-scale*v
    chambers = [(1:3,Matrix(1.0I,3,3))]

    control = continuous_response(full,f,p,u)
    @test control.internal ≈ X[1:2,:]
    @test control.v ≈ v
    @test control.current ≈ current
    @test control.q ≈ q

    row = continuous_check(red,V,(p,u,field,q,v,current),chambers,f)
    # The previously gated norms stay small; the current error is now visible.
    @test max(row.field_error,row.flux_error,row.velocity_error) < 0.01
    @test isapprox(row.current_error,3.11707448;rtol=1e-6)
    @test row.field_pointwise_error ≈ 1
    @test continuous_gate_error(row) > 0.01

    # Unreduced model against itself passes with all zero errors.
    exact = continuous_check(full,Matrix(1.0I,3,3),(p,u,field,q,v,current),chambers,f)
    @test continuous_gate_error(exact) < 1e-12
end

@testset "Pointwise errors and exact-zero references (review #29)" begin
    @test continuous_pointwise([1.0,2.0],[1.0,1.0]) == (1.0,0.0)
    @test continuous_pointwise([0.5im,1e-9],[1.0im,0.0]) == (0.5,1e-9)
    one_column(current, reference_current; kwargs...) = continuous_errors(ones(1,1), ones(1,1), ones(1,1),
        reshape(current,:,1), ones(1,1), ones(1,1), ones(1,1), reshape(reference_current,:,1),
        [(1:1,ones(1,1))], 1.0; kwargs...)
    # 0 A against 0 A passes.
    row = one_column([1000.0, 0.0], [1000.0, 0.0])
    @test isempty(row.zero_reference_undecided) && continuous_gate_error(row) == 0
    # 9 A where the reference is exactly 0 A: no tolerance borrowed from the 1000 A neighbour.
    row = one_column([1000.0, 9.0], [1000.0, 0.0])
    @test row.current_zero_abs_a == 9 && row.current_error == 0
    @test row.zero_reference_undecided == [(output="current", excitation=1)]
    @test continuous_gate_error(row) > 0.01 && isfinite(continuous_gate_error(row))
    # Only an explicit absolute tolerance in the output's unit accepts it.
    tolerance = (flux_pa_per_m=0.0, velocity_m_per_s=0.0, current_a=10.0)
    @test continuous_gate_error(one_column([1000.0, 9.0], [1000.0, 0.0]; zero_tolerance=tolerance)) == 0
    # An all-zero reference column: 5 A and 0.001 A are both undecided, finitely, not an abort.
    for residual in (5.0, 0.001)
        row = one_column([residual], [0.0])
        @test !isempty(row.zero_reference_undecided) && isfinite(continuous_gate_error(row))
        @test continuous_gate_error(row) > 0.01
    end
    # Non-finite candidate or reference values are rejected before any reduction.
    @test_throws "Nonfinite continuous ROM validation value in current" one_column([NaN], [0.0])
    @test_throws "Nonfinite continuous ROM validation value in current" one_column([1.0], [Inf])
    @test_throws "Nonfinite continuous ROM validation value in field" continuous_errors(fill(NaN,1,1),
        ones(1,1), ones(1,1), ones(1,1), ones(1,1), ones(1,1), ones(1,1), ones(1,1), [(1:1,ones(1,1))], 1.0)
    # Per-excitation values keep the column that failed.
    row = continuous_errors(ones(1,2), ones(1,2), ones(1,2), [1.0 2.0], ones(1,2), ones(1,2), ones(1,2), [1.0 1.0],
        [(1:1,ones(1,1))], 1.0)
    @test row.per_excitation.current_error == [0.0, 1.0] && row.current_error == 1
    # Request option parsing.
    @test continuous_zero_tolerance(Dict{String,Any}()) == CONTINUOUS_ZERO_TOLERANCE
    @test continuous_zero_tolerance(Dict("zero_abs_tolerance" => Dict("current_a" => 1e-6))).current_a == 1e-6
    @test_throws "Unknown" continuous_zero_tolerance(Dict("zero_abs_tolerance" => Dict("amps" => 1)))
    @test_throws "non-negative" continuous_zero_tolerance(Dict("zero_abs_tolerance" => Dict("current_a" => -1)))
end
end
