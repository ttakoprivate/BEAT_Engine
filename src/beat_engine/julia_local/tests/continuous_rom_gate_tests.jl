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

@testset "Pointwise errors and exact-zero references" begin
    @test continuous_pointwise([1.0,2.0],[1.0,1.0]) == (1.0,0.0)
    @test continuous_pointwise([0.5im,1e-9],[1.0im,0.0]) == (0.5,1e-9)
    est = ComplexF64[1 0; 1 0]; ref = ComplexF64[1 0; 0 0]
    # q has an exact-zero entry with a 1 Pa/m error in column 1 (scale 1): gated.
    row = continuous_errors(ones(1,2),est,ones(1,2),ones(1,2),ones(1,2),ref.+[0 1; 0 0],ones(1,2),ones(1,2),
        [(1:1,ones(1,1))],1.0)
    @test row.flux_zero_abs_pa_per_m == 1
    @test row.zero_reference_error == 1
    @test continuous_gate_error(row) >= 1
    # An all-zero reference column with a nonzero estimate is rejected, not an error.
    row = continuous_errors(ones(1,1),ones(1,1),ones(1,1),fill(1e-3,1,1),ones(1,1),ones(1,1),ones(1,1),
        zeros(1,1),[(1:1,ones(1,1))],1.0)
    @test isfinite(row.zero_reference_error) && row.zero_reference_error > 1
    @test row.current_zero_abs_a == 1e-3
end
end
