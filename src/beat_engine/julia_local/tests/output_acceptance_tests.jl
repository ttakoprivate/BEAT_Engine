# Issue #25 a): acceptance of an output group against the owner's criterion (0.1 dB within 20 dB of
# the group maximum, 1 dB in deeper nulls), offline against a reference and online from a bound.
isdefined(@__MODULE__, :BeatEngineOutputAcceptance) ||
    include(joinpath(@__DIR__, "..", "src", "BeatEngineOutputAcceptance.jl"))
using .BeatEngineOutputAcceptance
using Test, Random

@testset "level error bound: the decrease side (ChatGPT, issue #25)" begin
    # M = 1, p_ref = 0.1, |Δ| = 0.00115: the '+' formula gives 0.0993 dB, the true decrease 0.1005 dB
    @test 20log10(1 + 10 * 0.00115) < 0.1 < level_error_bound(0.00115, 0.1)
    @test level_error_bound(0.00115, 0.1) ≈ -20log10((0.1 - 0.00115) / 0.1)
    # the release limit 1.1e-3 of the normalized error holds at the -20 dB edge
    @test level_error_bound(1.1e-3, 0.1) < 0.1
    cutoff = (1 - 10^(-0.1 / 20)) / 10
    @test cutoff ≈ 0.001144690534 rtol = 1e-9
    @test level_error_bound(0.2, 0.1) == Inf
    @test isnan(level_error_bound(NaN, 1.0))
end

@testset "offline: masks, nulls, exact zeros, phase" begin
    reference = ComplexF64[1.0, 0.5im, 0.1, 0.01, 0.0]
    candidate = copy(reference)
    candidate[2] *= 10^(0.05 / 20)            # +0.05 dB in the main region
    candidate[4] *= 10^(-0.5 / 20)            # -0.5 dB in a -40 dB null
    candidate[5] = 1e-6                       # exact reference zero: reported in Pa, not in dB
    r = offline_acceptance(candidate, reference)
    @test r.main_db_error[1] ≈ 0.05 rtol = 1e-9
    @test r.null_db_error[1] ≈ 0.5 rtol = 1e-9
    @test r.zero_reference_abs_error[1] == 1e-6
    @test r.main_points[1] == 3                # 1, 0.5 and 0.1 (exactly -20 dB counts as main)
    @test ismissing(r.pass[1])                 # the 1e-6 Pa at the reference zero: undecided
    @test offline_acceptance(candidate, reference; zero_abs_tolerance=1e-5).pass == [true]
    # a phase flip at equal level: 0 dB but complex relative error 2 stays visible
    flipped = offline_acceptance(-reference[1:3], reference[1:3])
    @test flipped.main_db_error[1] < 1e-12 && flipped.max_relative_error[1] ≈ 2
    # two excitations, the second fails in the main region
    both = offline_acceptance(hcat(candidate, reference .* 1.02), hcat(reference, reference);
                              zero_abs_tolerance=1e-5)
    @test both.pass == [true, false]
    @test both.normalized_error[2] ≈ 0.02
end

@testset "online: released only when the bound proves the criterion" begin
    values = ComplexF64[1.0, 0.5, 0.1, 0.001]
    # tiny bound: released
    r = online_acceptance(values, fill(1e-6, 4))
    @test r.released == [true]
    @test r.main_db_bound[1] < 0.1 && r.null_db_bound[1] < 1
    # unknown bound at one point: undetermined, never released
    @test ismissing(online_acceptance(values, [1e-6, NaN, 1e-6, 1e-6]).released[1])
    # a deep null not resolved by its bound: undetermined
    @test ismissing(online_acceptance(values, [1e-6, 1e-6, 1e-6, 2e-3]).released[1])
    # bound too large for 0.1 dB in the main region: not released (Float64 suggested)
    r = online_acceptance(values, [1e-6, 0.01, 1e-6, 1e-6])
    @test r.released == [false]
    # a point at the -20 dB edge whose membership the bound leaves open counts to the main region
    edge = ComplexF64[1.0, 0.1]
    r = online_acceptance(edge, [1e-3, 1e-3])
    @test r.uncertain_points[1] == 1
    @test r.main_db_bound[1] ≈ level_error_bound(1e-3, 0.1 - 1e-3)
end

@testset "online bound is never below the true level error (random groups)" begin
    rng = MersenneTwister(25)
    for trial in 1:200
        n = rand(rng, 5:40)
        reference = randn(rng, ComplexF64, n) .* exp10.(-3 .* rand(rng, n))
        epsilon = 10.0^(-rand(rng, 2:6)) * maximum(abs, reference) .* rand(rng, n)
        candidate = reference .+ epsilon .* cis.(2pi .* rand(rng, n))
        truth = offline_acceptance(candidate, reference)
        online = online_acceptance(candidate, epsilon)
        ismissing(online.released[1]) && continue
        # whatever region the true mask puts a point in, its true level error is below the online
        # bound of the region the online mask (main when uncertain) puts it in
        @test truth.main_db_error[1] <= online.main_db_bound[1] * (1 + 1e-12)
        online.released[1] && @test truth.pass[1]
    end
end

@testset "REVIEW-27-628d6e4 P3: invalid bounds, exact reference zeros, non-finite values" begin
    @test_throws ArgumentError online_acceptance([1.0], [-0.1])
    @test_throws ArgumentError online_acceptance(Float64[], Float64[])
    @test ismissing(online_acceptance([1.0, NaN], [1e-6, 1e-6]).released[1])
    @test ismissing(online_acceptance([1.0, 0.5], [1e-6, Inf]).released[1])
    # 10 Pa at an exact reference zero: no dB statement, undecided without an absolute tolerance
    r = offline_acceptance([1.0, 10.0], [1.0, 0.0])
    @test ismissing(r.pass[1]) && r.zero_reference_abs_error[1] == 10
    @test offline_acceptance([1.0, 10.0], [1.0, 0.0]; zero_abs_tolerance=1e-3).pass == [false]
    @test offline_acceptance([1.0, 1e-4], [1.0, 0.0]; zero_abs_tolerance=1e-3).pass == [true]
    @test offline_acceptance([NaN], [1.0]).pass == [false]
    # REVIEW-27-80d5edb P2: an exact zero with a zero bound is resolved, not undetermined
    r = online_acceptance([1.0, 0.0], [0.0, 0.0])
    @test r.released == [true] && r.null_db_bound[1] == 0
    @test online_acceptance([1.0, 0.0], [1e-6, 0.0]).released == [true]
    # a zero with a non-zero bound stays unresolved
    @test ismissing(online_acceptance([1.0, 0.0], [1e-6, 1e-9]).released[1])
    @test_throws ArgumentError offline_acceptance(Float64[], Float64[])
    # per excitation: candidate [1, -1] against [1, 1] as two excitations gives 0 and 2 separately
    split = offline_acceptance([1.0 -1.0], [1.0 1.0])
    @test split.max_relative_error == [0.0, 2.0]
end
