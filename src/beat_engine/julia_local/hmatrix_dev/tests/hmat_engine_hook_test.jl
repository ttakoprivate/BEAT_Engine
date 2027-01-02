# Roadmap step 6, part 2: the H-matrix BEM solver (hmatrix_dev/hmat_engine_solver.jl) plugged into the
# engine hook `build_condensed_coupled_system(...; bem_solver=...)`, against the dense Float64 condensed
# path on the engine's test fixture (femvolume + exterior_conforming), for every output and excitation.
# Run from src/beat_engine/julia_local with FMM3D, Krylov, LinearMaps, KernelAbstractions, Adapt on
# JULIA_LOAD_PATH:
#   julia --project=. hmatrix_dev/tests/hmat_engine_hook_test.jl
# This is a contract and accuracy check on a small fixture, not an h343 qualification and not a
# performance measurement.
const JL_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(JL_ROOT, "src", "BeatEngineCore.jl")); using .BeatEngineCore
include(joinpath(JL_ROOT, "src", "BeatEngineCoupled.jl")); using .BeatEngineCoupled
include(joinpath(JL_ROOT, "tests", "coupled_condensed_test_setup.jl"))
include(joinpath(JL_ROOT, "src", "BeatEngineInterfaceRadiation.jl")); using .BeatEngineInterfaceRadiation
include(joinpath(JL_ROOT, "src", "BeatEngineFmm.jl")); using .BeatEngineFmm
include(joinpath(JL_ROOT, "hmatrix_dev", "hmat_engine_solver.jl"))
using Test, SparseArrays, LinearAlgebra
import Random
import JSON

# Pointwise complex relative error over nonzero reference entries; exact reference zeros separately
# as absolute error (same metric as tests/external_bem_solver_tests.jl, REVIEW-23-51d94c1).
function hook_pointwise_error(reference, candidate)
    r = ComplexF64.(vec(reference)); c = ComplexF64.(vec(candidate))
    length(r) == length(c) || error("Output lengths differ: $(length(r)) vs $(length(c)).")
    nz = .!iszero.(r)
    (relative=maximum(abs.(c[nz] .- r[nz]) ./ abs.(r[nz]); init=0.0),
     normwise=norm(c .- r) / max(norm(r), floatmin(Float64)),
     absolute_at_zero=maximum(abs.(c[.!nz]); init=0.0), zero_count=count(!, nz), scale=maximum(abs, r; init=0.0))
end

# Remainder column of `interface_radiation_traces` (total output minus the interface traces). It is a
# subtraction, so some reference entries are only its rounding residue. Report both scales
# (REVIEW-23-a2b222e): the pointwise complex relative error over all nonzero entries and the maximum
# absolute error in the output's unit. Acceptance splits the entries at `cancellation * total_scale`:
# entries at or above it are checked pointwise; entries below it (rounding residue and exact zeros) get
# a separate absolute bound against the total output's largest magnitude. Neither replaces the other.
function hook_remainder_error(reference, candidate, total_scale; cancellation=1e-12)
    r = ComplexF64.(vec(reference)); c = ComplexF64.(vec(candidate))
    length(r) == length(c) || error("Output lengths differ: $(length(r)) vs $(length(c)).")
    err = abs.(c .- r)
    nonzero = .!iszero.(r)
    # Exact zeros are never significant, also when total_scale == 0 (all-zero output, review N1).
    significant = nonzero .& (abs.(r) .>= cancellation * total_scale)
    return (relative=maximum(err[nonzero] ./ abs.(r[nonzero]); init=0.0),
            relative_significant=maximum(err[significant] ./ abs.(r[significant]); init=0.0),
            significant_count=count(significant), residue_count=count(nonzero .& .!significant),
            zero_count=count(!, nonzero), absolute=maximum(err; init=0.0),
            absolute_at_zero=maximum(err[.!nonzero]; init=0.0),
            absolute_residue=maximum(err[.!significant]; init=0.0), total_scale=total_scale)
end

function print_hook_remainder_error(io, label, e, unit)
    println(io, "  ", label, ": pointwise all nonzero ", e.relative, ", pointwise significant (", e.significant_count,
            " entries >= 1e-12 max|total|) ", e.relative_significant, ", max abs ", e.absolute, " ", unit,
            "; residue entries ", e.residue_count, ", exact zeros ", e.zero_count, ", max abs on residue/zeros ",
            e.absolute_residue, " ", unit, " (at zeros ", e.absolute_at_zero, " ", unit, "), max |total| ",
            e.total_scale, " ", unit)
end

const HOOK_OUTPUTS = (:fem_pressure, :bem_pressure, :bem_neumann, :interface_flux, :diaphragm_velocity, :voice_coil_current)
const HOOK_TOL = parse(Float64, get(ENV, "HMAT_TOL", "1e-6"))
# Acceptance bound for this fixture at HMAT_TOL=1e-6 and GMRES rtol 1e-9 (pointwise, every output).
const HOOK_BOUND = parse(Float64, get(ENV, "HMAT_HOOK_BOUND", "1e-4"))

@testset "remainder metric at zero scale (review N1, REVIEW-23-01ccb01)" begin
    z = hook_remainder_error(zeros(ComplexF64, 3), zeros(ComplexF64, 3), 0.0)
    @test z.relative_significant == 0.0 && z.significant_count == 0 && z.residue_count == 0 && z.zero_count == 3
    @test z.relative == 0.0 && z.absolute == 0.0 && z.absolute_residue == 0.0
    # Zero scale with a nonzero error at an exact zero: reported absolutely, never as NaN.
    w = hook_remainder_error(zeros(ComplexF64, 2), ComplexF64[0, 1e-15], 0.0)
    @test !isnan(w.relative_significant) && w.significant_count == 0 && w.absolute_at_zero == 1e-15
    # Exact zeros stay out of the significant set at a positive scale too.
    p = hook_remainder_error(ComplexF64[1, 0], ComplexF64[1, 0], 1.0)
    @test p.significant_count == 1 && p.zero_count == 1
end

with_baseline_cpu_coupled() do
    fem = load_gmsh41_volume(joinpath(CONDENSED_FIXTURE_ROOT, "femvolume.msh"), 0.001)
    bem = load_gmsh22_with_tags(joinpath(CONDENSED_FIXTURE_ROOT, "exterior_conforming.msh"), 0.001)
    imap = build_conforming_interface_map(fem, bem, physical_tag(fem, 2, "Interface"), 2)
    rtag = physical_tag(fem, 2, "Radiator")
    tr = ElectrodynamicTransducer{Float64}("component:test", [rtag], [1.0], [1], [-1.0], SVector(0.0, 0.0, 1.0),
        2.0, 1, 6.0, 0.0005, 7.0, 0.015, 0.0005, 1.0)
    build(f; extra...) = build_condensed_coupled_system(fem, bem, imap, f, 343.0, 1.21;
        quadrature_order=CONDENSED_QUADRATURE_ORDER, singular_order=CONDENSED_SINGULAR_ORDER, bem_backend=:cpu, extra...)
    velocity = (kind=:normal_velocity, radiator_tag=rtag, amplitude=ComplexF64(1, 0))
    voltage = (kind=:voltage, radiator_tag=0, transducer_index=1, amplitude=ComplexF64(1, 0))
    voltage_b = (kind=:voltage, radiator_tag=0, transducer_index=1, amplitude=ComplexF64(0.3, -0.7))
    cases = (
        (name="no transducer 500 Hz", f=500.0, transducers=ElectrodynamicTransducer{Float64}[], excitations=[velocity]),
        (name="transducer 700 Hz", f=700.0, transducers=[tr], excitations=[voltage, voltage_b]),
        (name="transducer 2000 Hz", f=2000.0, transducers=[tr], excitations=[voltage, voltage_b]),
    )
    @testset "H-matrix BEM solver in the engine hook (tol $(HOOK_TOL))" begin
        for case in cases
            @testset "$(case.name)" begin
                solves = HMatCoupledSolve[]
                dense = build(case.f; transducers=case.transducers)
                captured = Ref{Any}(nothing)
                hook = hmatrix_bem_solver(; tol=HOOK_TOL, rtol=1e-9, solves=solves)
                hsys = build(case.f; transducers=case.transducers,
                    bem_solver=ctx -> (h = hook(ctx); captured[] = (context=ctx, hook=h); h))
                try
                    @test hsys.bem_solver == :external
                    @test hsys.coupled_bem_assembly == :external
                    @test length(solves) == 1
                    S = only(solves)
                    @printf("  %s: n %d, H(A) storage %.3f of dense, H(C) %d columns %.3f of dense\n",
                        case.name, size(S, 1), S.build.storage_A, S.build.flux_columns, S.build.storage_C)
                    reference = solve_condensed_coupled_excitations(dense, case.excitations)
                    candidate = solve_condensed_coupled_excitations(hsys, case.excitations)
                    @test !isempty(S.stats) && all(s -> s.solved, S.stats)
                    for s in S.stats
                        @printf("    GMRES %d iterations, scaled relative residual %.2e\n", s.iterations, s.residual)
                    end
                    @test length(reference) == length(candidate) == length(case.excitations)
                    # flux_operator_mul (prescribed BEM normal data) against the dense operator C = -R.
                    ctx = captured[].context
                    ops = BeatEngineCoupledCondensed._assemble_condensed_bem_operators(
                        ctx.bem_mesh, ctx.prepared, ctx.wavenumber, ctx.singular_order)
                    _, R, _ = BeatEngineCoupledCondensed._combine_condensed_bem_operators!(ops, ctx.prepared, ctx.wavenumber)
                    ndp0 = size(R, 2)
                    Qtest = zeros(ComplexF64, ndp0, 3)
                    Qtest[1:3:end, 1] .= 1.0; Qtest[:, 2] .= range(-1, 1; length=ndp0) .* (0.4 - 0.9im)
                    Cq = captured[].hook.flux_operator_mul(Qtest); Cd = -Matrix(R) * Qtest
                    eC = norm(Cq .- Cd) / norm(Cd)
                    @printf("    flux_operator_mul vs dense C: normwise %.2e, zero column %s\n", eC, iszero(Cq[:, 3]))
                    @test eC < 1e-10
                    @test iszero(Cq[:, 3])
                    for (column, (r, c)) in enumerate(zip(reference, candidate))
                        checked = 0
                        for name in HOOK_OUTPUTS
                            hasproperty(r, name) && hasproperty(c, name) || continue
                            rv = getproperty(r, name); rv isa AbstractArray{<:Number} || continue
                            e = hook_pointwise_error(rv, getproperty(c, name)); checked += 1
                            @printf("    excitation %d %-19s pointwise %.2e  normwise %.2e%s\n", column, name,
                                e.relative, e.normwise,
                                e.zero_count > 0 ? @sprintf("  (%d exact zeros, max abs %.2e)", e.zero_count, e.absolute_at_zero) : "")
                            @test e.relative < HOOK_BOUND
                            @test e.absolute_at_zero <= HOOK_BOUND * max(e.scale, floatmin(Float64))
                        end
                        @test checked >= 4
                    end
                finally
                    release_condensed_coupled_system!(dense)
                    release_condensed_coupled_system!(hsys)
                end
            end
        end
        # REVIEW-23-5ea59ac: actual solves of prescribed BEM sources (with the driver in the system),
        # matrix right-hand sides with a zero column, and a forced GMRES failure.
        @testset "prescribed BEM sources, matrix RHS, forced non-convergence (700 Hz)" begin
            faces = length(bem.faces)
            prescribed = sparse([1, 2, faces], [1, 1, 2], [1.0, -0.5, 2.0], faces, 2)
            sources = [(kind=:normal_velocity, fem_boundary_tags=Int[], fem_boundary_weights=Float64[],
                        bem_source_index=1, amplitude=ComplexF64(1, 0)),
                       (kind=:normal_velocity, fem_boundary_tags=Int[], fem_boundary_weights=Float64[],
                        bem_source_index=2, amplitude=ComplexF64(-0.4, 0.9))]
            solves = HMatCoupledSolve[]
            dense = build(700.0; transducers=[tr], prescribed_bem_normal_velocity=prescribed)
            hsys = build(700.0; transducers=[tr], prescribed_bem_normal_velocity=prescribed,
                bem_solver=hmatrix_bem_solver(; tol=HOOK_TOL, rtol=1e-9, solves=solves))
            failing = HMatCoupledSolve[]
            hfail = build(700.0; transducers=[tr],
                bem_solver=hmatrix_bem_solver(; tol=HOOK_TOL, rtol=1e-9, maxiter=1, solves=failing))
            try
                reference = solve_condensed_coupled_excitations(dense, sources)
                candidate = solve_condensed_coupled_excitations(hsys, sources)
                @test all(s -> s.solved, only(solves).stats)
                for (column, (r, c)) in enumerate(zip(reference, candidate))
                    checked = 0
                    for name in HOOK_OUTPUTS
                        hasproperty(r, name) && hasproperty(c, name) || continue
                        rv = getproperty(r, name); rv isa AbstractArray{<:Number} || continue
                        e = hook_pointwise_error(rv, getproperty(c, name)); checked += 1
                        @printf("    BEM source %d %-19s pointwise %.2e  normwise %.2e%s\n", column, name,
                            e.relative, e.normwise,
                            e.zero_count > 0 ? @sprintf("  (%d exact zeros, max abs %.2e)", e.zero_count, e.absolute_at_zero) : "")
                        @test e.relative < HOOK_BOUND
                        @test e.absolute_at_zero <= HOOK_BOUND * max(e.scale, floatmin(Float64))
                    end
                    @test checked >= 6
                end
                # Matrix RHS: zero column stays exactly zero, the others reach the scaled residual.
                S = only(solves); n = size(S, 1); D = Diagonal(S.base.row_scale)
                r = ComplexF64.(sin.(1:n) .+ im .* cos.(0.7 .* (1:n)))
                R = hcat(r, zeros(ComplexF64, n), (0.3 - 0.7im) .* reverse(r))
                X = S \ R
                @test size(X) == size(R) && iszero(X[:, 2])
                for c in (1, 3)
                    res = norm(D * (_hmat_coupled_mul(S, X[:, c]) .- R[:, c])) / norm(D * R[:, c])
                    @printf("    matrix RHS column %d: scaled residual %.2e\n", c, res)
                    @test res <= 1e-8
                end
                @test vec(S \ r) ≈ X[:, 1] rtol = 1e-7
                # Forced failure: unconverged columns are reported, never returned as a solution.
                F = only(failing)
                err = try
                    F \ R; nothing
                catch e
                    e
                end
                @test err isa FmmNotConvergedError
                @test err.columns == [1, 3]
                @test length(err.residuals) == 2 && all(>(1e-9), err.residuals)
                @test size(err.iterates) == size(R) && iszero(err.iterates[:, 2])
                @test_throws FmmNotConvergedError solve_condensed_coupled_excitations(hfail, [voltage])
            finally
                release_condensed_coupled_system!(dense)
                release_condensed_coupled_system!(hsys)
                release_condensed_coupled_system!(hfail)
            end
        end
        # The tightest case at HMAT_TOL=1e-6 is the interface flux of BEM source 1 (pointwise ~7e-5 at an
        # entry of ~0.7 % of the output's maximum, normwise ~1e-6). It is H-matrix compression error, not
        # GMRES: tightening rtol 1e-9 -> 1e-12 leaves it unchanged, while the compression tolerance drives
        # it down (measured tol 1e-6: 7.0e-5, 1e-8: 5.7e-8, 1e-10: 1.1e-9 with rtol 1e-12). Guard that the
        # error converges with the H-matrix tolerance instead of sitting at a floor.
        @testset "interface flux of BEM source 1 converges with the H-matrix tolerance (700 Hz)" begin
            faces = length(bem.faces)
            prescribed = sparse([1, 2, faces], [1, 1, 2], [1.0, -0.5, 2.0], faces, 2)
            source = [(kind=:normal_velocity, fem_boundary_tags=Int[], fem_boundary_weights=Float64[],
                       bem_source_index=1, amplitude=ComplexF64(1, 0))]
            dense = build(700.0; transducers=[tr], prescribed_bem_normal_velocity=prescribed)
            errors = Dict{Float64,Float64}()
            try
                reference = only(solve_condensed_coupled_excitations(dense, source))
                for tol in (1e-6, 1e-8)
                    solves = HMatCoupledSolve[]
                    hsys = build(700.0; transducers=[tr], prescribed_bem_normal_velocity=prescribed,
                        bem_solver=hmatrix_bem_solver(; tol=tol, rtol=1e-12, maxiter=600, solves=solves))
                    try
                        candidate = only(solve_condensed_coupled_excitations(hsys, source))
                        @test all(s -> s.solved, only(solves).stats)
                        e = hook_pointwise_error(reference.interface_flux, candidate.interface_flux)
                        errors[tol] = e.relative
                        @printf("    BEM source 1 interface_flux, tol %.0e, rtol 1e-12: pointwise %.2e  normwise %.2e\n",
                            tol, e.relative, e.normwise)
                    finally
                        release_condensed_coupled_system!(hsys)
                    end
                end
            finally
                release_condensed_coupled_system!(dense)
            end
            @test errors[1e-6] < HOOK_BOUND
            @test errors[1e-8] < 1e-6
            @test errors[1e-8] < errors[1e-6] / 100
        end
        # Interface radiation replay (`retain_interface_radiation`) through the hook's exterior solve
        # (GMRES on H(A)) against the dense Float64 condensed replay, per interface source and excitation.
        @testset "interface radiation replay through H(A) (700 Hz)" begin
            faces = length(bem.faces)
            prescribed = sparse([1, 2, faces], [1, 1, 1], [1.0, -0.5, 2.0], faces, 1)
            excitations = [voltage, voltage_b, (kind=:normal_velocity, fem_boundary_tags=Int[], fem_boundary_weights=Float64[],
                           bem_source_index=1, amplitude=ComplexF64(-0.4, 0.9))]
            dense = build(700.0; transducers=[tr], prescribed_bem_normal_velocity=prescribed, retain_interface_radiation=true)
            stats = NamedTuple[]
            hsys = build(700.0; transducers=[tr], prescribed_bem_normal_velocity=prescribed, retain_interface_radiation=true,
                bem_solver=hmatrix_bem_solver(; tol=HOOK_TOL, rtol=1e-9, exterior_stats=stats))
            try
                @test hsys.interface_radiation_replay.backend == :external
                references = solve_condensed_coupled_excitations(dense, excitations)
                candidates = solve_condensed_coupled_excitations(hsys, excitations)
                for (column, (r, c)) in enumerate(zip(references, candidates))
                    n = length(r.interface_flux)
                    ranges = [1:2:n, 2:2:n]
                    t_ref = interface_radiation_traces(dense, r, ranges; include_other=true)
                    t_h = interface_radiation_traces(hsys, c, ranges; include_other=true)
                    @test size(t_h.pressure) == size(t_ref.pressure) == (length(r.bem_pressure), 3)
                    for source in axes(t_ref.pressure, 2)
                        if source == size(t_ref.pressure, 2)
                            # Remainder column: pointwise and absolute, see hook_remainder_error.
                            ep = hook_remainder_error(t_ref.pressure[:, source], t_h.pressure[:, source],
                                maximum(abs, r.bem_pressure))
                            en = hook_remainder_error(t_ref.normal_derivative[:, source], t_h.normal_derivative[:, source],
                                max(maximum(abs, r.bem_neumann), floatmin(Float64)))
                            print_hook_remainder_error(stdout, "replay excitation $column remainder pressure", ep, "Pa")
                            print_hook_remainder_error(stdout, "replay excitation $column remainder normal derivative", en, "Pa/m")
                            @test ep.relative_significant < HOOK_BOUND && en.relative_significant < HOOK_BOUND
                            @test ep.absolute_residue <= HOOK_BOUND * ep.total_scale
                            @test en.absolute_residue <= HOOK_BOUND * en.total_scale
                            continue
                        end
                        ep = hook_pointwise_error(t_ref.pressure[:, source], t_h.pressure[:, source])
                        en = hook_pointwise_error(t_ref.normal_derivative[:, source], t_h.normal_derivative[:, source])
                        @printf("    replay excitation %d source %d: pressure pointwise %.2e normwise %.2e; normal derivative pointwise %.2e%s\n",
                            column, source, ep.relative, ep.normwise, en.relative,
                            en.zero_count > 0 ? @sprintf(" (%d exact zeros, max abs %.2e Pa/m)", en.zero_count, en.absolute_at_zero) : "")
                        @test ep.relative < HOOK_BOUND && ep.absolute_at_zero <= HOOK_BOUND * max(ep.scale, floatmin(Float64))
                        @test en.relative < HOOK_BOUND && en.absolute_at_zero <= HOOK_BOUND * max(en.scale, floatmin(Float64))
                    end
                    @test t_h.reconstruction_error < HOOK_BOUND
                end
                @test !isempty(stats) && all(s -> s.solved && s.residual < 1e-8, stats)
                for s in stats
                    @printf("    exterior GMRES %d iterations, scaled relative residual %.2e\n", s.iterations, s.residual)
                end
                # A zero interface flux gives zero traces without a GMRES run.
                count_before = length(stats)
                c = first(candidates)
                zero_solution = merge(c, (interface_flux=zero.(c.interface_flux), bem_pressure=zero.(c.bem_pressure),
                    bem_neumann=zero.(c.bem_neumann)))
                @test iszero(norm(interface_radiation_traces(hsys, zero_solution, [1:2:length(c.interface_flux)]).pressure))
                @test all(s -> s.iterations == 0, stats[(count_before + 1):end])
            finally
                release_condensed_coupled_system!(dense)
                release_condensed_coupled_system!(hsys)
            end
        end
        @testset "per-phase memory log (issue #47)" begin
            buf = NamedTuple[]
            withenv("BLAB_HMAT_MEMLOG" => nothing) do
                hmat_memlog(buf, "off"; n=1)
            end
            @test isempty(buf)
            withenv("BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => "1") do
                hmat_memlog(buf, "on"; n=7, S2=3)
                hmat_memlog(nothing, "stderr only"; n=1)   # no buffer: nothing stored anywhere
            end
            r = only(buf)
            @test r.phase == "on" && r.n == 7 && r.S2 == 3
            @test r.julia_live_mb > 0 && r.maxrss_mb > 0
            (Sys.isapple() || Sys.islinux()) && @test r.footprint_mb > 0 && r.rss_mb > 0
            # CPU path: the device counters say "not applicable", not 0 (PR #50 review, point 1).
            @test r.device_backend == "cpu" && r.device_allocated_mb === nothing && r.device_reserved_mb === nothing
            @test r.device_allocated_status == "not_applicable" && r.device_reserved_status == "not_applicable"
        end
        @testset "device counters and release status stay distinguishable (PR #50 review)" begin
            # A measured 0 stays 0; `missing`/`nothing` (CUDA without the stream-ordered pool) is "unavailable";
            # a throwing query is "failed: ..."; none of them becomes the number 0.
            @test _hmat_device_counter(() -> 0) == (0.0, "ok")
            @test _hmat_device_counter(() -> 2 * 2^20) == (2.0, "ok")
            @test _hmat_device_counter(() -> missing) == (nothing, "unavailable")
            @test _hmat_device_counter(() -> nothing) == (nothing, "unavailable")
            v, st = _hmat_device_counter(() -> error("no driver"))
            @test v === nothing && startswith(st, "failed: ") && occursin("no driver", st)
            # Pool reclaim: done, not supported (no `reclaim`, e.g. Metal.jl 1.11.1), failed, CPU.
            okpkg = Module(:OkPool); Core.eval(okpkg, :(reclaim() = nothing))
            badpkg = Module(:BadPool); Core.eval(badpkg, :(reclaim() = error("reclaim broke")))
            nopkg = Module(:NoPool)
            @test _hmat_pool_reclaim!(okpkg) == "done"
            @test _hmat_pool_reclaim!(nopkg) == "not_supported"
            @test startswith(_hmat_pool_reclaim!(badpkg), "failed: ") && occursin("reclaim broke", _hmat_pool_reclaim!(badpkg))
            @test _hmat_pool_reclaim!(nothing) == "not_applicable"
            # The release record names what ran: full GC and the reclaim outcome as separate fields.
            seen = NamedTuple[]
            logger = (phase; extra...) -> push!(seen, (; phase, extra...))
            withenv("BLAB_HMAT_RELEASE" => nothing) do
                @test hmat_release_memory!(logger, "H_A") == (gc="full", sync="not_applicable", pool_reclaim="not_applicable", release_ok=true)
            end
            withenv("BLAB_HMAT_RELEASE" => "0") do
                @test hmat_release_memory!(logger, "H_C") == (gc="off", sync="off", pool_reclaim="off", release_ok=true)
                @test hmat_release_memory!(nothing, "H_C") == (gc="off", sync="off", pool_reclaim="off", release_ok=true)  # log off: no record
            end
            @test [(x.phase, x.gc, x.pool_reclaim) for x in seen] ==
                  [("released_after_H_A", "full", "not_applicable"), ("released_after_H_C", "off", "off")]
            # Through the JSON writer: the missing values are null, not 0.
            buf = NamedTuple[]
            withenv(() -> hmat_memlog(buf, "json"), "BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => nothing)
            js = JSON.json(only(buf))
            @test occursin("\"device_allocated_mb\":null", js) && occursin("\"device_allocated_status\":\"not_applicable\"", js)
        end
        @testset "counters and pool reclaim follow the instance's device, not the loaded package (PR #50 review)" begin
            # ChatGPT's case on 1c97ee7: CUDA loaded with the file, a CPU instance built afterwards. A test
            # module stands in for CUDA.jl: 2 MiB in use, 9 MiB reserved, and a call counter for reclaim().
            fake = Module(:FakeCuda)
            Core.eval(fake, quote
                const reclaims = Ref(0)
                used_memory() = 2 * 2^20
                cached_memory() = 9 * 2^20
                reclaim() = (reclaims[] += 1; nothing)
            end)
            @test _hmat_device_pkg("cpu") === nothing
            @test _hmat_device_backend("cuda64") == "cuda" && _hmat_device_backend("") == "cpu"
            @test_throws ArgumentError _hmat_device_backend("gpu")
            m = _hmat_device_memory("cpu", fake)
            @test m.device_backend == "cpu" && m.device_allocated_mb === nothing && m.device_reserved_mb === nothing
            @test m.device_allocated_status == m.device_reserved_status == "not_applicable"
            m = _hmat_device_memory("cuda", fake)
            @test m.device_backend == "cuda" && m.device_allocated_mb == 2.0 && m.device_reserved_mb == 9.0
            @test _hmat_device_memory("cuda64", fake).device_reserved_mb == 9.0
            m = _hmat_device_memory("metal", nothing)    # GPU device without its package: unavailable, not 0
            @test m.device_backend == "metal" && m.device_allocated_mb === nothing && m.device_allocated_status == "unavailable"
            withenv("BLAB_HMAT_RELEASE" => nothing) do
                @test hmat_release_memory!(nothing, "H_A"; device="cpu", pkg=fake) ==
                      (gc="full", sync="not_applicable", pool_reclaim="not_applicable", release_ok=true)
                @test fake.reclaims[] == 0
                @test hmat_release_memory!(nothing, "H_A"; device="cuda", pkg=fake) ==
                      (gc="full", sync="not_supported", pool_reclaim="done", release_ok=true)  # no synchronize in the stand-in
                @test fake.reclaims[] == 1
            end
            # Whole hook on the 700 Hz fixture with the log on: the CPU instance never queries or reclaims
            # the package it was handed; the same package on a "cuda" instance (CPU entries, todev=identity)
            # is the positive control.
            records_of(device) = begin
                fake.reclaims[] = 0
                buf = NamedTuple[]
                hsys = withenv("BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => nothing, "BLAB_HMAT_RELEASE" => nothing) do
                    build(700.0; transducers=[tr], bem_solver=hmatrix_bem_solver(; tol=HOOK_TOL, rtol=1e-9,
                        device=device, device_pkg=fake, memlog_buffer=buf))
                end
                release_condensed_coupled_system!(hsys)
                (buf, fake.reclaims[])
            end
            buf, calls = records_of("cpu")
            @test length(buf) >= 8
            @test all(r -> r.device_backend == "cpu" && r.device_allocated_mb === nothing && r.device_reserved_mb === nothing &&
                           r.device_allocated_status == "not_applicable" && r.device_reserved_status == "not_applicable", buf)
            released = [r for r in buf if startswith(r.phase, "released_after_")]
            @test [r.phase for r in released] == ["released_after_previous_frequency", "released_after_H_A", "released_after_H_C",
                                                  "released_after_preconditioner"]
            @test all(r -> r.pool_reclaim == "not_applicable" && r.sync == "not_applicable" && r.release_ok, released)
            @test calls == 0
            buf, calls = records_of("cuda")
            @test all(r -> r.device_backend == "cuda" && r.device_allocated_mb == 2.0 && r.device_reserved_mb == 9.0, buf)
            @test all(r -> r.pool_reclaim == "done", [r for r in buf if startswith(r.phase, "released_after_")])
            @test calls == 4
        end
        @testset "bordered preconditioner keeps dense inputs, with and without the log (PR #49 review)" begin
            # ChatGPT's case: dense 1x1 blocks, Schur value 2 - 1 * (1/2) * 1 = 1.5.
            dense_case() = (ComplexF64[2;;], ComplexF64[1;;], ComplexF64[1;;], ComplexF64[2;;], [1], [2])
            P = fmm_bordered_preconditioner(dense_case()...)
            @test P.fz \ ComplexF64[1.5] ≈ ComplexF64[1.0]
            seen = NamedTuple[]
            logger = (phase; extra...) -> push!(seen, (; phase, extra...))
            Pl = fmm_bordered_preconditioner(dense_case()...; memlog=logger)
            @test Pl.fz \ ComplexF64[1.5] ≈ ComplexF64[1.0]
            @test [x.phase for x in seen] == ["precond_near_lu_start", "precond_near_lu_done", "precond_Z_allocated",
                                              "precond_Z_formed", "precond_Z_factored"]
            @test seen[1].near_nnz == 1 && seen[1].near_order == 1
            # Sparse input: nnz of the stored entries.
            empty!(seen)
            Ps = fmm_bordered_preconditioner(sparse(ComplexF64[2 0; 0 3]), sparse(ComplexF64[1 1;]'), sparse(ComplexF64[1 0]),
                                             ComplexF64[2;;], [1, 2], [3]; memlog=logger)
            @test seen[1].near_nnz == 2
            @test Ps.fz \ ComplexF64[1.5] ≈ ComplexF64[1.0]
        end
        @testset "memory log belongs to one solver instance and frequency (PR #49 review)" begin
            broken_context(k) = (bem_mesh=bem, prepared=(p1=nothing, dp0=nothing, rule=nothing, identity_p1_p1=nothing,
                identity_p1_dp0=nothing), wavenumber=k, singular_order=1, symmetry_mode=:off, scalar_type=Float64)
            first_solver = hmatrix_external_bem_solver()
            withenv("BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => nothing) do
                @test_throws Exception first_solver.bem_solver(broken_context(41.25))  # aborts after frequency_start
                @test_throws Exception first_solver.bem_solver(broken_context(50.0))   # next frequency, same instance
            end
            # A fresh instance (log off, no solve of its own) reports nothing of the aborted builds.
            withenv("BLAB_HMAT_MEMLOG" => nothing) do
                @test hmatrix_external_bem_solver().diagnostics() === nothing
            end
            # The aborted instance keeps only its latest frequency, every record tagged with it.
            d = withenv(() -> first_solver.diagnostics(), "BLAB_HMAT_MEMLOG" => "1", "BLAB_HMAT_MEMLOG_GC" => nothing)
            @test [r["phase"] for r in d["memlog"]] == ["released_after_previous_frequency", "frequency_start", "frequency_diagnostics"]
            @test all(r -> r["k"] == 50.0, d["memlog"])
            withenv("BLAB_HMAT_MEMLOG" => nothing) do
                @test first_solver.diagnostics() === nothing   # handed out once, then forgotten
            end
        end
        @testset "dense border block without a sparse intermediate (issue #47)" begin
            A = sprand(ComplexF64, 60, 60, 0.2)
            for S in ([3, 7, 1, 59, 20], collect(10:40), Int[])
                @test BeatEngineFmm._dense_submatrix(A, S) == Matrix(A[S, S])
            end
        end
        @testset "Z compressibility probe (issue #47)" begin
            n = 600
            pts = [[cos(2pi * i / n), sin(2pi * i / n), 0.0] for i in 1:n]
            Z = [1 / (1 + 10 * norm(pts[i] - pts[j])) + (i == j) for i in 1:n, j in 1:n] .+ 0im
            S2 = collect(1001:1000 + n)
            coordof = Dict(1000 + i => pts[i] for i in 1:n - 5)   # five dofs without a position
            r = hmat_z_probe(Z, S2, coordof; leaf=32, eta=1.0)
            @test r["S2"] == n && r["geometric_dofs"] == n - 5 && r["other_dofs"] == 5
            @test r["admissible_blocks"] > 0 && r["probed_blocks"] == min(2000, r["admissible_blocks"])
            @test r["ratio_global_1.0e-6"] < 1 && r["ratio_global_1.0e-6"] <= r["ratio_global_1.0e-10"] <= 1
            # ChatGPT's counterexample (#47): full-rank admissible blocks must not look compressible because
            # of a narrow sketch.
            m = 64; D = Matrix{ComplexF64}(I, m, m)
            for α in (1.0, 1e-12)
                Zc = [2D α*D; α*D 2D]
                xyz = Dict(i => [i <= m ? i / m : 10 + (i - m) / m, 0.0, 0.0] for i in 1:2m)
                rc = hmat_z_probe(Zc, collect(1:2m), xyz; leaf=m, cap=8)
                @test rc["ratio_local_1.0e-8"] == 1.0
                @test rc["full_rank_blocks_local_1.0e-8"] == rc["probed_blocks"] == 2
                @test rc["probed_share_of_admissible"] == 1.0
            end
        end
        @testset "block low-rank LU of Z (issue #47)" begin
            n = 700
            P = [[cos(2pi * i / n), sin(2pi * i / n), 0.1 * i / n] for i in 1:n]
            Z = [i == j ? 3.0 + 0im : exp(im * 4 * norm(P[i] - P[j])) / (20 * norm(P[i] - P[j])) for i in 1:n, j in 1:n]
            X = reduce(hcat, P)
            perm, ranges = blr_ordering(X, collect(1:n), 96)
            @test sort(perm) == 1:n && length(ranges) > 3
            b = randn(ComplexF64, n, 2); x = lu(Z) \ b
            for tl in (1e-6, 1e-10)
                F = blr_lu(Z, perm, ranges; tol=tl)
                @test norm(F \ b - x) <= 1e3 * tl * norm(x)
                @test blr_entries(F) <= n^2
            end
            # Badly row-scaled copy: equilibration must keep the tile-pivoted LU accurate.
            Dr = [10.0^(6 * sin(i)) for i in 1:n]
            Zs = Dr .* Z; bs = Dr .* b
            Fe = blr_lu(Zs, perm, ranges; tol=1e-10, equilibrate=true)
            @test norm(Fe \ bs - x) <= 1e-6 * norm(x)
            r = hmat_z_blr_probe(Zs, collect(1:n), Dict(i => P[i] for i in 1:n - 3); nrhs=2,
                variants=((96, true, 1e-10), (96, false, 1e-8)))
            @test r["blr_t96_eq_1.0e-10_eq_residual_refined"] < 1e-8
            @test r["blr_t96_eq_1.0e-10_ratio"] <= 1 && haskey(r, "blr_t96_raw_1.0e-8_rel_residual")
            @test length(r["blr_t96_eq_1.0e-10_eq_residual_steps"]) == r["blr_refine_steps"] + 1 == 4
            @test r["blr_t96_eq_1.0e-10_eq_residual_steps"][2] == r["blr_t96_eq_1.0e-10_eq_residual_refined"]
            @test length(r["blr_t96_eq_1.0e-10_eq_residual_steps_per_rhs"][1]) == 2
        end
        @testset "BLR probe: tile/tols, failing variants, several refinement steps (ChatGPT review on #47)" begin
            # Exchange matrix [0 I8; I8 0] (kappa 1): the 8-tile diagonal blocks are exactly zero, so the
            # tile-pivoted LU of that variant throws; the 16-tile variant is one dense tile and exact.
            n = 16
            Zx = zeros(ComplexF64, n, n)
            for i in 1:8
                Zx[i, i + 8] = Zx[i + 8, i] = 1
            end
            cx = Dict(i => [Float64(i), 0.0, 0.0] for i in 1:n)
            rt = hmat_z_blr_probe(Zx, collect(1:n), cx; tile=8, tols=(1e-5,), nrhs=2)
            blr_keys = filter(k -> startswith(k, "blr_t"), collect(keys(rt)))
            @test !isempty(blr_keys) && all(k -> startswith(k, "blr_t8_eq_1.0e-5_"), blr_keys)
            @test_throws ArgumentError hmat_z_blr_probe(Zx, collect(1:n), cx; tile=8, tols=(1e-5,), variants=((8, true, 1e-5),))
            @test_throws ArgumentError hmat_z_blr_probe(Zx, collect(1:n), cx; tile=8)
            @test_throws ArgumentError hmat_z_blr_probe(Zx, collect(1:n), cx; tols=(1e-5,))
            @test_throws ArgumentError hmat_z_blr_probe(Zx, collect(1:n), cx; tile=8, tols=())
            rv = hmat_z_blr_probe(Zx, collect(1:n), cx; nrhs=2, variants=((8, true, 1e-5), (16, true, 1e-5)))
            @test haskey(rv, "blr_t8_eq_1.0e-5_error") && !haskey(rv, "blr_t8_eq_1.0e-5_rel_residual")
            @test !haskey(rv, "blr_t16_eq_1.0e-5_error")
            @test rv["blr_t16_eq_1.0e-5_rel_residual"] <= 1e-14
            # ChatGPT's 32x32 control matrix: the residual drops after one step and grows afterwards; the
            # probe must show this in the consecutive residuals instead of implying contraction.
            Zc = Matrix{ComplexF64}(I, 32, 32)
            for (j, p) in ((1, 31), (9, 31), (17, 40))
                Zc[j, j + 1] = Zc[j + 1, j] = 1
                Zc[j + 1, j + 1] = 1 + 2.0^(-p)
            end
            Zc[2, 10] = Zc[10, 2] = Zc[26, 18] = 2.0^(-30)
            cc = Dict(i => [Float64(i), 0.0, 0.0] for i in 1:32)
            Random.seed!(47)
            rc = hmat_z_blr_probe(Zc, collect(1:32), cc; nrhs=2, refine_steps=3, variants=((8, true, 1e-8),))
            k = "blr_t8_eq_1.0e-8"
            @test !haskey(rc, k * "_error")
            st = rc[k * "_eq_residual_steps"]
            @test length(st) == 4 && length(rc[k * "_eq_residual_steps_per_rhs"]) == 4
            @test st[2] < st[1] && st[3] > st[2]
            @test rc[k * "_eq_max_step_ratio"] > 1
        end
        @testset "border block Z as BLR from panels (issue #47)" begin
            nb, ns = 300, 400
            An = sparse(8.0I, nb, nb) + sprand(ComplexF64, nb, nb, 0.02)
            PBS = sprand(ComplexF64, nb, ns, 0.02); PSB = sprand(ComplexF64, ns, nb, 0.02)
            P = [[cos(2pi * i / ns), sin(2pi * i / ns), 0.0] for i in 1:ns]
            K = [i == j ? 0.0im : exp(im * 3 * norm(P[i] - P[j])) / (30 * norm(P[i] - P[j])) for i in 1:ns, j in 1:ns]
            PSS = sparse(Diagonal(fill(4.0 + 0im, ns))) + sparse(K .* (abs.(K) .> 0.05))
            fa = lu(An)
            Zd = Matrix(PSS) - PSB * (fa \ Matrix(PBS))
            X = reduce(hcat, P)
            Bz, tm = border_blr(PSS, PSB, PBS, fa, X; tile=64, tol=1e-10, refine=1)
            @test all(haskey(tm, k) for k in ("scaling_s", "panels_thread_s", "compress_and_panels_s", "factor_s"))
            r = randn(ComplexF64, ns, 3)
            @test norm(Bz \ r - Zd \ r) <= 1e-8 * norm(Zd \ r)
            @test eltype(Bz) == ComplexF64 && blr_entries(Bz.F) <= ns^2
            withenv("BLAB_HMAT_BORDER_FORMAT" => "blr", "BLAB_HMAT_BORDER_BLR" => "512:1e-9:3:2") do
                @test hmat_border_format() === :blr
                @test hmat_border_blr_params() == (tile=512, tol=1e-9, eta=3.0, refine=2)
            end
            withenv("BLAB_HMAT_BORDER_FORMAT" => nothing) do
                @test hmat_border_format() === :dense
            end
            withenv("BLAB_HMAT_BORDER_FORMAT" => "h") do
                @test_throws ErrorException hmat_border_format()
            end
        end
        @testset "BLR compression and probe settings (ChatGPT review on #47, 57161d2)" begin
            # 1. Rank 0 must pass the posterior check: singular values 1.05, 0.9, ... at abstol 1 (the sketch
            # can miss 1.05). Result: rank >= 1 or dense, never a dropped tile; error <= abstol either way.
            A = Matrix{ComplexF64}(Diagonal([1.05; fill(0.9, 127)]))
            for seed in (1, 7, 47, 181)
                Random.seed!(seed)
                c = _blr_compress(A, 1.0)
                err = isnothing(c) ? 0.0 : opnorm(A - c[1] * c[2]')
                @test err <= 1.0
                @test isnothing(c) || size(c[1], 2) >= 1
            end
            @test _blr_compress(zeros(ComplexF64, 128, 128), 1.0) !== nothing   # exact zero tile: rank 0
            # 2. Square tiles 65..81 (no room for the first sketch): direct SVD, low rank is kept.
            for w in (65, 80, 81, 82, 96)
                u = randn(ComplexF64, w); v = randn(ComplexF64, w)
                c1 = _blr_compress(u * v', 1e-10); c0 = _blr_compress(zeros(ComplexF64, w, w), 1e-10)
                @test c1 !== nothing && size(c1[1], 2) == 1 && norm(c1[1] * c1[2]' - u * v') <= 1e-8 * norm(u) * norm(v)
                @test c0 !== nothing && size(c0[1], 2) == 0
            end
            # 3. The raw residual sequence per right-hand side is returned as well.
            n = 16; Zi = Matrix{ComplexF64}(2I, n, n); ci = Dict(i => [Float64(i), 0.0, 0.0] for i in 1:n)
            ri = hmat_z_blr_probe(Zi, collect(1:n), ci; nrhs=2, refine_steps=2, variants=((8, true, 1e-8),))
            ks = "blr_t8_eq_1.0e-8_rel_residual_steps_per_rhs"
            @test length(ri[ks]) == 3 && length(ri[ks][1]) == 2
            @test maximum(ri[ks][1]) <= 1e-14
            # 4. Variant settings: exactly three fields, the bad entry named, the once-marker kept unused.
            @test hmat_z_blr_parse_variants("") === nothing
            @test hmat_z_blr_parse_variants("8:1e-8:inf,16:1e-7:5") == ((8, true, 1e-8, Inf), (16, true, 1e-7, 5.0))
            for bad in ("8:1e-8:inf,16:1e-7", "8:1e-8:inf:1", "x:1e-8:inf", "8:-1:inf", "8:1e-8:0", "0:1e-8:inf")
                e = try; hmat_z_blr_parse_variants(bad); nothing; catch err; err; end
                @test e isa ArgumentError
                @test e isa ArgumentError && occursin(repr(String(last(split(bad, ",")))), e.msg)
            end
            HMAT_Z_BLR_DONE[] = false
            withenv("BLAB_HMAT_Z_BLR_PROBE" => "1", "BLAB_HMAT_Z_BLR_VARIANTS" => "8:1e-8:inf,16:1e-7") do
                r1 = hmat_z_blr_maybe_probe!(Dict{String,Any}(), Zi, collect(1:n), ci)
                @test haskey(r1, "blr_variants_error") && occursin("16:1e-7", r1["blr_variants_error"])
                @test !HMAT_Z_BLR_DONE[]
            end
            withenv("BLAB_HMAT_Z_BLR_PROBE" => "1", "BLAB_HMAT_Z_BLR_VARIANTS" => "8:1e-8:inf,16:1e-7:5") do
                r2 = hmat_z_blr_maybe_probe!(Dict{String,Any}(), Zi, collect(1:n), ci)
                @test haskey(r2, "blr_t8_eq_1.0e-8_rel_residual") && haskey(r2, "blr_t16_eq_1.0e-7_eta5.0_rel_residual")
                @test HMAT_Z_BLR_DONE[]
                r3 = hmat_z_blr_maybe_probe!(Dict{String,Any}(), Zi, collect(1:n), ci)
                @test isempty(r3)
            end
            HMAT_Z_BLR_DONE[] = false
        end
        @testset "BLR border: vector RHS, oversized leaves, per-instance records, eta check (PR #53 review)" begin
            # 1. A single right-hand side keeps its shape through the refinement against the exact Z.
            nb, ns = 120, 160
            Random.seed!(53)
            An = sparse(8.0I, nb, nb) + sprand(ComplexF64, nb, nb, 0.03)
            PBS = sprand(ComplexF64, nb, ns, 0.03); PSB = sprand(ComplexF64, ns, nb, 0.03)
            Pt = [[cos(2pi * i / ns), sin(2pi * i / ns), 0.0] for i in 1:ns]
            K = [i == j ? 0.0im : exp(im * 3 * norm(Pt[i] - Pt[j])) / (30 * norm(Pt[i] - Pt[j])) for i in 1:ns, j in 1:ns]
            PSS = sparse(Diagonal(fill(4.0 + 0im, ns))) + sparse(K .* (abs.(K) .> 0.05))
            fa = lu(An); Zd = Matrix(PSS) - PSB * (fa \ Matrix(PBS))
            for refine in (0, 1, 2)
                Bz, _ = border_blr(PSS, PSB, PBS, fa, reduce(hcat, Pt); tile=32, tol=1e-10, refine=refine)
                for b in (randn(ComplexF64, ns), randn(ComplexF64, ns))
                    x = Bz \ b
                    @test x isa Vector{ComplexF64}
                    @test x ≈ vec(Bz \ reshape(b, :, 1))
                    xd = Zd \ b
                    @test maximum(abs.(x .- xd) ./ abs.(xd)) <= 1e-6
                end
                # The whole bordered preconditioner with the BLR builder: P \ b against the dense one.
                S = collect(nb+1:nb+ns); Bi = collect(1:nb)
                Pb = fmm_bordered_preconditioner(An, PBS, PSB, PSS, Bi, S; border_builder=(a...) -> Bz)
                Pd = fmm_bordered_preconditioner(An, PBS, PSB, Matrix(PSS), Bi, S)
                r = randn(ComplexF64, nb + ns)
                yb = Pb \ r; yd = Pd \ r
                @test yb isa Vector{ComplexF64} && maximum(abs.(yb .- yd) ./ abs.(yd)) <= 1e-6
                Rm = [r randn(ComplexF64, nb + ns)]
                @test _hmat_precond_ldiv(Pb, Rm)[:, 1] ≈ yb
            end
            # 2. A leaf of coincident positions wider than the tile is cut in index order: no panel and no
            # diagonal tile wider than `tile` (ChatGPT's cases: 256 equal points; 64 distinct + 192 equal).
            for (npts, ndistinct) in ((256, 0), (256, 64), (256, 256), (100, 0))
                X = zeros(3, npts)
                for i in 1:ndistinct
                    X[:, i] .= (cos(2pi * i / ndistinct), sin(2pi * i / ndistinct), 0.0)
                end
                X[:, ndistinct+1:end] .= 10.0
                perm, ranges = blr_ordering(X, collect(1:npts), 16)
                @test sort(perm) == collect(1:npts)
                # Normal leaves (<= max(8, tile ÷ 4) = 8 dofs) are still merged up to >= tile as before, so a
                # range is at most tile + 7 wide; the coincident block is cut into ranges of exactly `tile`.
                @test all(length(r) <= 16 + 7 for r in ranges) && first(ranges[1]) == 1 && last(ranges[end]) == npts
                ndistinct == 0 && @test all(length(r) == 16 for r in ranges[1:end-1]) && length(ranges[end]) <= 16
                @test all(last(ranges[i]) + 1 == first(ranges[i+1]) for i in 1:length(ranges)-1)
                widths = Int[]
                Zi = Matrix{ComplexF64}(I, npts, npts)
                F = blr_lu_panels(cols -> (push!(widths, length(cols)); Zi[:, cols]), npts, perm, ranges, ones(npts),
                                  ones(npts), sqrt(npts); tol=1e-8, X=X, eta=Inf)
                @test maximum(widths) <= 16 + 7 && sort(widths) == sort(length.(ranges))
                # Identity: off-diagonal tiles are rank 0, only the diagonal tiles are stored.
                @test blr_entries(F) == sum(length(r)^2 for r in ranges) <= (16 + 7) * npts
                ndistinct == 0 && @test blr_entries(F) <= 16 * npts
                b = randn(ComplexF64, npts); @test F \ b ≈ b
            end
            # The ordering for trees that split normally is unchanged: leaves merged up to `tile`.
            Xn = reduce(hcat, Pt)
            pn, rn = blr_ordering(Xn, collect(1:ns), 32)
            @test sort(pn) == collect(1:ns) && all(length(r) >= 32 for r in rn[1:end-1])
            # 3. BLAB_HMAT_BORDER_BLR: NaN, -inf, 0 and malformed fields are rejected when read.
            for bad in ("1024:1e-8:nan:1", "1024:1e-8:-inf:1", "1024:1e-8:0:1", "1024:1e-8:-3:1", "0:1e-8:inf:1",
                        "1024:nan:inf:1", "1024:inf:inf:1", "1024:-1e-8:inf:1", "1024:1e-8:inf:-1", "x:1e-8:inf:1",
                        "1024:1e-8:inf")
                withenv("BLAB_HMAT_BORDER_BLR" => bad) do
                    e = try; hmat_border_blr_params(); nothing; catch err; err; end
                    @test e isa ArgumentError && occursin(repr(bad), e.msg)
                end
            end
            withenv("BLAB_HMAT_BORDER_BLR" => "64:1e-8:INF:0") do
                @test hmat_border_blr_params() == (tile=64, tol=1e-8, eta=Inf, refine=0)
            end
            # 4. Two solver instances, real 500 Hz solves with eta 3 and 5: each reports only its own record,
            # in any read order; the process-wide buffer stays empty.
            empty!(HMAT_BORDER_BLR_STATS)
            s1 = hmatrix_external_bem_solver(; tol=HOOK_TOL, rtol=1e-9)
            s2 = hmatrix_external_bem_solver(; tol=HOOK_TOL, rtol=1e-9)
            withenv("BLAB_HMAT_BORDER_FORMAT" => "blr", "BLAB_HMAT_BORDER_BLR" => "64:1e-8:3:1") do
                build(500.0; bem_solver=s1.bem_solver)
            end
            withenv("BLAB_HMAT_BORDER_FORMAT" => "blr", "BLAB_HMAT_BORDER_BLR" => "64:1e-8:5:1") do
                build(500.0; bem_solver=s2.bem_solver)
            end
            @test isempty(HMAT_BORDER_BLR_STATS)
            d2 = s2.diagnostics(); d1 = s1.diagnostics()
            @test [r["eta"] for r in d2["border_blr"]] == [5.0]
            @test [r["eta"] for r in d1["border_blr"]] == [3.0]
            @test all(r -> r["panel_batch"] isa Integer && r["panel_batch"] >= 1, [d1["border_blr"]; d2["border_blr"]])
            @test s1.diagnostics() === nothing && s2.diagnostics() === nothing
        end
        @testset "Float32 border block of the preconditioner (issue #47)" begin
            nb, ns = 40, 30
            An = sparse(10.0I, nb, nb) + sprand(ComplexF64, nb, nb, 0.1)
            PBS = sprand(ComplexF64, nb, ns, 0.2); PSB = sprand(ComplexF64, ns, nb, 0.2)
            PSS = Matrix(sparse(5.0I, ns, ns) + sprand(ComplexF64, ns, ns, 0.3))
            B = collect(1:nb); S2 = collect(nb+1:nb+ns)
            P64 = BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, PSS, B, S2)
            P32 = BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, ComplexF32.(PSS), B, S2)
            @test eltype(P32.fz) == ComplexF32
            r = randn(ComplexF64, nb + ns); R = randn(ComplexF64, nb + ns, 3)
            @test norm(P32 \ r - P64 \ r) <= 1e-5 * norm(P64 \ r)
            @test norm(_hmat_precond_ldiv(P32, R) - _hmat_precond_ldiv(P64, R)) <= 1e-5 * norm(_hmat_precond_ldiv(P64, R))
            @test eltype(P32 \ r) == ComplexF64
            withenv("BLAB_HMAT_BORDER_PRECISION" => "float32") do
                @test hmat_border_type() == ComplexF32
            end
            withenv("BLAB_HMAT_BORDER_PRECISION" => nothing) do
                @test hmat_border_type() == ComplexF64
            end
            withenv("BLAB_HMAT_BORDER_PRECISION" => "half") do
                @test_throws ErrorException hmat_border_type()
            end
        end
        @testset "Float32 systems are rejected" begin
            hook = hmatrix_bem_solver()
            @test_throws ErrorException hook((bem_mesh=bem, prepared=nothing, wavenumber=1.0, singular_order=1,
                symmetry_mode=:off, scalar_type=Float32))
        end
    end
end

# ChatGPT review on 90f6bf6 (#53): diagnostic counter after the ACA release, panel bound for leaves of
# coincident positions up to `tile` dofs, and a failed heap snapshot that must not use up the attempt.
include(joinpath(JL_ROOT, "tests", "fmm_test_meshes.jl"))
@testset "#53 review 90f6bf6" begin
    # 0. hbuild_gpu (KernelAbstractions CPU backend) reports the admissible block count from the built
    # operator, not from the emptied ACA state list ("8 of 0" before).
    let mesh = _fmm_icosphere(0.1, 0), k = 2pi * 700 / 343
        p1 = build_p1_space(mesh); dp0 = build_dp0_space(mesh); rule = triangle_rule(Float64, 2)
        Ipp = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=:off)
        Ipd = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=:off)
        op = fmm_burton_miller_operator(mesh, p1, dp0, k, rule; identity_p1_p1=Ipp, identity_p1_dp0=Ipd,
                                        symmetry_mode=:off, eps=1e-10)
        pipe = Pipe(); local HA
        redirect_stderr(pipe) do
            (_, _, _, _, HA, _) = _hmat_build_A(mesh, p1, dp0, k, rule, op, :off, Float64, identity, 3, 1.0, 1e-8)
        end
        close(pipe.in); msg = read(pipe, String)
        m = match(r"needing exact near fixup: (\d+) of (\d+)", msg)
        @test m !== nothing && parse(Int, m[2]) == length(HA.lr) > 0 && parse(Int, m[1]) <= length(HA.lr)
    end
    # 1. Two groups of coincident positions (15 + 16 and 16 + 15 with tile 16, 63 + 64 with tile 64):
    # no range above the promised tile + max(8, tile ÷ 4) - 1, and the identity factor stays exact.
    for (tile, a, b) in ((16, 15, 16), (16, 16, 15), (64, 63, 64), (16, 9, 16), (16, 16, 16))
        npts = a + b; X = zeros(3, npts); X[1, a+1:end] .= 1
        maxw = tile + max(8, tile ÷ 4) - 1
        perm, ranges = blr_ordering(X, collect(1:npts), tile)
        @test sort(perm) == collect(1:npts) && all(length(r) <= maxw for r in ranges)
        @test all(last(ranges[i]) + 1 == first(ranges[i+1]) for i in 1:length(ranges)-1)
        widths = Int[]; Zi = Matrix{ComplexF64}(I, npts, npts)
        F = blr_lu_panels(cols -> (push!(widths, length(cols)); Zi[:, cols]), npts, perm, ranges, ones(npts),
                          ones(npts), sqrt(npts); tol=1e-8, X=X, eta=Inf)
        @test maximum(widths) <= maxw && blr_entries(F) <= maxw * npts
        B = randn(ComplexF64, npts, 2); @test F \ B == B
    end
    X = zeros(3, 31); X[1, 16:end] .= 1
    @test length.(blr_ordering(X, collect(1:31), 16)[2]) == [15, 16]
    # 3. A snapshot into a missing directory fails visibly and keeps the attempt; the next valid prefix writes.
    mktempdir() do dir
        HMAT_HEAPSNAP_DONE[] = false
        pipe = Pipe(); ok = redirect_stderr(pipe) do
            _hmat_take_heap_snapshot(joinpath(dir, "missing", "snap"))
        end
        close(pipe.in); msg = read(pipe, String)
        @test ok === false && !HMAT_HEAPSNAP_DONE[] && occursin("heap snapshot FAILED", msg)
        pre = joinpath(dir, "snap")
        @test redirect_stderr(devnull) do; _hmat_take_heap_snapshot(pre); end === true
        @test HMAT_HEAPSNAP_DONE[] && isfile(pre * ".nodes") && isfile(pre * ".metadata.json")
        HMAT_HEAPSNAP_DONE[] = false
    end
end

@testset "#53 review 18a214e: pivot across tiles" begin
    X = zeros(3, 31); X[1, 16:end] .= 1
    # An invertible Z (condition 1) whose needed pivot lies in the neighbouring tile (ChatGPT, review on
    # 18a214e): the build stops with BLRPivotError naming tile, range and the dense mode, instead of returning
    # non-finite factor entries; the panel bound [15, 16] is kept and the BLAS thread count restored.
    for d in (0.0, 1e-14, 0.25)
        Zx = Matrix{ComplexF64}(I, 31, 31); Zx[15:16, 15:16] = [d 1; 1 -d]
        perm, ranges = blr_ordering(X, collect(1:31), 16)
        @test length.(ranges) == [15, 16]
        nb = BLAS.get_num_threads()
        build() = blr_lu_panels(cols -> Zx[:, cols], 31, perm, ranges, ones(31), ones(31), norm(Zx);
                                tol=1e-8, X=X, eta=3.0)
        if d == 0
            e = try; build(); nothing; catch err; err; end
            @test e isa BLRPivotError && e.tile == 1 && e.range == 1:15 && e.info >= 1
            @test e.dofs == extrema(perm[1:15])
            msg = sprint(showerror, e)
            @test occursin("tile 1", msg) && occursin("BLAB_HMAT_BORDER_FORMAT=dense", msg)
        else
            F = build()
            @test all(t -> isnothing(t.dense) || all(isfinite, t.dense), F.tiles)
            B = [cis(j) for j in 1:31, _ in 1:1]; B[1] = 0
            @test all(isfinite, F \ B)
        end
        @test BLAS.get_num_threads() == nb && _BLR_BLAS_USERS[] == 0
    end
end

# BLAS thread count around BLR builds (ChatGPT, review on 64185db): a throwing panel callback and two
# overlapping successful builds both leave the caller's setting (4) in place.
if Threads.nthreads() > 1
    @testset "BLR border keeps the process BLAS thread count" begin
        nb_user = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(4)
            e = try
                blr_lu_panels(cols -> error("panel failed"), 2, [1, 2], [1:2], ones(2), ones(2), 1.0; tol=0.0)
                nothing
            catch err
                err
            end
            @test e !== nothing && occursin("panel failed", sprint(showerror, e)) && BLAS.get_num_threads() == 4 && _BLR_BLAS_USERS[] == 0
            build(panel) = blr_lu_panels(panel, 2, [1, 2], [1:2], ones(2), ones(2), 1.0; tol=0.0)
            entered = [Channel{Bool}(1) for _ in 1:2]
            resume = [Channel{Bool}(1) for _ in 1:2]
            make(i) = build() do cols
                put!(entered[i], true)
                take!(resume[i])
                Matrix{ComplexF64}(I, 2, 2)[:, cols]
            end
            a = @async make(1); take!(entered[1])
            b = @async make(2); take!(entered[2])
            @test BLAS.get_num_threads() == 1 && _BLR_BLAS_USERS[] == 2
            put!(resume[1], true); Fa = fetch(a)
            @test BLAS.get_num_threads() == 1          # b still builds
            put!(resume[2], true); Fb = fetch(b)
            @test BLAS.get_num_threads() == 4 && _BLR_BLAS_USERS[] == 0
            for F in (Fa, Fb)
                @test F \ ComplexF64[1 + im, 0] == ComplexF64[1 + im, 0]
            end
        finally
            BLAS.set_num_threads(nb_user)
        end
    end
end
