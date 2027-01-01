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
        @testset "Float32 border block of the preconditioner (issue #47)" begin
            nb, ns = 40, 30
            An = sparse(10.0I, nb, nb) + sprand(ComplexF64, nb, nb, 0.1)
            PBS = sprand(ComplexF64, nb, ns, 0.2); PSB = sprand(ComplexF64, ns, nb, 0.2)
            PSS = Matrix(sparse(5.0I, ns, ns) + sprand(ComplexF64, ns, ns, 0.3))
            B = collect(1:nb); S2 = collect(nb+1:nb+ns)
            P64 = BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, PSS, B, S2)
            P32 = BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, PSS, B, S2; factor_type=ComplexF32)
            @test eltype(P32.fz) == ComplexF32
            # A sparse ComplexF64 PSS (what FmmCoupledSolve hands over for Float32) gives the same factor.
            P32s = BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, sparse(PSS), B, S2; factor_type=ComplexF32)
            @test P32s.fz.factors == P32.fz.factors
            # The element type of PSS no longer chooses the precision (PR #51 review).
            @test eltype(BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, ComplexF32.(PSS), B, S2).fz) == ComplexF64
            @test_throws ArgumentError BeatEngineFmm.fmm_bordered_preconditioner(An, PBS, PSB, PSS, B, S2;
                                                                                  factor_type=ComplexF16)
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
        @testset "factor precision explicit, Float32 rounding after the subtraction (PR #51 review)" begin
            δ = 2.0^-26
            I2 = sparse(ComplexF64(1)I, 2, 2)
            # Case 1: ComplexF32 PSS, default precision. Z = [1 1; 1 1+δ] has determinant δ, exact in Float64.
            P = BeatEngineFmm.fmm_bordered_preconditioner(I2, I2, sparse(ComplexF64[0 -1; -1 -δ]),
                                                          ComplexF32.(Matrix(I2)), [1, 2], [3, 4])
            @test eltype(P.fz) == ComplexF64
            @test P \ ComplexF64[0, 0, 0, δ] == ComplexF64[1, -1, -1, 1]
            # Case 2: Float32 factor; the Schur pivot (1 + δ) - 1 = δ is exact in Float32 when the difference
            # is formed in Float64 first. Rounding PSS before the subtraction gave a zero pivot.
            one1 = sparse(ComplexF64[1;;])
            for factor_type in (ComplexF64, ComplexF32), pss in (ComplexF64[1 + δ;;], sparse(ComplexF64[1 + δ;;]))
                Q = BeatEngineFmm.fmm_bordered_preconditioner(one1, one1, one1, copy(pss), [1], [2];
                                                              factor_type=factor_type)
                @test eltype(Q.fz) == factor_type
                @test Q \ ComplexF64[0, δ] == ComplexF64[-1, 1]
            end
            # consume_pss with a Float32 factor leaves the ComplexF64 PSS untouched (no in-place reuse).
            pss = ComplexF64[1 + δ;;]
            BeatEngineFmm.fmm_bordered_preconditioner(one1, one1, one1, pss, [1], [2]; consume_pss=true,
                                                      factor_type=ComplexF32)
            @test pss == ComplexF64[1 + δ;;]
            # Case 3 (PR #51 review on 3b2a2d1): dense ComplexF32 An, PBS, PSB, PSS, all exact in Float32.
            # The Schur pivot (1 + 2u) - (1 + u)^2 = -2^-46 is lost when the near LU, the right-hand side or
            # the Schur product stay in Float32 (SingularException); in Float64 it is exact.
            u = 2.0^-23
            a32 = ComplexF32[1;;]; b32 = ComplexF32[1 + u;;]; d32 = ComplexF32[1 + 2u;;]
            # Exact solution for the right-hand side [0, -2^-46] (by hand: x2 = -2^-46 / pivot = 1,
            # x1 = -(1 + u) x2). A pivoted LU of the full 2x2 matrix is not exact here.
            ref = ComplexF64[-(1 + u), 1]
            @test ComplexF64[1 1+u; 1+u 1+2u] * ref == ComplexF64[0, -2.0^-46]
            for factor_type in (ComplexF64, ComplexF32), an in (a32, sparse(a32)), consume in (false, true)
                Q = BeatEngineFmm.fmm_bordered_preconditioner(an, b32, copy(b32), copy(d32), [1], [2];
                                                              factor_type=factor_type, consume_pss=consume)
                @test eltype(Q.fz) == factor_type
                @test Q \ ComplexF64[0, -2.0^-46] == ref
            end
            # ComplexF64 blocks are used as they are (no working copy).
            a64 = sparse(ComplexF64[1;;]); b64 = ComplexF64[1 + u;;]
            Q = BeatEngineFmm.fmm_bordered_preconditioner(a64, b64, b64, ComplexF64[1 + 2u;;], [1], [2])
            @test Q.PBS === b64 && Q.PSB === b64
        end
        @testset "sparse wrappers stay sparse, in-place log reports the real reuse (PR #51 review on 1fb3b7d)" begin
            # ChatGPT's case: adjoint/transpose of a sparse ComplexF32 diagonal block. Before the fix the working
            # copy was a dense 48x48 matrix (2304 slots for 48 entries).
            nb = 48
            D = spdiagm(0 => [ComplexF32(1 + 0.25j, 1 - 0.125j) for j in 1:nb])
            An = spdiagm(0 => [ComplexF64(2 + j / 8, 0.5) for j in 1:nb])
            PSB = spdiagm(0 => [ComplexF64(0.5, 0.25j / nb) for j in 1:nb])
            PSS = Matrix{ComplexF64}(spdiagm(0 => [ComplexF64(3 + j / 16, -0.75) for j in 1:nb]))
            for (name, op) in (("adjoint", adjoint), ("transpose", transpose))
                W = op(D)
                Q = BeatEngineFmm.fmm_bordered_preconditioner(An, W, PSB, copy(PSS), 1:nb, nb+1:2nb)
                @test Q.PBS isa SparseMatrixCSC{ComplexF64}
                @test nnz(Q.PBS) == nb
                @test Q.PBS == ComplexF64.(Matrix(W))          # conj/transpose kept, not just the pattern
                # Whole solution against a separately factored dense ComplexF64 matrix of the same system.
                M = [Matrix(An) ComplexF64.(Matrix(W)); Matrix(PSB) PSS]
                r = M * ComplexF64.(collect(1:2nb) .+ 0.5im)
                x = Q \ r
                xref = lu(M) \ r
                @test maximum(abs.(x .- xref) ./ abs.(xref)) < 1e-12
            end
            # ComplexF64 sparse wrappers are still used as they are.
            W64 = adjoint(SparseMatrixCSC{ComplexF64}(D))
            @test BeatEngineFmm.fmm_bordered_preconditioner(An, W64, PSB, copy(PSS), 1:nb, nb+1:2nb).PBS === W64
            # Log: pss_storage_reused is true only where Z really shares PSS's storage.
            one1 = sparse(ComplexF64[1;;])
            for factor_type in (ComplexF64, ComplexF32), pss in (ComplexF64[3;;], sparse(ComplexF64[3;;]),
                                                                  ComplexF32[3;;]), consume in (false, true)
                seen = NamedTuple[]
                logger = (phase; extra...) -> push!(seen, (; phase, extra...))
                p0 = copy(pss)
                BeatEngineFmm.fmm_bordered_preconditioner(one1, one1, one1, p0, [1], [2]; consume_pss=consume,
                                                          factor_type=factor_type, memlog=logger)
                rec = only(filter(x -> x.phase == "precond_Z_factored", seen))
                expected = consume && factor_type === ComplexF64 && pss isa Matrix{ComplexF64}
                @test rec.consume_pss_requested == consume
                @test rec.pss_storage_reused == expected
                @test (p0 != pss) == expected                  # PSS overwritten exactly when reused
            end
        end
        @testset "Float32 systems are rejected" begin
            hook = hmatrix_bem_solver()
            @test_throws ErrorException hook((bem_mesh=bem, prepared=nothing, wavenumber=1.0, singular_order=1,
                symmetry_mode=:off, scalar_type=Float32))
        end
    end
end
