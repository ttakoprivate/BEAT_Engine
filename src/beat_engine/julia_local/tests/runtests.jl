include(joinpath(@__DIR__, "deploy_cpu_tests.jl"))
include(joinpath(@__DIR__, "compiled_workload_tests.jl"))
include(joinpath(@__DIR__, "compiled_driver_closure_tests.jl"))
include(joinpath(@__DIR__, "speaker_rom_retained_layout_tests.jl"))
include(joinpath(@__DIR__, "field_output_points_tests.jl"))
include(joinpath(@__DIR__, "field_output_batch_tests.jl"))
include(joinpath(@__DIR__, "regular_quadrature_default_tests.jl"))
using Test
using StaticArrays
using LinearAlgebra

include(joinpath(@__DIR__, "contract_tests.jl"))
include(joinpath(@__DIR__, "exterior_impedance_matrix_tests.jl"))
include(joinpath(@__DIR__, "exterior_transducer_tests.jl"))
include(joinpath(@__DIR__, "exterior_transducer_symmetry_tests.jl"))
include(joinpath(@__DIR__, "exterior_transducer_precision_tests.jl"))
include(joinpath(@__DIR__, "force_float64_tests.jl"))
include(joinpath(@__DIR__, "worker_cleanup_tests.jl"))
include(joinpath(@__DIR__, "deploy_rhs_policy_tests.jl"))
include(joinpath(@__DIR__, "exterior_rhs_policy_tests.jl"))
include(joinpath(@__DIR__, "fixture_integrity_tests.jl"))
include(joinpath(@__DIR__, "metal_coupled_host_tests.jl"))

include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "force_float64_source_tests.jl"))
include(joinpath(@__DIR__, "near_correction_rule_independence.jl"))
include(joinpath(@__DIR__, "compiled_ground_contract_tests.jl"))
include(joinpath(@__DIR__, "source_ground_contract_tests.jl"))

const CUDA_MODULE = try
    @eval import CUDA
    CUDA
catch
    nothing
end

cuda_available() = CUDA_MODULE !== nothing && CUDA_MODULE.functional()

const AMDGPU_MODULE = try
    @eval import AMDGPU
    AMDGPU
catch
    nothing
end

rocm_available() = AMDGPU_MODULE !== nothing &&
                   AMDGPU_MODULE.functional() &&
                   AMDGPU_MODULE.functional(:rocblas) &&
                   AMDGPU_MODULE.functional(:rocsolver)

if rocm_available()
    include(joinpath(@__DIR__, "rocm_ground_tests.jl"))
end

const METAL_MODULE = try
    @eval import Metal
    Metal
catch
    nothing
end

metal_available() = METAL_MODULE !== nothing && METAL_MODULE.functional()

@testset "symmetry plane snapping" begin
    vertices = [
        SVector{3,Float64}(-1.2e-8, 0.0, 0.8),
        SVector{3,Float64}(0.5, 0.0, 0.8),
        SVector{3,Float64}(0.0, 0.5, 0.8),
    ]
    mesh = BoundaryMesh(vertices, [(1, 2, 3)], [1])

    tolerance = symmetry_plane_tolerance(mesh.vertices)
    snapped = snap_symmetry_planes(mesh, :x)

    @test tolerance ≈ sqrt(0.5) * 1.0e-6
    @test snapped.vertices[1][1] == 0.0
    @test mesh.vertices[1][1] == -1.2e-8
    validate_symmetry_fundamental_domain!(mesh, :x)
    @test_throws ErrorException validate_symmetry_fundamental_domain!(
        mesh,
        :x;
        tolerance=1.0e-9,
    )
end

@testset "mesh setup" begin
    mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample.msh"), Float32(0.001))
    p1 = build_p1_space(mesh)
    dp0 = build_dp0_space(mesh)
    rule = triangle_rule(Float32, 2)
    singular_cache = build_singular_correction_cache(mesh, 2)

    @test length(mesh.faces) > 0
    @test length(mesh.vertices) > 0
    @test p1.global_dof_count == length(mesh.vertices)
    @test dp0.global_dof_count == length(mesh.faces)
    @test length(rule.points) == length(rule.weights)
    @test singular_cache.pair_count > 0
end

if metal_available()
    include(joinpath(@__DIR__, "exterior_transducer_metal_tests.jl"))
end

include(joinpath(@__DIR__, "coupled_solver_tests.jl"))
include(joinpath(@__DIR__, "speaker_rom_tests.jl"))
include(joinpath(@__DIR__, "coupled_condensed_tests.jl"))
include(joinpath(@__DIR__, "split_dense_tests.jl"))
include(joinpath(@__DIR__, "metal_dense_lu_dispatch_tests.jl"))
include(joinpath(@__DIR__, "output_error_estimate_tests.jl"))
include(joinpath(@__DIR__, "output_acceptance_tests.jl"))
include(joinpath(@__DIR__, "cpu_simd_kernel_tests.jl"))
include(joinpath(@__DIR__, "cpu_refinement_tests.jl"))
include(joinpath(@__DIR__, "phasor_tests.jl"))
include(joinpath(@__DIR__, "axial_source_tests.jl"))

@testset "cpu BLAS thread policy" begin
    @test beat_cpu_blas_thread_count(441; available_threads=16) == 1
    @test beat_cpu_blas_thread_count(1390; available_threads=16) == 4
    @test beat_cpu_blas_thread_count(3502; available_threads=16) == 8
    @test beat_cpu_blas_thread_count(5000; available_threads=16) == 16
    @test beat_cpu_blas_thread_count(3502; available_threads=4) == 4
    @test beat_cpu_blas_thread_count(441; available_threads=16, override="3") == 3
    @test_throws ErrorException beat_cpu_blas_thread_count(441; available_threads=16, override="invalid")
    @test_throws ErrorException beat_cpu_blas_thread_count(441; available_threads=16, override="0")
end

@testset "cpu production pipeline" begin
    mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample.msh"), Float32(0.001))
    p1 = build_p1_space(mesh)
    dp0 = build_dp0_space(mesh)
    rule = triangle_rule(Float32, 2)
    k = Float32(2pi * 1000.0 / 343.0)
    element_indices = 1:min(16, length(mesh.faces))
    singular_cache = build_singular_correction_cache(mesh, 2, element_indices)
    off_cache = build_beat_cpu_assembly_cache(
        mesh,
        p1,
        dp0,
        rule;
        singular_order=2,
        element_indices=element_indices,
        symmetry_mode=:off,
    )
    @test isempty(off_cache.image_transforms)

    operators = assemble_regular_galerkin_operators(
        mesh,
        p1,
        dp0,
        k,
        rule;
        skip_singular=false,
        singular_order=2,
        element_indices=element_indices,
        backend=:cpu,
        singular_cache=singular_cache,
    )

    @test !get(operators, :on_gpu, true)
    expected_cpu_mode = Threads.nthreads() > 1 ? :cpu_colored_threads : :cpu_serial
    expected_cpu_kernel = Threads.nthreads() > 1 ? "cpu_colored_threads" : "cpu_serial"
    @test operators.regular_assembly_mode == expected_cpu_mode
    @test operators.regular_kernel_mode == expected_cpu_kernel
    @test operators.cpu_color_count >= 1
    @test operators.regular_pairs > 0
    @test operators.singular_pairs == singular_cache.pair_count
    @test sum(abs2, operators.single_layer) > 0
    @test sum(abs2, operators.double_layer) > 0
    @test sum(abs2, operators.adjoint_double_layer) > 0
    @test sum(abs2, operators.hypersingular) > 0
    @test all(isfinite, real.(operators.single_layer))
    @test all(isfinite, imag.(operators.single_layer))

    identity_p1_p1 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1)
    identity_p1_dp0 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0)
    q_neumann = zeros(ComplexF32, length(mesh.faces))
    q_neumann[1] = ComplexF32(0, 1)
    pressure = solve_burton_miller_neumann(operators, identity_p1_p1, identity_p1_dp0, q_neumann, k)
    solve_system = build_burton_miller_neumann_cpu_system(operators, identity_p1_p1, identity_p1_dp0, k)
    pressure_from_system = solve_burton_miller_neumann_cpu_system(solve_system, q_neumann, Float32)

    @test length(pressure) == p1.global_dof_count
    @test all(isfinite, real.(pressure))
    @test all(isfinite, imag.(pressure))
    @test pressure_from_system ≈ pressure rtol=Float32(1e-4) atol=Float32(1e-4)

    # The cached system builds its right-hand side from three matrix-vector
    # products instead of materialising the N x 2N Burton-Miller right-hand
    # operator. Pin it against that operator, and pin the fused left-hand side
    # against the promote-then-broadcast form it replaced.
    reference_lhs, reference_rhs_operator = burton_miller_neumann_matrices(
        operators, identity_p1_p1, identity_p1_dp0, k,
    )
    coupling = ComplexF32(0, 1) / k
    promoted_lhs = ComplexF32(0.5) .* ComplexF32.(identity_p1_p1) .- operators.double_layer .+
                   coupling .* operators.hypersingular
    @test burton_miller_neumann_lhs(operators, identity_p1_p1, k) == promoted_lhs
    @test reference_lhs == promoted_lhs
    @test burton_miller_neumann_rhs(operators, identity_p1_dp0, q_neumann, k) ≈
          reference_rhs_operator * ComplexF32.(q_neumann) rtol=Float32(1e-5) atol=Float32(1e-6)
    # A complex identity block takes the BLAS path; it must agree with the real one.
    @test burton_miller_neumann_rhs(operators, ComplexF32.(identity_p1_dp0), q_neumann, k) ≈
          reference_rhs_operator * ComplexF32.(q_neumann) rtol=Float32(1e-5) atol=Float32(1e-6)

    field_cache = build_field_evaluation_cache(mesh, rule)
    eval_points = fibonacci_sphere(8, Float32(2.0))
    field = evaluate_galerkin_field_cpu(eval_points, mesh, pressure, q_neumann, k, field_cache)
    @test length(field) == length(eval_points)
    @test all(isfinite, real.(field))
    @test all(isfinite, imag.(field))

end

@testset "cpu fused Burton-Miller equals the four-operator path" begin
    # The fused exterior path forms 0.5 I - D + (i/k) H and (-S - (i/k)(K' +
    # 0.5 I)) q inside the assembly instead of combining four operators on the
    # host. Both run in Float32, so they differ only by summation order. This
    # runs every symmetry mode because the image-singular delta is where a sign
    # slip in the fusion would be silent.
    for (mesh_name, symmetry_mode) in (
        ("sample.msh", :off),
        ("sample_half.msh", :x),
        ("sample_quarter.msh", :xy),
    )
        mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", mesh_name), Float32(0.001))
        mesh = snap_symmetry_planes(mesh, symmetry_mode)
        p1 = build_p1_space(mesh)
        dp0 = build_dp0_space(mesh)
        rule = triangle_rule(Float32, 2)
        k = Float32(2pi * 1500.0 / 343.0)
        element_indices = 1:min(48, length(mesh.faces))
        singular_cache = build_singular_correction_cache(mesh, 2, element_indices)
        cpu_cache = build_beat_cpu_assembly_cache(
            mesh, p1, dp0, rule;
            singular_order=2, element_indices=element_indices, symmetry_mode=symmetry_mode,
        )
        identity_p1_p1 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=symmetry_mode)
        identity_p1_dp0 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=symmetry_mode)

        operators = assemble_regular_galerkin_operators(
            mesh, p1, dp0, k, rule;
            skip_singular=false, singular_order=2, element_indices=element_indices,
            backend=:cpu, singular_cache=singular_cache, cpu_cache=cpu_cache,
            symmetry_mode=symmetry_mode,
        )
        reference_lhs, reference_rhs_operator = BeatEngineCore.burton_miller_neumann_matrices(
            operators, identity_p1_p1, identity_p1_dp0, k,
        )

        drive_count = 3
        q_neumann = ComplexF32[
            ComplexF32(sin(Float32(0.7 * row + 1.3 * column)), cos(Float32(0.4 * row - 0.9 * column)))
            for row in 1:dp0.global_dof_count, column in 1:drive_count
        ]
        fused = assemble_burton_miller_neumann_system_cpu(
            mesh, p1, dp0, q_neumann, k, rule;
            identity_p1_p1=identity_p1_p1, identity_p1_dp0=identity_p1_dp0,
            skip_singular=false, singular_order=2, element_indices=element_indices,
            singular_cache=singular_cache, cpu_cache=cpu_cache, symmetry_mode=symmetry_mode,
        )

        @test fused.drive_count == drive_count
        @test size(fused.matrix) == (p1.global_dof_count, p1.global_dof_count)
        @test size(fused.rhs) == (p1.global_dof_count, drive_count)
        lhs_scale = max(norm(reference_lhs), eps(Float32))
        rhs_reference = reference_rhs_operator * q_neumann
        rhs_scale = max(norm(rhs_reference), eps(Float32))
        @test norm(fused.matrix - reference_lhs) / lhs_scale < 1.0f-5
        @test norm(fused.rhs - rhs_reference) / rhs_scale < 1.0f-5

        pressure = solve_burton_miller_neumann_system_cpu(fused)
        reference_pressure = lu(copy(reference_lhs)) \ rhs_reference
        @test norm(pressure - reference_pressure) / max(norm(reference_pressure), eps(Float32)) < 1.0f-4
    end
end

@testset "cpu x symmetry assembly" begin
    mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample_half.msh"), Float32(0.001))
    validate_symmetry_fundamental_domain!(mesh, :x)
    p1 = build_p1_space(mesh)
    dp0 = build_dp0_space(mesh)
    rule = triangle_rule(Float32, 2)
    k = Float32(2pi * 1000.0 / 343.0)
    element_indices = 1:min(16, length(mesh.faces))
    singular_cache = build_singular_correction_cache(mesh, 2, element_indices)

    operators = assemble_regular_galerkin_operators(
        mesh,
        p1,
        dp0,
        k,
        rule;
        skip_singular=false,
        singular_order=2,
        element_indices=element_indices,
        backend=:cpu,
        singular_cache=singular_cache,
        symmetry_mode=:x,
    )

    @test !get(operators, :on_gpu, true)
    @test operators.regular_pairs > length(element_indices) * length(element_indices)
    @test operators.singular_pairs == singular_cache.pair_count
    @test operators.image_singular_pairs >= 0
    @test sum(abs2, operators.single_layer) > 0
    @test all(isfinite, real.(operators.double_layer))
    @test all(isfinite, imag.(operators.double_layer))

    if cuda_available()
        cuda_cache = build_cuda_regular_assembly_cache(mesh, rule; element_indices=element_indices)
        cuda_singular_cache = BeatEngineCore.build_cuda_singular_correction_cache(singular_cache, p1, dp0)
        cuda_operators = assemble_regular_galerkin_operators(
            mesh,
            p1,
            dp0,
            k,
            rule;
            skip_singular=false,
            singular_order=2,
            element_indices=element_indices,
            device_cache=cuda_cache,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular_cache,
            symmetry_mode=:x,
        )

        @test operators.single_layer ≈ Array(cuda_operators.single_layer) rtol=Float32(5e-3) atol=Float32(5e-5)
        @test operators.double_layer ≈ Array(cuda_operators.double_layer) rtol=Float32(5e-3) atol=Float32(5e-5)
        @test operators.adjoint_double_layer ≈ Array(cuda_operators.adjoint_double_layer) rtol=Float32(5e-3) atol=Float32(5e-5)
        @test operators.hypersingular ≈ Array(cuda_operators.hypersingular) rtol=Float32(5e-3) atol=Float32(5e-3)
        release_operator_storage!(cuda_operators)
    end

    identity_p1_p1 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=:x)
    identity_p1_dp0 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=:x)
    q_neumann = zeros(ComplexF32, length(mesh.faces))
    q_neumann[1] = ComplexF32(0, 1)
    pressure = solve_burton_miller_neumann(operators, identity_p1_p1, identity_p1_dp0, q_neumann, k)
    @test length(pressure) == p1.global_dof_count
    @test all(isfinite, real.(pressure))
    @test all(isfinite, imag.(pressure))

    field_cache = build_field_evaluation_cache(mesh, rule; symmetry_mode=:x)
    eval_points = fibonacci_sphere(8, Float32(2.0))
    field = evaluate_galerkin_field_cpu(eval_points, mesh, pressure, q_neumann, k, field_cache)
    @test length(field) == length(eval_points)
    @test all(isfinite, real.(field))
    @test all(isfinite, imag.(field))
end

@testset "cpu xy symmetry assembly" begin
    mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample_quarter.msh"), Float32(0.001))
    validate_symmetry_fundamental_domain!(mesh, :xy)
    p1 = build_p1_space(mesh)
    dp0 = build_dp0_space(mesh)
    rule = triangle_rule(Float32, 2)
    k = Float32(2pi * 1000.0 / 343.0)
    element_indices = 1:min(16, length(mesh.faces))
    singular_cache = build_singular_correction_cache(mesh, 2, element_indices)

    operators = assemble_regular_galerkin_operators(
        mesh,
        p1,
        dp0,
        k,
        rule;
        skip_singular=false,
        singular_order=2,
        element_indices=element_indices,
        backend=:cpu,
        singular_cache=singular_cache,
        symmetry_mode=:xy,
    )
    cpu_cache = build_beat_cpu_assembly_cache(
        mesh,
        p1,
        dp0,
        rule;
        singular_order=2,
        element_indices=element_indices,
        symmetry_mode=:xy,
    )
    cached_operators = assemble_regular_galerkin_operators(
        mesh,
        p1,
        dp0,
        k,
        rule;
        skip_singular=false,
        singular_order=2,
        element_indices=element_indices,
        backend=:cpu,
        singular_cache=singular_cache,
        cpu_cache=cpu_cache,
        symmetry_mode=:xy,
    )

    @test !get(operators, :on_gpu, true)
    @test operators.regular_pairs > 2 * length(element_indices) * length(element_indices)
    @test operators.singular_pairs == singular_cache.pair_count
    @test operators.image_singular_pairs >= 0
    @test sum(abs2, operators.single_layer) > 0
    @test all(isfinite, real.(operators.hypersingular))
    @test all(isfinite, imag.(operators.hypersingular))
    @test cached_operators.single_layer ≈ operators.single_layer
    @test cached_operators.double_layer ≈ operators.double_layer
    @test cached_operators.adjoint_double_layer ≈ operators.adjoint_double_layer
    @test cached_operators.hypersingular ≈ operators.hypersingular
end

@testset "adaptive dense solve" begin
    @testset "cost model routes on both dofs and drives" begin
        # The measured picture on an M1 Max: at 10,230 dofs GMRES wins for one
        # drive only, and at 20,422 it wins up to three. A router on size alone
        # would send a three-way at 10,230 to GMRES and make it 2.2x slower.
        # Measured on the ATH ladder, per-frequency solve seconds:
        #   5,107  1 drive : GMRES 0.297 vs LU 0.725   -> GMRES
        #   5,107  3 drives: GMRES 0.941 vs LU 0.784   -> LU
        #  10,230  1 drive : GMRES 1.632 vs LU 5.601   -> GMRES
        #  20,422  1 drive : GMRES 5.063 vs LU 49.30   -> GMRES
        #  20,422  4 drives: GMRES 18.32 vs LU 48.21   -> GMRES
        #
        # Every number above is a consequence of the shipped M1 Max constants,
        # so the overrides are cleared for the duration: these assertions are
        # about the model at its documented calibration, not about the machine
        # running the suite. Without this the suite fails on any correctly
        # recalibrated host -- `scripts/calibrate_dense_solve.jl` measures 241.9
        # GFLOP/s and a 1,789-dof crossover on a Ryzen 7 5825U, which is a right
        # answer that turns two assertions below red.
        overrides = (
            BeatEngineCore.BEAT_DENSE_LU_GFLOPS_ENV,
            BeatEngineCore.BEAT_DENSE_MATVEC_ENTRY_SECONDS_ENV,
            BeatEngineCore.BEAT_DENSE_MATVEC_DOF_SECONDS_ENV,
            BeatEngineCore.BEAT_DENSE_TRIANGULAR_GBPS_ENV,
            BeatEngineCore.BEAT_GMRES_MODEL_ITERATIONS_ENV,
        )
        withenv((name => nothing for name in overrides)...) do
            @test beat_dense_solve_plan(1_974, 1).method === :lu
            @test beat_dense_solve_plan(5_107, 1).method === :gmres
            @test beat_dense_solve_plan(5_107, 3).method === :lu
            @test beat_dense_solve_plan(10_230, 1).method === :gmres
            @test beat_dense_solve_plan(20_422, 1).method === :gmres
            @test beat_dense_solve_plan(20_422, 4).method === :gmres
            @test beat_dense_solve_plan(20_422, 24).method === :lu

            # Independently measured between 2,000 and 5,000 dofs at one drive.
            @test beat_dense_solve_crossover_dofs(1) > 2_000
            @test beat_dense_solve_crossover_dofs(1) < 5_000
        end

        # Machine-independent: more drives always pushes the crossover up,
        # never down, whatever the constants say. This one is deliberately
        # outside the block above.
        crossovers = [beat_dense_solve_crossover_dofs(drives) for drives in 1:6]
        @test issorted(crossovers)
    end

    @testset "wall-clock ceiling stops a run the iteration budget cannot" begin
        # The iteration budget bounds matvecs, not time. Orthogonalization is
        # O(m^2 N) and overtakes the matvec inside the budget's own range --
        # measured at 10,230 dofs, 385 iterations cost 32.8 s against 11.1 s of
        # matvec -- so only a clock can bound the damage.
        n = 300
        eigenvalues = ComplexF32[ComplexF32(1.05) + cis(Float32(2pi * i / n)) for i in 1:n]
        matrix = Matrix{ComplexF32}(Diagonal(eigenvalues))
        for row in 1:n, column in (row + 1):n
            matrix[row, column] += ComplexF32(cos(0.7f0 * row), sin(0.3f0 * column)) *
                                   0.5f0 / sqrt(Float32(n))
        end
        rhs = ComplexF32[ComplexF32(sin(0.2f0 * row), cos(0.11f0 * row)) for row in 1:n]

        # An unreachable tolerance runs until something else stops it. That
        # count is a property of the operator, not a number to hard-code -- it
        # is read here so the assertions below compare against it.
        solve(; kwargs...) = beat_gmres!(zeros(ComplexF32, n), matrix, copy(rhs);
                                         max_iterations=250, tolerance=1e-30,
                                         restart=0, kwargs...)
        natural = solve()
        # An already-expired real monotonic deadline must stop before work.
        # Comparing durations from separate solves is not reliable under load.
        bounded = solve(deadline_ns=time_ns() - UInt64(1))
        @test natural.iterations > 20
        @test bounded.iterations < natural.iterations
        @test bounded.converged == false
        @test bounded.reason === :deadline

        # Zero and negative mean no limit, so the default path is untouched.
        for none in (0, -1.0)
            @test solve(deadline_seconds=none).iterations == natural.iterations
        end

        # The cycle's solution update must happen before the timeout breaks out,
        # not after: leaving early without it hands back the zero iterate and
        # throws away every iteration that was paid for. Drive that boundary
        # with a deterministic monotonic clock; a real short deadline may
        # correctly expire before the first iteration under preemption.
        ticks = Ref(0)
        test_clock() = (ticks[] += 1; ticks[] == 1 ? UInt64(0) : UInt64(1))
        x = zeros(ComplexF32, n)
        partial = beat_gmres!(x, matrix, copy(rhs); max_iterations=250,
                              tolerance=1e-30, restart=0, deadline_ns=1,
                              clock_ns=test_clock)
        @test partial.iterations == 1
        @test partial.reason === :deadline
        @test any(!iszero, x)
    end

    @testset "iteration budget bounds a misrouted GMRES" begin
        # The budget is one LU's worth of matvecs, so a GMRES that exhausts it
        # has provably lost to the direct solve on that component. It does not
        # bound orthogonalization wall time; the deadline above does. Without
        # either guard the cap is min(n, 1000): measured 3.85x at
        # 4,751 dofs and 6 kHz, where the true iteration count is 429 against
        # the model's assumed 70.
        for (dofs, drives) in ((5_107, 1), (10_230, 1), (20_422, 4))
            budget = beat_gmres_iteration_budget(dofs, drives)
            spent = budget * beat_dense_matvec_seconds(dofs)
            @test spent <= beat_dense_lu_seconds(dofs, drives) * 1.01
        end

        # It has to leave room for the solves the model expects to win, or the
        # router would choose GMRES and then forbid it from finishing.
        for (dofs, drives) in ((5_107, 1), (10_230, 1), (20_422, 1))
            plan = beat_dense_solve_plan(dofs, drives)
            plan.method === :gmres || continue
            @test beat_gmres_iteration_budget(dofs, drives) >
                  BeatEngineCore.BEAT_GMRES_MODEL_ITERATIONS_DEFAULT
        end

        # The budget is a total across drives, so it rises with drive count --
        # but only by the triangular solves, never by the factorization, which
        # is shared. The share each drive gets therefore falls, which is the
        # same asymmetry the router weighs.
        totals = [beat_gmres_iteration_budget(10_230, drives) for drives in 1:6]
        @test issorted(totals)
        @test issorted([total / drives for (drives, total) in enumerate(totals)]; rev=true)
    end

    @testset "explicit override beats the model" begin
        forced_lu = beat_dense_solve_plan(20_422, 1; method=:lu)
        @test forced_lu.method === :lu
        @test forced_lu.reason === :override
        forced_gmres = beat_dense_solve_plan(1_974, 1; method=:gmres)
        @test forced_gmres.method === :gmres
        @test forced_gmres.reason === :override
        @test beat_dense_solve_plan(1_974, 1).reason === :model
    end

    @testset "environment parsing" begin
        @test beat_dense_solve_method("auto") === :auto
        @test beat_dense_solve_method("") === :auto
        @test beat_dense_solve_method("LU") === :lu
        @test beat_dense_solve_method(" gmres ") === :gmres
        @test_throws ErrorException beat_dense_solve_method("magic")
    end

    @testset "the default gmres tolerance is 1e-5 and stays overridable" begin
        # 1e-6 floors above the target on the sliver-rim meshes and sends them to
        # the dense LU, paying a full GMRES budget and the factorization both.
        # 1e-5 converges there and moves the radiated field by 0.001 dB.
        @test BeatEngineCore._beat_gmres_tolerance(Float64) == 1.0e-5
        @test BeatEngineCore._beat_gmres_tolerance(Float32) == 1.0f-5

        withenv("BLAB_BEAT_GMRES_TOL" => "1e-6") do
            @test BeatEngineCore._beat_gmres_tolerance(Float64) == 1.0e-6
        end
        @test BeatEngineCore._beat_gmres_tolerance(Float64) == 1.0e-5
    end

    @testset "gmres and lu agree on the same system" begin
        n = 240
        rng_matrix = ComplexF32[
            ComplexF32(cos(0.31f0 * row + 0.17f0 * column), sin(0.23f0 * row - 0.41f0 * column)) / Float32(n)
            for row in 1:n, column in 1:n
        ]
        # Diagonally dominant enough to be well conditioned, as the assembled
        # Burton-Miller operator is once the identity block is added.
        matrix = rng_matrix + Matrix{ComplexF32}(2.0f0 * I, n, n)
        rhs = ComplexF32[
            ComplexF32(sin(0.7f0 * row + 1.1f0 * drive), cos(0.4f0 * row - 0.3f0 * drive))
            for row in 1:n, drive in 1:2
        ]

        reference = lu(copy(matrix)) \ rhs
        gmres_solution, gmres_report = beat_solve_dense_system(matrix, rhs; method=:gmres)
        @test gmres_report.method === :gmres
        @test !gmres_report.fell_back
        @test gmres_report.fallback_reason === nothing
        @test length(gmres_report.iterations) == 2
        @test all(reason -> reason === :converged, gmres_report.termination_reasons)
        # The default tolerance, not a tighter number that happens to hold: this
        # asserts the contract the router promises, and asserting 1e-6 here would
        # silently re-pin the default that `_beat_gmres_tolerance` documents.
        @test all(<=(1.0f-5), gmres_report.relative_residuals)
        @test norm(gmres_solution - reference) / norm(reference) < 1.0f-4

        lu_solution, lu_report = beat_solve_dense_system(matrix, rhs; method=:lu)
        @test lu_report.method === :lu
        @test isempty(lu_report.iterations)
        @test norm(lu_solution - reference) / norm(reference) < 1.0f-6

        # The matrix must survive both routes: the fused Metal path hands over
        # a shared device buffer the caller still owns.
        @test matrix[1, 1] == rng_matrix[1, 1] + 2.0f0
    end

    @testset "gmres solves a single-vector right-hand side" begin
        n = 96
        matrix = ComplexF32[
            ComplexF32(cos(0.5f0 * row * column), sin(0.25f0 * (row + column))) / Float32(n)
            for row in 1:n, column in 1:n
        ] + Matrix{ComplexF32}(3.0f0 * I, n, n)
        rhs = ComplexF32[ComplexF32(row / n, -row / (2n)) for row in 1:n]
        x = zeros(ComplexF32, n)
        result = beat_gmres!(x, matrix, rhs)
        @test result.converged
        @test result.relative_residual <= 1.0f-6
        @test norm(matrix * x - rhs) / norm(rhs) <= 1.0f-6
    end

    @testset "non-convergence falls back to the lu instead of failing" begin
        # A deliberately hostile system with a one-iteration budget: GMRES
        # cannot converge, and the caller must still get the right answer.
        n = 64
        matrix = ComplexF32[
            ComplexF32(cos(3.1f0 * row * column), sin(2.7f0 * row - 1.3f0 * column))
            for row in 1:n, column in 1:n
        ] + Matrix{ComplexF32}(0.05f0 * I, n, n)
        rhs = ComplexF32[ComplexF32(sin(0.9f0 * row), cos(0.6f0 * row)) for row in 1:n]
        reference = lu(copy(matrix)) \ rhs

        withenv("BLAB_BEAT_GMRES_MAX_ITERATIONS" => "1") do
            solution, report = beat_solve_dense_system(matrix, reshape(rhs, :, 1); method=:gmres)
            @test report.fell_back
            @test report.method === :lu
            @test report.fallback_reason === :iteration_limit
            @test report.termination_reasons == [:iteration_limit]
            @test occursin("per-drive iteration limit", describe_dense_solve(report))
            @test norm(vec(solution) - reference) / norm(reference) < 1.0f-4
        end

        # Auto routing applies both budgets and says which one stopped it. A
        # forced GMRES remains forced even when the model deadline is tiny.
        withenv("BLAB_BEAT_GMRES_MODEL_ITERATIONS" => "1e-9",
                "BLAB_BEAT_GMRES_BUDGET" => "1e-12",
                "BLAB_BEAT_GMRES_TIME_CEILING" => "1e12") do
            solution, report = beat_solve_dense_system(matrix, reshape(rhs, :, 1))
            @test report.plan.reason === :model
            @test report.fell_back
            @test report.fallback_reason === :iteration_budget
            @test report.termination_reasons == [:iteration_limit]
            @test occursin("shared iteration budget", describe_dense_solve(report))
            @test norm(vec(solution) - reference) / norm(reference) < 1.0f-4
        end

        withenv("BLAB_BEAT_GMRES_MODEL_ITERATIONS" => "1e-9",
                "BLAB_BEAT_GMRES_BUDGET" => "1e12",
                "BLAB_BEAT_GMRES_TIME_CEILING" => "1e-12") do
            solution, report = beat_solve_dense_system(matrix, hcat(rhs, rhs))
            @test report.plan.reason === :model
            @test report.plan.drives == 2
            @test report.fell_back
            @test report.fallback_reason === :deadline
            @test occursin("shared wall-clock deadline", describe_dense_solve(report))
            @test norm(solution[:, 1] - reference) / norm(reference) < 1.0f-4

            benign = Matrix{ComplexF32}(2.0f0 * I, n, n)
            forced_solution, forced_report = beat_solve_dense_system(
                benign, reshape(rhs, :, 1); method=:gmres,
            )
            @test !forced_report.fell_back
            @test forced_report.method === :gmres
            @test norm(benign * forced_solution[:, 1] - rhs) / norm(rhs) < 1.0f-5
        end
    end

    @testset "zero right-hand side" begin
        n = 32
        matrix = Matrix{ComplexF32}(2.0f0 * I, n, n)
        x = ones(ComplexF32, n)
        result = beat_gmres!(x, matrix, zeros(ComplexF32, n))
        @test result.converged
        @test result.reason === :converged
        @test all(iszero, x)
    end


    @testset "warm starts preserve the true residual and isolate drives" begin
        n = 96
        matrix = ComplexF32[
            ComplexF32(cos(0.5f0 * row * column), sin(0.25f0 * (row + column))) / Float32(n)
            for row in 1:n, column in 1:n
        ] + Matrix{ComplexF32}(1.5f0 * I, n, n)
        rhs = ComplexF32[ComplexF32(sin(0.3f0 * row * drive), cos(0.7f0 * row + drive))
                         for row in 1:n, drive in 1:2]
        reference = matrix \ rhs
        state = BeatEngineCore.BeatDenseSweepState(Float32)
        cold, cold_report = beat_solve_dense_system(matrix, rhs; method=:gmres,
                                                    sweep_state=state, frequency=200)
        @test !any(cold_report.warm_start_used)
        # Repeat and reverse frequencies; no interpolation or monotonic-order
        # assumption. Duplicate histories deliberately make the span deficient.
        for f in (220, 210, 210, 200, 240, 205, 220, 230)
            warm, report = beat_solve_dense_system(matrix, rhs; method=:gmres,
                                                   sweep_state=state, frequency=f)
            @test all(report.warm_start_used)
            @test all(<=(1.0f-5), report.relative_residuals)
            @test norm(matrix * warm - rhs) / norm(rhs) <= 1.0f-5
            @test norm(warm - reference) / norm(reference) <= 1.0f-4
            @test sum(report.iterations) < sum(cold_report.iterations)
        end
        @test length(state.solutions) == 6
        @test state.solutions[end] !== cold
        # A new request cannot use the old request's solutions.
        fresh = BeatEngineCore.BeatDenseSweepState(Float32)
        _, fresh_report = beat_solve_dense_system(matrix, rhs; method=:gmres,
                                                   sweep_state=fresh, frequency=230)
        @test !any(fresh_report.warm_start_used)
        @test fresh_report.iterations == cold_report.iterations

        # beat_gmres! accepts x as its initial guess. A poor finite guess must
        # still reach the same true residual as a zero guess.
        x = fill(ComplexF32(100, -100), n)
        result = beat_gmres!(x, matrix, rhs[:, 1]; tolerance=1e-5)
        @test result.converged
        @test result.relative_residual <= 1.0f-5
        @test norm(matrix * x - rhs[:, 1]) / norm(rhs[:, 1]) <= 1.0f-5
        @test norm(x - reference[:, 1]) / norm(reference[:, 1]) <= 1.0f-4
        @test result.iterations == cold_report.iterations[1]
        fill!(x, ComplexF32(NaN))
        invalid = beat_gmres!(x, matrix, rhs[:, 1]; tolerance=1e-5)
        @test invalid.converged
        @test invalid.iterations == cold_report.iterations[1]
        @test norm(matrix * x - rhs[:, 1]) / norm(rhs[:, 1]) <= 1.0f-5

        # Empty, unhelpful and non-finite spans all leave a zero guess. Zero
        # drives must remain zero even when other drives have useful history.
        guess = zeros(ComplexF32, n, 2)
        @test !any(BeatEngineCore.beat_sweep_guess!(guess, matrix, rhs,
                                                    BeatEngineCore.BeatDenseSweepState(Float32)))
        state.solutions = [zeros(ComplexF32, n, 2)]
        @test !any(BeatEngineCore.beat_sweep_guess!(guess, matrix, rhs, state))
        state.solutions = [fill(ComplexF32(NaN), n, 2)]
        @test !any(BeatEngineCore.beat_sweep_guess!(guess, matrix, rhs, state))
        @test all(iszero, guess)
        state.solutions = [copy(reference)]
        zero_drive_rhs = hcat(rhs[:, 1], zeros(ComplexF32, n))
        used = BeatEngineCore.beat_sweep_guess!(guess, matrix, zero_drive_rhs, state)
        @test used == [true, false]
        @test all(iszero, guess[:, 2])
    end

    @testset "history follows pipeline consumption and ends with cancellation" begin
        frequencies = [200.0, 260.0, 220.0, 220.0, 900.0, 210.0]
        n = 24
        function run_sweep(pipelined; stop_after=length(frequencies))
            state = BeatEngineCore.BeatDenseSweepState(Float32)
            make_system = index -> (
                matrix=Matrix{ComplexF32}(2I, n, n) +
                       ComplexF32[0.01cis(Float32(i * j + index)) for i in 1:n, j in 1:n],
                rhs=ComplexF32[cis(Float32(i * d + index / 100)) for i in 1:n, d in 1:2],
            )
            release = payload -> fill!(payload.rhs, 0)
            pipeline = pipelined ? start_sweep_assembly_pipeline(make_system, length(frequencies), 3, release) : nothing
            answers, reports = Any[], Any[]
            try
                for index in eachindex(frequencies)
                    index > stop_after && break  # cancellation before consuming the next solve
                    payload = pipelined ? take_sweep_assembly!(pipeline, index) : make_system(index)
                    x, report = beat_solve_dense_system(payload.matrix, payload.rhs;
                        method=:gmres, sweep_state=state, frequency=frequencies[index])
                    push!(answers, x); push!(reports, report)
                    release(payload)
                end
            finally
                shutdown_sweep_assembly_pipeline!(pipeline, release)
            end
            return answers, reports, state
        end
        sequential, sr, _ = run_sweep(false)
        pipelined, pr, _ = run_sweep(true)
        @test sequential == pipelined
        @test [r.iterations for r in sr] == [r.iterations for r in pr]
        @test !any(pr[1].warm_start_used)
        @test all(r -> all(r.warm_start_used), pr[2:end])
        cancelled, _, history = run_sweep(true; stop_after=2)
        @test length(cancelled) == 2
        @test length(history.solutions) == 2
        @test history.previous_frequency == frequencies[2]
        @test all(x -> any(!iszero, x), history.solutions)
        # A subsequent request always starts cold, including after cancellation.
        _, next_reports, _ = run_sweep(true; stop_after=1)
        @test !any(next_reports[1].warm_start_used)
    end

    @testset "a fallback prevents neighboring retries without disabling GMRES" begin
        n = 64
        # Two eigenvalues cannot converge in the deliberately misrouted
        # one-step budget. Nearby solves must go straight to the correct LU;
        # a frequency outside the backoff window must try the model again.
        matrix = Matrix{ComplexF32}(2I, n, n)
        for i in 1:2:n
            matrix[i, i + 1] = matrix[i + 1, i] = 1
        end
        rhs = ComplexF32[ComplexF32(sin(0.3f0 * i), cos(0.7f0 * i)) for i in 1:n]
        state = BeatEngineCore.BeatDenseSweepState(Float32)
        withenv("BLAB_BEAT_GMRES_MODEL_ITERATIONS" => "1e-9",
                "BLAB_BEAT_GMRES_BUDGET" => "1e-12",
                "BLAB_BEAT_GMRES_TIME_CEILING" => "1e12") do
            _, failed = beat_solve_dense_system(matrix, rhs; sweep_state=state, frequency=200)
            @test failed.fell_back
            @test failed.fallback_reason === :iteration_budget
            @test state.fallback_frequency == 200
            for f in (220, 180, 300, 200)
                # Vary the drive so a cached solution alone cannot answer it.
                b = rhs .* ComplexF32(cis(Float32(f / 100)))
                x, report = beat_solve_dense_system(matrix, b; sweep_state=state, frequency=f)
                @test report.method === :lu
                @test report.plan.reason === :recent_fallback
                @test !report.fell_back
                @test isempty(report.iterations)
                @test !any(report.warm_start_used)
                @test norm(matrix * vec(x) - b) / norm(b) < 1.0f-5
                @test state.fallback_frequency == 200  # no sliding suppression window
                @test occursin("recent GMRES fallback", describe_dense_solve(report))
                @test BeatEngineCore.beat_dense_solve_diagnostics(report)["dense_solve_recent_fallback_hz"] == 200
            end
            _, resumed = beat_solve_dense_system(matrix, rhs; sweep_state=state, frequency=301)
            @test resumed.plan.reason === :model
            @test resumed.method === :gmres
            @test resumed.warm_start_used == [true]
            @test resumed.iterations == [0]
            @test state.fallback_frequency == 200
            # Both kinds of explicit override retain their meaning inside the
            # window, and a new request starts with the model, without backoff.
            _, forced = beat_solve_dense_system(matrix, rhs; sweep_state=state, frequency=220, method=:gmres)
            @test forced.method === :gmres
            @test forced.plan.reason === :override
            _, direct = beat_solve_dense_system(matrix, rhs; sweep_state=state, frequency=220, method=:lu)
            @test direct.method === :lu
            @test direct.plan.reason === :override
            fresh = BeatEngineCore.BeatDenseSweepState(Float32)
            _, fresh_report = beat_solve_dense_system(matrix, rhs; sweep_state=fresh, frequency=220)
            @test fresh_report.plan.reason === :model
            @test fresh_report.fell_back
        end
    end

    @testset "krylov space precision and orthogonality" begin
        # A spectrum on a circle that nearly touches the origin: GMRES has to
        # build a real Krylov space rather than terminating in a few steps.
        # The BEAT operator's own failure appeared past 200 iterations, which
        # no test here reaches -- see scripts/validate_gmres_burton_miller.jl
        # for the guard that runs on a real operator. What these assert are the
        # invariants that were violated, which hold at any length.
        n = 400
        eigenvalues = ComplexF32[ComplexF32(1.1) + cis(Float32(2pi * index / n)) for index in 1:n]
        matrix = Matrix{ComplexF32}(Diagonal(eigenvalues))
        for row in 1:n, column in (row + 1):n
            matrix[row, column] += ComplexF32(cos(0.9f0 * row + 0.4f0 * column),
                                              sin(0.6f0 * row - 0.8f0 * column)) * 0.5f0 / sqrt(Float32(n))
        end
        rhs = ComplexF32[ComplexF32(sin(0.31f0 * row), cos(0.17f0 * row)) for row in 1:n]

        # Pinned, not inherited. This testset exists to catch orthogonality loss,
        # and orthogonality loss only shows up in a long run -- so the tolerance
        # has to be tight enough to keep the run long, independently of whatever
        # the production default is. Taking the default here would have quietly
        # shortened the case when that default loosened to 1e-5.
        function run(krylov_type, reorthogonalize; restart=0)
            x = zeros(ComplexF32, n)
            result = beat_gmres!(x, matrix, copy(rhs); krylov_type=krylov_type,
                                 reorthogonalize=reorthogonalize, restart=restart,
                                 tolerance=1.0e-6, max_iterations=2000)
            return result, x
        end

        float64_result, float64_x = run(ComplexF64, :dgks)
        @test float64_result.converged
        # The case must be long enough to be worth running. A test that
        # converges in five iterations cannot catch an orthogonality failure,
        # which is exactly how the original bug survived its own unit tests.
        @test float64_result.iterations >= 15
        # Independently recomputed, so it differs from the solver's own fused
        # residual by Float32 rounding. The bound is above 1e-6 for that
        # reason, not because the solve is loose: at N=400 the achievable true
        # residual in Float32 is only a few times sqrt(N)*eps.
        @test norm(matrix * float64_x - rhs) / norm(rhs) <= 3.0f-6

        # Two independent remedies must agree with each other. Agreement is the
        # evidence; neither count alone is.
        reorthogonalized_result, reorthogonalized_x = run(ComplexF32, :always)
        @test reorthogonalized_result.converged
        @test abs(reorthogonalized_result.iterations - float64_result.iterations) <= 2
        @test norm(reorthogonalized_x - float64_x) / norm(float64_x) < 1.0f-3

        # The failure the remedies protect against should be reachable here, or
        # the agreement assertions above are weak. But whether a Float32
        # recurrence loses orthogonality on a given system is a property of the
        # *host's* floating point, not of the code under test: this system
        # degrades 20x on an M1 Max and reportedly not at all on a Ryzen 7
        # 5825U. Failing there would report a microarchitecture, not a defect.
        #
        # So this warns rather than asserts. The agreement between the three
        # remedies stays a hard assertion; what is conditional is only how much
        # that agreement proves on this particular machine. The hard version of
        # this guard lives in scripts/validate_gmres_burton_miller.jl, against a
        # real operator, where the margin is 1000 iterations against 51.
        stalled_result, _ = run(ComplexF32, :never)
        if stalled_result.iterations <= 4 * float64_result.iterations
            @warn "Unreorthogonalized Float32 MGS did not degrade on this host, so " *
                  "the Krylov agreement assertions above are weaker here than intended." *
                  " single MGS: $(stalled_result.iterations) iterations, " *
                  "Float64: $(float64_result.iterations)."
        end
        @test stalled_result.iterations >= float64_result.iterations

        # A converging solver does not care what the restart is, as long as the
        # restart exceeds the count it converges in. An iteration count that
        # tracks the restart parameter is not an iteration count -- that was
        # the tell that identified the Float32 Arnoldi failure.
        for restart in (float64_result.iterations + 20, float64_result.iterations + 100, 0)
            restarted, _ = run(ComplexF64, :dgks; restart=restart)
            @test restarted.iterations == float64_result.iterations
        end
    end

    @testset "krylov precision and reorthogonalization parsing" begin
        @test beat_gmres_krylov_type("f64") === ComplexF64
        @test beat_gmres_krylov_type("") === ComplexF64
        @test beat_gmres_krylov_type("F32") === ComplexF32
        @test_throws ErrorException beat_gmres_krylov_type("f16")
        @test beat_gmres_reorthogonalization("dgks") === :dgks
        @test beat_gmres_reorthogonalization("always") === :always
        @test beat_gmres_reorthogonalization("never") === :never
        @test_throws ErrorException beat_gmres_reorthogonalization("sometimes")
    end

    @testset "an unreachable tolerance stalls out instead of burning the budget" begin
        # 1e-12 is below the Float32 residual floor, so no number of cycles
        # reaches it. The run must report the stall promptly and let the caller
        # fall back, not spend its whole allowance discovering that. It must
        # also not exceed the Krylov dimension per cycle.
        n = 40
        matrix = ComplexF32[
            ComplexF32(cos(0.5f0 * row * column), sin(0.25f0 * (row + column))) / Float32(n)
            for row in 1:n, column in 1:n
        ] + Matrix{ComplexF32}(1.5f0 * I, n, n)
        rhs = ComplexF32[ComplexF32(row / n, -row / (2n)) for row in 1:n]
        x = zeros(ComplexF32, n)
        result = beat_gmres!(x, matrix, rhs; max_iterations=5000, tolerance=1.0e-12)
        @test !result.converged
        @test result.iterations <= 2n
        # It still solved the system as well as Float32 permits.
        @test norm(matrix * x - rhs) / norm(rhs) < 1.0f-5
    end

    @testset "diagonal preconditioner tolerates a zero diagonal entry" begin
        matrix = ComplexF32[1 2; 3 0]
        inverse = beat_diagonal_preconditioner(matrix)
        @test inverse[1] == ComplexF32(1)
        @test inverse[2] == ComplexF32(1)
        @test all(isfinite, inverse)
    end
end

@testset "sweep assembly pipeline" begin
    GIB = 1024^3

    @testset "lookahead is derived from memory, not fixed" begin
        # 1,209 P1 dofs is ~12 MB a system: the depth cap binds, not memory.
        @test sweep_pipeline_depth(12_000_000, 16 * GIB, 40) == 4
        # 20,000 dofs is ~3.2 GB a system. Half of 16 GB holds two, and both are
        # spoken for -- the one being solved and the copy its factorization
        # makes -- so there is nothing left to run ahead with.
        @test sweep_pipeline_depth(3_200_000_000, 16 * GIB, 40) == 1
        # The same system on a larger device can run ahead, up to the cap.
        @test sweep_pipeline_depth(3_200_000_000, 64 * GIB, 40) == 4
        # Never further ahead than there are steps left, and never past the cap.
        @test sweep_pipeline_depth(12_000_000, 16 * GIB, 3) == 3
        @test sweep_pipeline_depth(12_000_000, 16 * GIB, 1) == 1
        @test sweep_pipeline_depth(12_000_000, 16 * GIB, 40; max_depth=2) == 2
        # And never below one prefetched step, which is what shipped before and
        # is affordable whenever the solve itself is.
        @test sweep_pipeline_depth(12_000_000, 0, 40) == 1
        @test sweep_pipeline_depth(3_200_000_000, 1_000_000, 40) == 1
    end

    @testset "steps are consumed in order, each paired with its own step" begin
        for depth in (1, 2, 4, 32)
            pipeline = start_sweep_assembly_pipeline(
                index -> (payload=10 * index, k=Float32(index)),
                12,
                depth,
                _ -> nothing,
            )
            taken = [take_sweep_assembly!(pipeline, index) for index in 1:12]
            @test [entry.payload for entry in taken] == collect(10:10:120)
            @test [entry.k for entry in taken] == Float32.(1:12)
            @test shutdown_sweep_assembly_pipeline!(pipeline, _ -> nothing) == 0
        end
    end

    @testset "a step built for another index is refused, never reported" begin
        pipeline = start_sweep_assembly_pipeline(identity, 6, 2, _ -> nothing)
        @test take_sweep_assembly!(pipeline, 1) == 1
        # Step 2 is what the producer has next. Accepting it as step 3 would
        # publish one frequency's field under another's label, and every number
        # downstream would still look plausible.
        @test_throws ErrorException take_sweep_assembly!(pipeline, 3)
        shutdown_sweep_assembly_pipeline!(pipeline, _ -> nothing)
    end

    @testset "cancelling releases every unconsumed step and does not hang" begin
        produced = Threads.Atomic{Int}(0)
        released = Threads.Atomic{Int}(0)
        note_release = _ -> (Threads.atomic_add!(released, 1); nothing)
        pipeline = start_sweep_assembly_pipeline(
            index -> (Threads.atomic_add!(produced, 1); index),
            512,
            4,
            note_release,
        )
        consumed = [take_sweep_assembly!(pipeline, index) for index in 1:3]
        @test consumed == [1, 2, 3]
        drained = shutdown_sweep_assembly_pipeline!(pipeline, note_release)
        @test drained >= 1
        # The producer stopped instead of running the sweep out, and every step
        # it built was either consumed or released: no GPU buffer is leaked.
        @test produced[] < 512
        @test produced[] == 3 + released[]
        @test shutdown_sweep_assembly_pipeline!(pipeline, note_release) == 0
    end

    @testset "a failing producer surfaces through the consumer" begin
        pipeline = start_sweep_assembly_pipeline(
            index -> index == 2 ? error("assembly failed") : index,
            6,
            1,
            _ -> nothing,
        )
        @test take_sweep_assembly!(pipeline, 1) == 1
        @test_throws Exception take_sweep_assembly!(pipeline, 2)
        shutdown_sweep_assembly_pipeline!(pipeline, _ -> nothing)
    end

    @testset "overlap is chosen from modelled times, not a dof count" begin
        saving(a, s) = sweep_overlap_saving_seconds(a, s; overlap_cost_s=0.005, host_slowdown=0.15)
        # sample_detailed on an M1 Pro: a 353 ms assembly hides a 150 ms GMRES
        # solve, less what sharing the machine costs the assembly.
        @test saving(0.353, 0.150) ≈ 0.145
        # A 620 ms LU outlasts the assembly, so the assembly is what is hidden,
        # less the solve's own slowdown.
        @test saving(0.353, 0.620) ≈ 0.353 - 0.15 * 0.620
        # Nothing worth hiding.
        @test saving(0.020, 0.002) < 0
        # A fast GPU against a long LU: the solve slows by more than the whole
        # assembly it would hide, so the overlap loses although both are large.
        @test saving(0.090, 0.800) < 0

        model_constants = (
            "BLAB_METAL_ASSEMBLY_DOF2_SECONDS" => nothing,
            "BLAB_METAL_ASSEMBLY_FIXED_SECONDS" => nothing,
            "BLAB_METAL_OVERLAP_COST_SECONDS" => nothing,
            "BLAB_METAL_OVERLAP_HOST_SLOWDOWN" => nothing,
        )
        plan(n; threads=4, setting="") =
            metal_sweep_overlap_plan(n, 1, :off; frequency_count=12, threads=threads, setting=setting)
        withenv(model_constants...) do
            @test plan(3502).enabled && plan(3502).reason == :model
            # The mesh the 1,900-dof threshold kept sequential, and lost 0.3 s on.
            @test plan(1390).enabled
            @test plan(3502).saving_model_s > plan(1390).saving_model_s
            @test !plan(200).enabled
            # Every symmetry copy is another pass over the element pairs.
            @test metal_fused_assembly_seconds(1000, 4) > metal_fused_assembly_seconds(1000, 1)
            # Overlap needs a second thread and a second frequency, whatever is set.
            @test plan(3502; threads=1).reason == :single_thread
            @test !plan(3502; threads=1, setting="1").enabled
            @test metal_sweep_overlap_plan(3502, 1, :off; frequency_count=1, threads=4, setting="").reason ==
                  :single_frequency
            # BLAB_METAL_PIPELINE decides in both directions when set.
            @test !plan(3502; setting="0").enabled
            @test plan(200; setting="1").enabled && plan(200; setting="1").reason == :override
        end
        # The constants describe the machine: one where overlapping costs more
        # than the solve it hides keeps the same mesh sequential.
        withenv(model_constants..., "BLAB_METAL_OVERLAP_COST_SECONDS" => "10") do
            @test !plan(3502).enabled
        end
        withenv(model_constants..., "BLAB_METAL_OVERLAP_COST_SECONDS" => "-1") do
            @test_throws ErrorException plan(3502)
        end
    end

    @testset "coupled pipeline is chosen from the run's own section times" begin
        # Multi_region_SAWMOD on an M1 Max, Metal, sequential medians: the GPU BEM stage and its
        # combination (0.81 + 0.10 s) outlast the FEM condensation beside them (0.50 s), so a
        # producer running a frequency ahead hides min(L, G + C - S).
        sawmod = (bem_operator_s=0.81, bem_combine_s=0.10, fem_task_s=0.50, host_rest_s=0.63)
        model = coupled_sweep_pipeline_saving_seconds(sawmod...)
        @test model.sequential_s ≈ 0.81 + 0.10 + 0.63
        @test model.saving_s ≈ min(0.63, 0.81 + 0.10 - 0.50)
        # F2B_FLH: a large FEM interior behind a small exterior. The FEM side already binds, so
        # the pipeline has nothing to hide (measured: 4% slower with it forced on).
        f2b = (bem_operator_s=0.14, bem_combine_s=0.11, fem_task_s=0.29, host_rest_s=0.11)
        @test coupled_sweep_pipeline_saving_seconds(f2b...).saving_s ≈ 0 atol = 1e-12
        # The saving is never negative and never exceeds either side it hides.
        for G in (0.1, 0.5, 1.0), S in (0.1, 0.5, 1.0), C in (0.0, 0.1), L in (0.0, 0.3, 1.0)
            saving = coupled_sweep_pipeline_saving_seconds(G, C, S, L).saving_s
            @test -1e-12 <= saving <= min(L, max(G + C - S, 0)) + 1e-12
            for R in (0.0, 0.2, 2.0)
                @test coupled_sweep_pipeline_saving_seconds(G, C, S, L, R).saving_s >= -1e-12
            end
        end
        # Host BEM work the producer does not take over (R) overlaps the FEM task in both
        # schedules, so it must not be charged to the serial tail: with P = G + C = 5, S = 4,
        # R = 5 and L = 1 the sequential frequency costs 11 and the pipelined one 6.
        @test coupled_sweep_pipeline_saving_seconds(4.5, 0.5, 4.0, 1.0, 5.0).saving_s ≈ 5.0

        coupled_plan(timings; kwargs...) = coupled_sweep_pipeline_plan(
            timings;
            remaining_frequencies=get(kwargs, :remaining, 39),
            bem_backend=get(kwargs, :backend, :metal),
            in_flight_bytes=get(kwargs, :bytes, 400 * 2^20),
            available_bytes=get(kwargs, :available, 32 * 2^30),
            threads=get(kwargs, :threads, 8),
            setting=get(kwargs, :setting, "auto"),
            min_saving=0.10,
        )
        @test coupled_plan(sawmod).enabled && coupled_plan(sawmod).reason == :model
        @test !coupled_plan(f2b).enabled && coupled_plan(f2b).reason == :model
        # `auto` pipelines Metal only; the CPU backend's BEM stage is host work too.
        @test coupled_plan(sawmod; backend=:cpu).reason == :backend
        # Two more operator sets must fit in half the free working set.
        @test coupled_plan(sawmod; available=1500 * 2^20).reason == :memory
        @test coupled_plan(sawmod; threads=1).reason == :single_thread
        @test !coupled_plan(sawmod; threads=1, setting="on").enabled
        @test coupled_plan(sawmod; remaining=1).reason == :single_frequency
        # The setting decides in both directions when it is not `auto`.
        @test !coupled_plan(sawmod; setting="off").enabled
        @test coupled_plan(f2b; setting="on").enabled && coupled_plan(f2b; setting="on").reason == :override
        @test_throws ErrorException coupled_plan(sawmod; setting="sometimes")
    end
end

@testset "rigid y0 half-space Green function" begin
    T = Float32
    direct_vertices = [
        SVector{3,T}(0, 0.2, 0),
        SVector{3,T}(0.04, 0.2, 0),
        SVector{3,T}(0, 0.2, 0.04),
    ]
    direct_mesh = BoundaryMesh(direct_vertices, [(1, 2, 3)], [1])
    full_vertices = vcat(
        direct_vertices,
        [SVector{3,T}(point[1], -point[2], point[3]) for point in direct_vertices],
    )
    # Reverse the reflected triangle so its outward normal is the physical
    # reflection of the direct triangle's normal.
    full_mesh = BoundaryMesh(full_vertices, [(1, 2, 3), (4, 6, 5)], [1, 1])
    direct_p1 = build_p1_space(direct_mesh)
    direct_dp0 = build_dp0_space(direct_mesh)
    full_p1 = build_p1_space(full_mesh)
    full_dp0 = build_dp0_space(full_mesh)
    rule = triangle_rule(T, 3)
    k = T(2pi * 80.0 / 343.0)

    direct_singular = build_singular_correction_cache(direct_mesh, 3)
    full_singular = build_singular_correction_cache(full_mesh, 3)
    half_space = assemble_regular_galerkin_operators(
        direct_mesh, direct_p1, direct_dp0, k, rule;
        backend=:cpu, skip_singular=false, singular_cache=direct_singular,
        symmetry_mode=:ground,
    )
    full_space = assemble_regular_galerkin_operators(
        full_mesh, full_p1, full_dp0, k, rule;
        backend=:cpu, skip_singular=false, singular_cache=full_singular,
    )

    @test rigid_ground_transform().signs == SVector{3,Int}(1, -1, 1)
    @test half_space.single_layer[:, 1] ≈
        full_space.single_layer[1:3, 1] + full_space.single_layer[1:3, 2] rtol=T(2e-5)
    @test half_space.adjoint_double_layer[:, 1] ≈
        full_space.adjoint_double_layer[1:3, 1] + full_space.adjoint_double_layer[1:3, 2] rtol=T(2e-5) atol=T(2e-7)
    @test half_space.double_layer ≈
        full_space.double_layer[1:3, 1:3] + full_space.double_layer[1:3, 4:6] rtol=T(2e-5) atol=T(2e-7)
    @test half_space.hypersingular ≈
        full_space.hypersingular[1:3, 1:3] + full_space.hypersingular[1:3, 4:6] rtol=T(2e-5) atol=T(2e-5)

    identity_off = assemble_l2_identity_matrix(direct_mesh, direct_p1, direct_dp0, rule, :p1, :p1)
    identity_ground = assemble_l2_identity_matrix(
        direct_mesh, direct_p1, direct_dp0, rule, :p1, :p1;
        symmetry_mode=:ground,
    )
    @test identity_ground == identity_off

    pressure = Complex{T}[1.0 + 0.2im, 0.7 - 0.1im, 1.2 + 0.05im]
    neumann = Complex{T}[0.3 - 0.2im]
    field_cache = build_field_evaluation_cache(direct_mesh, rule; symmetry_mode=:ground)
    mirrored_field = evaluate_galerkin_field_cpu(
        [SVector{3,T}(0.01, 0.6, 0.02), SVector{3,T}(0.01, -0.6, 0.02)],
        direct_mesh,
        pressure,
        neumann,
        k,
        field_cache,
    )
    @test mirrored_field[1] ≈ mirrored_field[2] rtol=T(2e-6) atol=T(2e-7)

    if cuda_available()
        cuda_regular = build_cuda_regular_assembly_cache(direct_mesh, rule)
        cuda_singular = BeatEngineCore.build_cuda_singular_correction_cache(
            direct_singular,
            direct_p1,
            direct_dp0,
        )
        cuda_image_singular = build_cuda_image_singular_correction_cache(
            direct_mesh,
            direct_p1,
            direct_dp0,
            3,
            eachindex(direct_mesh.faces),
            :ground,
        )
        cuda_half_space = assemble_regular_galerkin_operators(
            direct_mesh, direct_p1, direct_dp0, k, rule;
            skip_singular=false,
            device_cache=cuda_regular,
            singular_cache=direct_singular,
            device_singular_cache=cuda_singular,
            device_image_singular_cache=cuda_image_singular,
            symmetry_mode=:ground,
        )
        @test Array(cuda_half_space.single_layer) ≈ half_space.single_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_half_space.double_layer) ≈ half_space.double_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_half_space.adjoint_double_layer) ≈ half_space.adjoint_double_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_half_space.hypersingular) ≈ half_space.hypersingular rtol=T(5e-3) atol=T(5e-3)

        cuda_field_cache = build_cuda_field_evaluation_cache(field_cache)
        cuda_field = evaluate_galerkin_field_cuda(
            [SVector{3,T}(0.01, 0.6, 0.02), SVector{3,T}(0.01, -0.6, 0.02)],
            direct_mesh,
            pressure,
            neumann,
            k,
            cuda_field_cache,
        )
        @test cuda_field ≈ mirrored_field rtol=T(5e-4) atol=T(5e-6)
        release_operator_storage!(cuda_half_space)
        release_cuda_image_singular_correction_cache!(cuda_image_singular)
    end
end

@testset "close-pair higher-order correction" begin
    T = Float32
    vertices = [
        SVector{3,T}(0, 0, 0),
        SVector{3,T}(0.04, 0, 0),
        SVector{3,T}(0, 0.04, 0),
        SVector{3,T}(0, 0, 0.01),
        SVector{3,T}(0.04, 0, 0.01),
        SVector{3,T}(0, 0.04, 0.01),
    ]
    mesh = BoundaryMesh(vertices, [(1, 2, 3), (4, 5, 6)], [1, 1])
    p1 = build_p1_space(mesh)
    dp0 = build_dp0_space(mesh)
    base_rule = triangle_rule(T, 2)
    near_cache = build_near_correction_cache(mesh, [(1, 2, 4), (2, 1, 6)], 6)
    empty_near_cache = build_near_correction_cache(mesh, Tuple{Int,Int}[], 6)
    singular_cache = build_singular_correction_cache(mesh, 2)
    k = T(2pi * 100.0 / 343.0)

    @test near_cache.pair_count == 2
    @test empty_near_cache.pair_count == 0
    @test empty_near_cache.correction_orders == Int[]
    @test near_cache.correction_order == 6
    @test near_cache.correction_orders == [4, 6]
    @test length(near_cache.correction_rules[1].points) == 16
    @test length(near_cache.correction_rules[2].points) == 36
    @test sum(near_cache.correction_rules[1].weights) ≈ T(0.5) atol=T(1e-6)
    @test sum(near_cache.correction_rules[2].weights) ≈ T(0.5) atol=T(1e-6)

    base = assemble_regular_galerkin_operators(
        mesh, p1, dp0, k, base_rule;
        backend=:cpu, skip_singular=false, singular_cache=singular_cache,
    )
    corrected = assemble_regular_galerkin_operators(
        mesh, p1, dp0, k, base_rule;
        backend=:cpu, skip_singular=false, singular_cache=singular_cache,
        near_correction_cache=near_cache,
    )
    reference_forward = assemble_regular_galerkin_operators(
        mesh, p1, dp0, k, near_cache.correction_rules[1];
        backend=:cpu, skip_singular=false, singular_cache=singular_cache,
    )
    reference_reverse = assemble_regular_galerkin_operators(
        mesh, p1, dp0, k, near_cache.correction_rules[2];
        backend=:cpu, skip_singular=false, singular_cache=singular_cache,
    )

    @test corrected.near_pair_count == 2
    @test corrected.near_pair_quadrature_order == 6
    @test corrected.single_layer[1:3, 2] ≈ reference_forward.single_layer[1:3, 2] rtol=T(2e-5)
    @test corrected.double_layer[1:3, 4:6] ≈ reference_forward.double_layer[1:3, 4:6] rtol=T(2e-5) atol=T(2e-7)
    @test corrected.adjoint_double_layer[1:3, 2] ≈ reference_forward.adjoint_double_layer[1:3, 2] rtol=T(2e-5) atol=T(2e-7)
    @test corrected.hypersingular[1:3, 4:6] ≈ reference_forward.hypersingular[1:3, 4:6] rtol=T(2e-5) atol=T(2e-5)
    @test corrected.single_layer[4:6, 1] ≈ reference_reverse.single_layer[4:6, 1] rtol=T(2e-5)
    @test norm(corrected.single_layer[1:3, 2] - base.single_layer[1:3, 2]) > T(1e-9)

    ground_image = SymmetryTransform(:ground_image, SVector{3,Int}(1, -1, 1), -1)
    image_cache = build_near_correction_cache(
        mesh,
        [(1, 2)],
        6;
        trial_transform=ground_image,
    )
    @test image_cache.pair_count == 1
    @test image_cache.trial_transform == ground_image
    combined_image_corrected = assemble_regular_galerkin_operators(
        mesh, p1, dp0, k, base_rule;
        backend=:cpu, skip_singular=false, singular_cache=singular_cache,
        near_correction_cache=near_cache,
        image_near_correction_cache=image_cache,
        symmetry_mode=:ground,
    )
    @test combined_image_corrected.near_pair_count == 3
    @test all(isfinite, real.(combined_image_corrected.single_layer))

    image_mesh = BoundaryMesh(
        [
            SVector{3,T}(0.01, 0, 0),
            SVector{3,T}(0.01, 0.04, 0),
            SVector{3,T}(0.01, 0, 0.04),
        ],
        [(1, 2, 3)],
        [1],
    )
    image_p1 = build_p1_space(image_mesh)
    image_dp0 = build_dp0_space(image_mesh)
    x_image = SymmetryTransform(:reflect_x, SVector{3,Int}(-1, 1, 1), -1)
    reflected_near_cache = build_near_correction_cache(
        image_mesh,
        [(1, 1)],
        6;
        trial_transform=x_image,
    )
    image_singular_cache = build_singular_correction_cache(image_mesh, 2)
    reflected_corrected = assemble_regular_galerkin_operators(
        image_mesh, image_p1, image_dp0, k, base_rule;
        backend=:cpu, skip_singular=false, singular_cache=image_singular_cache,
        near_correction_cache=reflected_near_cache, symmetry_mode=:x,
    )
    reflected_reference = assemble_regular_galerkin_operators(
        image_mesh, image_p1, image_dp0, k, reflected_near_cache.correction_rules[1];
        backend=:cpu, skip_singular=false, singular_cache=image_singular_cache,
        symmetry_mode=:x,
    )
    @test reflected_corrected.single_layer ≈ reflected_reference.single_layer rtol=T(2e-5)
    @test reflected_corrected.double_layer ≈ reflected_reference.double_layer rtol=T(2e-5) atol=T(2e-7)
    @test reflected_corrected.adjoint_double_layer ≈ reflected_reference.adjoint_double_layer rtol=T(2e-5) atol=T(2e-7)
    @test reflected_corrected.hypersingular ≈ reflected_reference.hypersingular rtol=T(2e-5) atol=T(2e-5)

    if cuda_available()
        cuda_regular = build_cuda_regular_assembly_cache(mesh, base_rule)
        cuda_singular = BeatEngineCore.build_cuda_singular_correction_cache(singular_cache, p1, dp0)
        cuda_near = build_cuda_near_correction_cache(near_cache, p1, dp0)
        cuda_corrected = assemble_regular_galerkin_operators(
            mesh, p1, dp0, k, base_rule;
            skip_singular=false,
            device_cache=cuda_regular,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular,
            near_correction_cache=near_cache,
            device_near_correction_cache=cuda_near,
        )
        @test cuda_corrected.near_pair_count == near_cache.pair_count
        @test Array(cuda_corrected.single_layer) ≈ corrected.single_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_corrected.double_layer) ≈ corrected.double_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_corrected.adjoint_double_layer) ≈ corrected.adjoint_double_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_corrected.hypersingular) ≈ corrected.hypersingular rtol=T(5e-3) atol=T(5e-3)
        cuda_image_near = build_cuda_near_correction_cache(image_cache, p1, dp0)
        cuda_image_singular = build_cuda_image_singular_correction_cache(
            mesh, p1, dp0, 2, eachindex(mesh.faces), :ground,
        )
        cuda_combined = assemble_regular_galerkin_operators(
            mesh, p1, dp0, k, base_rule;
            skip_singular=false,
            device_cache=cuda_regular,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular,
            device_image_singular_cache=cuda_image_singular,
            near_correction_cache=near_cache,
            device_near_correction_cache=cuda_near,
            image_near_correction_cache=image_cache,
            device_image_near_correction_cache=cuda_image_near,
            symmetry_mode=:ground,
        )
        @test cuda_combined.near_pair_count == combined_image_corrected.near_pair_count
        @test Array(cuda_combined.single_layer) ≈ combined_image_corrected.single_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_combined.double_layer) ≈ combined_image_corrected.double_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_combined.adjoint_double_layer) ≈ combined_image_corrected.adjoint_double_layer rtol=T(5e-3) atol=T(5e-5)
        @test Array(cuda_combined.hypersingular) ≈ combined_image_corrected.hypersingular rtol=T(5e-3) atol=T(5e-3)

        ground_identity_p1_p1 = assemble_l2_identity_matrix(
            mesh, p1, dp0, base_rule, :p1, :p1; symmetry_mode=:ground,
        )
        ground_identity_p1_dp0 = assemble_l2_identity_matrix(
            mesh, p1, dp0, base_rule, :p1, :dp0; symmetry_mode=:ground,
        )
        ground_identity_cache = build_cuda_burton_miller_identity_cache(
            ground_identity_p1_p1, ground_identity_p1_dp0, T,
        )
        direct_q = Complex{T}[Complex{T}(0, 1), Complex{T}(0.25, -0.5)]
        d_direct_q = CUDA_MODULE.CuArray(direct_q)
        direct_coupling = Complex{T}(0, 1) / k
        expected_direct_lhs = (
            Complex{T}(0.5) .* ground_identity_cache.identity_p1_p1 .-
            cuda_combined.double_layer .+
            direct_coupling .* cuda_combined.hypersingular
        )
        expected_direct_rhs = (
            -cuda_combined.single_layer .-
            direct_coupling .* (
                cuda_combined.adjoint_double_layer .+
                Complex{T}(0.5) .* ground_identity_cache.identity_p1_dp0
            )
        ) * d_direct_q
        corrected_direct_system = assemble_burton_miller_neumann_system_cuda(
            mesh,
            p1,
            dp0,
            d_direct_q,
            k,
            base_rule;
            device_cache=cuda_regular,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular,
            device_image_singular_cache=cuda_image_singular,
            near_correction_cache=near_cache,
            device_near_correction_cache=cuda_near,
            image_near_correction_cache=image_cache,
            device_image_near_correction_cache=cuda_image_near,
            symmetry_mode=:ground,
        )
        @test corrected_direct_system.near_pair_count == combined_image_corrected.near_pair_count
        @test Array(corrected_direct_system.matrix) ≈ Array(expected_direct_lhs) rtol=T(5e-3) atol=T(5e-4)
        @test Array(corrected_direct_system.rhs) ≈ Array(expected_direct_rhs) rtol=T(5e-3) atol=T(5e-4)
        # The same near/image/singular geometry cache is valid in either convention.
        with_phasor_convention(POSITIVE_TIME_PHASOR) do
            positive_q = CUDA_MODULE.CuArray(conj.(direct_q))
            positive_system = assemble_burton_miller_neumann_system_cuda(
                mesh, p1, dp0, positive_q, k, base_rule;
                device_cache=cuda_regular, singular_cache=singular_cache,
                device_singular_cache=cuda_singular, device_image_singular_cache=cuda_image_singular,
                near_correction_cache=near_cache, device_near_correction_cache=cuda_near,
                image_near_correction_cache=image_cache, device_image_near_correction_cache=cuda_image_near,
                symmetry_mode=:ground,
            )
            @test isapprox(Array(positive_system.matrix), conj.(Array(expected_direct_lhs)); rtol=T(5e-3), atol=T(5e-4))
            @test isapprox(Array(positive_system.rhs), conj.(Array(expected_direct_rhs)); rtol=T(5e-3), atol=T(5e-4))
            positive_rhs = assemble_burton_miller_rhs_cuda(
                mesh, p1, dp0, positive_q, k, base_rule;
                device_cache=cuda_regular, singular_cache=singular_cache,
                device_singular_cache=cuda_singular, device_image_singular_cache=cuda_image_singular,
                near_correction_cache=near_cache, device_near_correction_cache=cuda_near,
                image_near_correction_cache=image_cache, device_image_near_correction_cache=cuda_image_near,
                symmetry_mode=:ground,
            )
            @test isapprox(Array(positive_rhs), conj.(Array(expected_direct_rhs)); rtol=T(5e-3), atol=T(5e-4))
            CUDA_MODULE.unsafe_free!(positive_rhs)
            CUDA_MODULE.unsafe_free!(positive_q)
            release_burton_miller_system_cuda!(positive_system)
        end
        release_burton_miller_system_cuda!(corrected_direct_system)
        CUDA_MODULE.unsafe_free!(expected_direct_lhs)
        CUDA_MODULE.unsafe_free!(expected_direct_rhs)
        CUDA_MODULE.unsafe_free!(d_direct_q)
        release_cuda_burton_miller_identity_cache!(ground_identity_cache)
        release_operator_storage!(cuda_combined)
        release_cuda_image_singular_correction_cache!(cuda_image_near)
        release_cuda_image_singular_correction_cache!(cuda_image_singular)
        release_operator_storage!(cuda_corrected)
        release_cuda_image_singular_correction_cache!(cuda_near)
    end
end

@testset "metal production pipeline" begin
    if !metal_available()
        @test_skip "Metal unavailable; skipping Metal-only BEAT Engine tests."
    else
        # Each arm gets the mesh that is a fundamental domain for it. Folding
        # mirror images onto a mesh that already spans both sides of the plane
        # double-counts and leaves the operator near-singular.
        for (mesh_name, symmetry_mode) in (
            ("sample.msh", :off),
            ("sample_half.msh", :x),
            ("sample_quarter.msh", :xy),
        )
            mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", mesh_name), Float32(0.001))
            mesh = snap_symmetry_planes(mesh, symmetry_mode)
            validate_symmetry_fundamental_domain!(mesh, symmetry_mode)
            p1 = build_p1_space(mesh)
            dp0 = build_dp0_space(mesh)
            rule = triangle_rule(Float32, 2)
            k = Float32(2pi * 1500.0 / 343.0)
            singular_cache = build_singular_correction_cache(mesh, 2)
            identity_p1_p1 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=symmetry_mode)
            identity_p1_dp0 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=symmetry_mode)
            device_cache = build_metal_regular_assembly_cache(
                mesh, p1, dp0, rule; singular_order=2, symmetry_mode=symmetry_mode,
            )
            device_singular_cache = build_metal_singular_correction_cache(singular_cache)

            operators = assemble_regular_galerkin_operators(
                mesh, p1, dp0, k, rule;
                skip_singular=false, singular_order=2, backend=:metal,
                device_cache=device_cache, singular_cache=singular_cache,
                device_singular_cache=device_singular_cache, symmetry_mode=symmetry_mode,
            )
            @test get(operators, :on_gpu, false)
            @test operators.regular_pairs > 0
            @test operators.singular_pairs == singular_cache.pair_count

            # The coupled and exterior drivers both hand the operators to the
            # host before the dense solve, because Metal.jl has no GPU LU.
            host_operators = metal_host_operators(operators)
            @test host_operators.single_layer isa Matrix{ComplexF32}
            reference_lhs, reference_rhs_operator = BeatEngineCore.burton_miller_neumann_matrices(
                host_operators, identity_p1_p1, identity_p1_dp0, k,
            )

            drive_count = 3
            q_neumann = ComplexF32[
                ComplexF32(sin(Float32(0.7 * row + 1.3 * column)), cos(Float32(0.4 * row - 0.9 * column)))
                for row in 1:dp0.global_dof_count, column in 1:drive_count
            ]
            rhs_reference = reference_rhs_operator * q_neumann
            release_operator_storage!(host_operators)

            fused_matrices = Matrix{ComplexF32}[]
            fused_rhss = Matrix{ComplexF32}[]
            # Twice, so the assertion below is about reproducibility rather
            # than about one lucky ordering.
            for _ in 1:2
                fused = assemble_burton_miller_neumann_system_metal(
                    mesh, p1, dp0, q_neumann, k, rule;
                    device_cache=device_cache, singular_cache=singular_cache,
                    device_singular_cache=device_singular_cache,
                    identity_p1_p1=identity_p1_p1, identity_p1_dp0=identity_p1_dp0,
                    singular_order=2, symmetry_mode=symmetry_mode,
                )
                METAL_MODULE.synchronize()
                push!(fused_matrices, Array(fused.matrix))
                push!(fused_rhss, Array(fused.rhs))
                release_metal_burton_miller_system!(fused)
            end

            @test size(fused_matrices[1]) == (p1.global_dof_count, p1.global_dof_count)
            @test size(fused_rhss[1]) == (p1.global_dof_count, drive_count)

            # The gather write-back exists so the singular correction lands in
            # a fixed order. Bit-identical, not approximately equal: an atomic
            # scatter fails this and the whole point of the gather is that it
            # cannot.
            @test fused_matrices[1] == fused_matrices[2]
            @test fused_rhss[1] == fused_rhss[2]

            lhs_scale = max(norm(reference_lhs), eps(Float32))
            rhs_scale = max(norm(rhs_reference), eps(Float32))
            @test norm(fused_matrices[1] - reference_lhs) / lhs_scale < 1.0f-5
            @test norm(fused_rhss[1] - rhs_reference) / rhs_scale < 1.0f-5

            pressure = lu(copy(fused_matrices[1])) \ fused_rhss[1]
            reference_pressure = lu(copy(reference_lhs)) \ rhs_reference
            @test norm(pressure - reference_pressure) / max(norm(reference_pressure), eps(Float32)) < 1.0f-4

            release_metal_singular_correction_cache!(device_singular_cache)
            release_metal_regular_assembly_cache!(device_cache)
        end
    end
end

@testset "cuda production pipeline" begin
    if !cuda_available()
        @test_skip "CUDA unavailable; skipping CUDA-only BEAT Engine tests."
    else
        mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample.msh"), Float32(0.001))
        p1 = build_p1_space(mesh)
        dp0 = build_dp0_space(mesh)
        rule = triangle_rule(Float32, 2)
        k = Float32(2pi * 1000.0 / 343.0)
        element_indices = 1:min(16, length(mesh.faces))
        singular_cache = build_singular_correction_cache(mesh, 2, element_indices)
        cuda_cache = build_cuda_regular_assembly_cache(mesh, rule; element_indices=element_indices)
        cuda_singular_cache = BeatEngineCore.build_cuda_singular_correction_cache(singular_cache, p1, dp0)

        operators = assemble_regular_galerkin_operators(
            mesh,
            p1,
            dp0,
            k,
            rule;
            skip_singular=false,
            singular_order=2,
            element_indices=element_indices,
            device_cache=cuda_cache,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular_cache,
        )

        @test get(operators, :on_gpu, false)
        @test operators.regular_assembly_mode == :serial_pair_batched
        @test operators.regular_kernel_mode == "serial_pair_batched"
        @test operators.regular_pairs > 0
        @test operators.singular_pairs == singular_cache.pair_count
        @test BeatEngineCore._cuda_use_matrix_free_burton_miller_rhs(operators)

        identity_p1_p1 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1)
        identity_p1_dp0 = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0)
        identity_cache = build_cuda_burton_miller_identity_cache(identity_p1_p1, identity_p1_dp0, Float32)
        q_neumann = zeros(ComplexF32, length(mesh.faces))
        q_neumann[1] = ComplexF32(0, 1)
        d_q_neumann = CUDA_MODULE.CuArray(q_neumann)
        coupling = ComplexF32(0, 1) / k
        d_expected_rhs = (
            -operators.single_layer .-
            coupling .* (operators.adjoint_double_layer .+ ComplexF32(0.5) .* identity_cache.identity_p1_dp0)
        ) * d_q_neumann
        d_expected_lhs = (
            ComplexF32(0.5) .* identity_cache.identity_p1_p1 .-
            operators.double_layer .+
            coupling .* operators.hypersingular
        )
        d_matrix_free_rhs = BeatEngineCore._cuda_burton_miller_rhs(operators, identity_cache, d_q_neumann, coupling)
        direct_timing = Dict{String,Float64}()
        direct_system = assemble_burton_miller_neumann_system_cuda(
            mesh,
            p1,
            dp0,
            d_q_neumann,
            k,
            rule;
            device_cache=cuda_cache,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular_cache,
            timing=direct_timing,
        )
        @test direct_system.assembly_mode == :direct_burton_miller
        @test Array(direct_system.matrix) ≈ Array(d_expected_lhs) rtol=2f-5 atol=2f-6
        @test Array(direct_system.rhs) ≈ Array(d_expected_rhs) rtol=2f-5 atol=2f-6
        @test haskey(direct_timing, "direct_system_regular")
        d_direct_rhs_only = assemble_burton_miller_rhs_cuda(
            mesh,
            p1,
            dp0,
            d_q_neumann,
            k,
            rule;
            device_cache=cuda_cache,
            singular_cache=singular_cache,
            device_singular_cache=cuda_singular_cache,
        )
        @test Array(d_direct_rhs_only) ≈ Array(d_expected_rhs) rtol=2f-5 atol=2f-6
        CUDA_MODULE.unsafe_free!(d_direct_rhs_only)
        direct_pressure = solve_burton_miller_system_cuda!(direct_system)
        @test Array(d_matrix_free_rhs) ≈ Array(d_expected_rhs) rtol=2f-5
        CUDA_MODULE.unsafe_free!(d_q_neumann)
        CUDA_MODULE.unsafe_free!(d_expected_lhs)
        CUDA_MODULE.unsafe_free!(d_expected_rhs)
        CUDA_MODULE.unsafe_free!(d_matrix_free_rhs)

        pressure = solve_burton_miller_neumann(operators, identity_cache, q_neumann, k)
        release_cuda_burton_miller_identity_cache!(identity_cache)

        @test length(pressure) == p1.global_dof_count
        @test direct_pressure ≈ pressure rtol=2f-4 atol=2f-5
        @test all(isfinite, real.(pressure))
        @test all(isfinite, imag.(pressure))

        field_cache = build_cuda_field_evaluation_cache(build_field_evaluation_cache(mesh, rule))
        eval_points = fibonacci_sphere(8, Float32(2.0))
        field = evaluate_galerkin_field_cuda(eval_points, mesh, pressure, q_neumann, k, field_cache)
        @test length(field) == length(eval_points)
        @test all(isfinite, real.(field))
        @test all(isfinite, imag.(field))

        release_operator_storage!(operators)

        symmetry_mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample_quarter.msh"), Float32(0.001))
        symmetry_p1 = build_p1_space(symmetry_mesh)
        symmetry_dp0 = build_dp0_space(symmetry_mesh)
        symmetry_indices = eachindex(symmetry_mesh.faces)
        symmetry_singular_cache = build_singular_correction_cache(symmetry_mesh, 2, symmetry_indices)
        symmetry_cuda_cache = build_cuda_regular_assembly_cache(symmetry_mesh, rule; element_indices=symmetry_indices)
        symmetry_cuda_singular_cache = BeatEngineCore.build_cuda_singular_correction_cache(
            symmetry_singular_cache,
            symmetry_p1,
            symmetry_dp0,
        )
        image_cache = build_cuda_image_singular_correction_cache(
            symmetry_mesh,
            symmetry_p1,
            symmetry_dp0,
            2,
            symmetry_indices,
            :xy,
        )
        image_timing = Dict{String,Float64}()
        symmetry_operators = assemble_regular_galerkin_operators(
            symmetry_mesh,
            symmetry_p1,
            symmetry_dp0,
            k,
            rule;
            skip_singular=false,
            singular_order=2,
            element_indices=symmetry_indices,
            device_cache=symmetry_cuda_cache,
            singular_cache=symmetry_singular_cache,
            device_singular_cache=symmetry_cuda_singular_cache,
            device_image_singular_cache=image_cache,
            symmetry_mode=:xy,
            timing=image_timing,
        )
        @test image_cache.pair_count > 0
        @test symmetry_operators.image_singular_pairs == image_cache.pair_count
        @test image_timing["image_singular_correction_cuda_cache_build"] == 0.0
        @test !BeatEngineCore._cuda_use_matrix_free_burton_miller_rhs(symmetry_operators)

        symmetry_identity_p1_p1 = assemble_l2_identity_matrix(
            symmetry_mesh, symmetry_p1, symmetry_dp0, rule, :p1, :p1; symmetry_mode=:xy,
        )
        symmetry_identity_p1_dp0 = assemble_l2_identity_matrix(
            symmetry_mesh, symmetry_p1, symmetry_dp0, rule, :p1, :dp0; symmetry_mode=:xy,
        )
        symmetry_identity_cache = build_cuda_burton_miller_identity_cache(
            symmetry_identity_p1_p1, symmetry_identity_p1_dp0, Float32,
        )
        symmetry_q = zeros(ComplexF32, symmetry_dp0.global_dof_count)
        symmetry_q[1] = ComplexF32(0, 1)
        d_symmetry_q = CUDA_MODULE.CuArray(symmetry_q)
        symmetry_expected_lhs = (
            ComplexF32(0.5) .* symmetry_identity_cache.identity_p1_p1 .-
            symmetry_operators.double_layer .+
            coupling .* symmetry_operators.hypersingular
        )
        symmetry_expected_rhs = (
            -symmetry_operators.single_layer .-
            coupling .* (
                symmetry_operators.adjoint_double_layer .+
                ComplexF32(0.5) .* symmetry_identity_cache.identity_p1_dp0
            )
        ) * d_symmetry_q
        symmetry_direct_system = assemble_burton_miller_neumann_system_cuda(
            symmetry_mesh,
            symmetry_p1,
            symmetry_dp0,
            d_symmetry_q,
            k,
            rule;
            device_cache=symmetry_cuda_cache,
            singular_cache=symmetry_singular_cache,
            device_singular_cache=symmetry_cuda_singular_cache,
            device_image_singular_cache=image_cache,
            symmetry_mode=:xy,
        )
        @test symmetry_direct_system.image_singular_pairs == image_cache.pair_count
        @test Array(symmetry_direct_system.matrix) ≈ Array(symmetry_expected_lhs) rtol=5f-4 atol=5f-5
        @test Array(symmetry_direct_system.rhs) ≈ Array(symmetry_expected_rhs) rtol=5f-4 atol=5f-5
        symmetry_rhs_only = assemble_burton_miller_rhs_cuda(
            symmetry_mesh,
            symmetry_p1,
            symmetry_dp0,
            d_symmetry_q,
            k,
            rule;
            device_cache=symmetry_cuda_cache,
            singular_cache=symmetry_singular_cache,
            device_singular_cache=symmetry_cuda_singular_cache,
            device_image_singular_cache=image_cache,
            symmetry_mode=:xy,
        )
        @test Array(symmetry_rhs_only) ≈ Array(symmetry_expected_rhs) rtol=5f-4 atol=5f-5
        CUDA_MODULE.unsafe_free!(symmetry_rhs_only)
        # The Spark-style path: x/xy images, image-singular corrections and row
        # weights, with every excitation taken from the mapping in one assembly.
        symmetry_units = CUDA_MODULE.ones(ComplexF32, symmetry_dp0.global_dof_count)
        symmetry_operator_system = assemble_burton_miller_neumann_system_cuda(
            symmetry_mesh,
            symmetry_p1,
            symmetry_dp0,
            symmetry_units,
            k,
            rule;
            device_cache=symmetry_cuda_cache,
            singular_cache=symmetry_singular_cache,
            device_singular_cache=symmetry_cuda_singular_cache,
            device_image_singular_cache=image_cache,
            symmetry_mode=:xy,
            assemble_operator=true,
        )
        @test size(symmetry_operator_system.rhs) == (symmetry_p1.global_dof_count, symmetry_dp0.global_dof_count)
        @test Array(symmetry_operator_system.matrix) ≈ Array(symmetry_direct_system.matrix) rtol=2f-5 atol=2f-6
        @test Array(symmetry_operator_system.rhs * d_symmetry_q) ≈ Array(symmetry_direct_system.rhs) rtol=2f-5 atol=2f-6
        release_burton_miller_system_cuda!(symmetry_operator_system)
        CUDA_MODULE.unsafe_free!(symmetry_units)
        symmetry_columns_q = zeros(ComplexF32, symmetry_dp0.global_dof_count, 3)
        symmetry_columns_q[:, 1] = symmetry_q
        symmetry_columns_q[:, 2] = ComplexF32.(range(-1, 1; length=symmetry_dp0.global_dof_count)) .* ComplexF32(0.3, -0.7)
        symmetry_columns_q[end, 3] = ComplexF32(2, 1)
        d_symmetry_columns_q = CUDA_MODULE.CuArray(symmetry_columns_q)
        symmetry_columns_expected = (
            -symmetry_operators.single_layer .-
            coupling .* (
                symmetry_operators.adjoint_double_layer .+
                ComplexF32(0.5) .* symmetry_identity_cache.identity_p1_dp0
            )
        ) * d_symmetry_columns_q
        symmetry_columns_rhs = Dict{Symbol,Matrix{ComplexF32}}()
        for rhs_mode in (:cached_operator, :matrix_free)
            columns_system = assemble_burton_miller_neumann_system_columns_cuda(
                symmetry_mesh,
                symmetry_p1,
                symmetry_dp0,
                d_symmetry_columns_q,
                k,
                rule;
                rhs_mode=rhs_mode,
                device_cache=symmetry_cuda_cache,
                singular_cache=symmetry_singular_cache,
                device_singular_cache=symmetry_cuda_singular_cache,
                device_image_singular_cache=image_cache,
                symmetry_mode=:xy,
            )
            @test columns_system.rhs_mode == rhs_mode
            @test (columns_system.rhs_operator_bytes > 0) == (rhs_mode == :cached_operator)
            @test Array(columns_system.matrix) ≈ Array(symmetry_expected_lhs) rtol=5f-4 atol=5f-5
            symmetry_columns_rhs[rhs_mode] = Array(columns_system.rhs)
            @test symmetry_columns_rhs[rhs_mode] ≈ Array(symmetry_columns_expected) rtol=5f-4 atol=5f-5
            release_burton_miller_system_cuda!(columns_system)
        end
        @test symmetry_columns_rhs[:cached_operator] ≈ symmetry_columns_rhs[:matrix_free] rtol=2f-5 atol=2f-6
        CUDA_MODULE.unsafe_free!(d_symmetry_columns_q)
        CUDA_MODULE.unsafe_free!(symmetry_columns_expected)
        release_burton_miller_system_cuda!(symmetry_direct_system)
        CUDA_MODULE.unsafe_free!(symmetry_expected_lhs)
        CUDA_MODULE.unsafe_free!(symmetry_expected_rhs)
        CUDA_MODULE.unsafe_free!(d_symmetry_q)
        release_cuda_burton_miller_identity_cache!(symmetry_identity_cache)
        release_operator_storage!(symmetry_operators)
        release_cuda_image_singular_correction_cache!(image_cache)
    end
end

if cuda_available()
    include(joinpath(@__DIR__, "coupled_bem_cuda_tests.jl"))
    include(joinpath(@__DIR__, "cuda_interface_radiation_tests.jl"))
end

include(joinpath(@__DIR__, "interface_velocity_tests.jl"))

include(joinpath(@__DIR__, "thermoviscous_tests.jl"))
include(joinpath(@__DIR__, "thermoviscous_driver_tests.jl"))
include(joinpath(@__DIR__, "output_error_estimate_driver_tests.jl"))
include(joinpath(@__DIR__, "porous_material_tests.jl"))
include(joinpath(@__DIR__, "porous_driver_tests.jl"))
include(joinpath(@__DIR__, "region_seam_tests.jl"))
include(joinpath(@__DIR__, "porous_coupled_tests.jl"))
include(joinpath(@__DIR__, "air_only_pinned_tests.jl"))
get(ENV, "BEAT_RUN_POROUS_CONVERGENCE", "0") == "1" && include(joinpath(@__DIR__, "porous_convergence_tests.jl"))
# Required standalone thin-air qualification: exterior_coupled_agreement_tests.jl.
# Its runtime exceeds the default-suite budget; see docs/ExteriorCoupledQualification.md.
