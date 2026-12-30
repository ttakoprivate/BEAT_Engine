# Issue #21: the condensed CUDA path (BLAB_CUDA_CONDENSED=on) on the CPU. The two CUDA calls go
# through `CUDA_CONDENSED_HOOKS`: the "device" assembly returns the CPU Burton-Miller A and compact C,
# and the "device" arrays are host copies, so everything after the GPU kernels -- download, adopt-A,
# flux elimination, upload, factor release -- runs exactly as on CUDA.
module FakeCondensedCuda
using LinearAlgebra
struct OutOfGPUMemoryError <: Exception end
const uploads = Ref(0)
const freed = Ref(0)
const refuse_upload = Ref(false)
function CuArray(x)
    refuse_upload[] && throw(OutOfGPUMemoryError())
    uploads[] += 1
    return copy(x)
end
unsafe_free!(x) = (freed[] += 1; nothing)
synchronize() = nothing
end

@testset "CUDA condensed switch and defaults (issue #21)" begin
    CC = BeatEngineCoupledCondensed
    names = ("BLAB_CUDA_CONDENSED", "BLAB_COUPLED_TRANSDUCER_CONDENSATION", "BLAB_COUPLED_INTERFACE_FLUX_ELIMINATION",
             "BLAB_COUPLED_FEM_SOLVER", "BLAB_COUPLED_DENSE_REFINEMENT", "BLAB_COUPLED_DENSE_FLOAT64",
             "BLAB_CUDA_CONDENSED_DENSE_LU", "BLAB_CUDA_COUPLED_ADOPT_A")
    withenv((name => nothing for name in names)...) do
        @test !CC._cuda_condensed_enabled() && !CC._condensed_backend_supported(:cuda)
        @test CC._interface_elimination_request(:cuda) == (:none, false)
        @test CC._fem_solver_selection(:cuda) == :umfpack
        withenv("BLAB_CUDA_CONDENSED" => "on") do
            @test CC._condensed_backend_supported(:cuda)
            # Unset switches take the Metal defaults.
            @test CC._transducer_condensation_mode(:cuda) == CC._transducer_condensation_mode(:metal)
            @test CC._interface_elimination_request(:cuda) == CC._interface_elimination_request(:metal) == (:flux, false)
            @test CC._fem_solver_selection(:cuda) == :umfpack     # julia_cuda ships no MUMPS_seq_jll
            @test withenv(() -> CC._fem_solver_selection(:cuda), "BLAB_COUPLED_FEM_SOLVER" => "mumps") == :mumps
            @test CC._dense_refinement_enabled(:cuda) && CC._dense_double_assembly(:cuda)
            @test CC._cuda_condensed_dense_lu() == :device && CC._adopt_enabled(:cuda)
            @test CC._defaults_backend(:rocm) == :rocm
        end
        @test_throws "BLAB_CUDA_CONDENSED" withenv(CC._cuda_condensed_enabled, "BLAB_CUDA_CONDENSED" => "auto")
        @test_throws "BLAB_CUDA_CONDENSED_DENSE_LU" withenv(CC._cuda_condensed_dense_lu, "BLAB_CUDA_CONDENSED_DENSE_LU" => "gpu")
        @test_throws "BLAB_CUDA_COUPLED_ADOPT_A" withenv(() -> CC._adopt_enabled(:cuda), "BLAB_CUDA_COUPLED_ADOPT_A" => "1")
    end
end

@testset "CUDA combined download: adopt and release own the memory once" begin
    CC = BeatEngineCoupledCondensed
    a = ComplexF32[1 2im; 3 4]
    c = ComplexF32[5; 6im;;]
    host = CC._host_combined_operators(a, c, [2], 3, 4)
    @test host.adoptable && host.a == a && host.c == c && host.a !== a
    @test host.adopt(5) === nothing                      # larger than the reserved room
    address, n = host.adopt(4)
    @test n == 2 && host.adopt(4) === nothing            # ownership moved once
    host.release()                                       # no double free after adoption
    grown = CC.adopt_square_storage(address, 2, 4)
    @test grown[1:2, 1:2] == a && iszero(grown[3:4, :]) && iszero(grown[:, 3:4])
    plain = CC._host_combined_operators(ComplexF64.(a), c, nothing, 1, 4)
    @test !plain.adoptable && plain.adopt(4) === nothing && plain.a == a
    small = CC._host_combined_operators(a, c, nothing, 1, 0)
    @test !small.adoptable
    unadopted = CC._host_combined_operators(a, c, nothing, 1, 3)
    unadopted.release(); unadopted.release()             # idempotent
    @test unadopted.adopt(3) === nothing
    @test_throws DimensionMismatch CC._host_combined_operators(ComplexF32[1 2], c, nothing, 1, 0)
end

struct ThrowingCopy <: AbstractMatrix{ComplexF32}
    size::Tuple{Int,Int}
end
Base.size(m::ThrowingCopy) = m.size
Base.getindex(::ThrowingCopy, ::Int, ::Int) = error("injected copy failure")

@testset "CUDA combined download frees the reserved A on every error path (review #30)" begin
    CC = BeatEngineCoupledCondensed
    allocated = Ref(0); freed = Ref(0)
    allocate(bytes) = (allocated[] += 1; Libc.malloc(bytes))
    free(address) = (freed[] += 1; Libc.free(address))
    reset() = (allocated[] = 0; freed[] = 0)
    a = ComplexF32[1 2im; 3 4]
    c = ComplexF32[5; 6im;;]
    # A copy fails, then the C copy fails: the reserved block is freed at once.
    for (bad_a, bad_c) in ((ThrowingCopy((2, 2)), c), (a, ThrowingCopy((2, 1))))
        reset()
        @test_throws "injected copy failure" CC._host_combined_operators(bad_a, bad_c, nothing, 1, 4;
                                                                          allocate, free)
        @test allocated[] == 1 && freed[] == 1
    end
    # The interface projection fails inside the combination: freed before the error reaches the build.
    reset()
    host = CC._host_combined_operators(a, c, nothing, 1, 4; allocate, free)
    prepared = (interface_operators=(bem_flux=zeros(Float32, 3, 1),),)
    @test_throws "one row per DP0 dof" CC._combine_condensed_bem_operators!((host_combined=host,), prepared, 1.0f0;
                                                                           keep_device=true)
    @test freed[] == 1
    host.release()
    @test freed[] == 1
    # An adoptable A without the keep-device combination has no owner: refused and freed.
    reset()
    host = CC._host_combined_operators(a, c, nothing, 1, 4; allocate, free)
    prepared = (interface_operators=(bem_flux=ones(Float32, 1, 1),),)
    @test_throws "keep-device" CC._combine_condensed_bem_operators!((host_combined=host,), prepared, 1.0f0)
    @test freed[] == 1
    # Dropped after a successful return (a later error in the build): the finalizer frees it once.
    reset()
    (() -> (CC._host_combined_operators(a, c, nothing, 1, 4; allocate, free); nothing))()
    for _ in 1:3
        GC.gc(true); yield()
    end
    @test allocated[] == 1 && freed[] == 1
    # Adopted: neither release nor the finalizer frees it; the adopter owns it.
    reset()
    held = (() -> begin
        host = CC._host_combined_operators(a, c, nothing, 1, 4; allocate, free)
        address, _ = host.adopt(4)
        host.release()
        address
    end)()
    for _ in 1:3
        GC.gc(true); yield()
    end
    @test freed[] == 0
    Libc.free(held)
end

function cuda_condensed_case(::Type{T}) where {T}
    fem = load_gmsh41_volume(joinpath(CONDENSED_FIXTURE_ROOT, "femvolume.msh"), T(0.001))
    bem = load_gmsh22_with_tags(joinpath(CONDENSED_FIXTURE_ROOT, "exterior_conforming.msh"), T(0.001))
    map = build_conforming_interface_map(fem, bem, physical_tag(fem, 2, "Interface"), 2)
    radiator = physical_tag(fem, 2, "Radiator")
    transducer = ElectrodynamicTransducer{T}("component:test", [radiator], T[1], [1], T[-1], SVector{3,T}(0, 0, 1),
        T(2), 1, T(6), T(0.0005), T(7), T(0.015), T(0.0005), T(1))
    return fem, bem, map, transducer
end

# The "GPU" Burton-Miller assembly: CPU operators, A and C = -(right-hand-side operator) restricted to
# the active columns, exactly what `assemble_coupled_burton_miller_cuda` returns as device arrays.
function fake_cuda_combined(bem_mesh, prepared, wavenumber; active_columns=nothing)
    CC = BeatEngineCoupledCondensed
    host = merge(prepared, (bem_backend=:cpu,))
    operators = CC._assemble_condensed_bem_operators(bem_mesh, host, wavenumber, CONDENSED_SINGULAR_ORDER)
    a, rhs = burton_miller_neumann_matrices(operators, prepared.identity_p1_p1, prepared.identity_p1_dp0, wavenumber)
    c = -Matrix(rhs)
    active = active_columns === nothing ? nothing : sort!(unique!(collect(Int, active_columns)))
    return (a=Matrix(a), c=active === nothing ? c : c[:, active], active_columns=active, dp0_count=size(c, 2))
end

# Pointwise complex relative error with the location of its maximum, so a failure names the entry.
function condensed_pointwise_report(value, reference)
    relative = abs.(value .- reference) ./ abs.(reference)
    index = argmax(relative)
    return (maxrel=Float64(relative[index]), index=index, value=value[index], reference=reference[index])
end

# Tolerances of the simulated-device comparison (Review #41).
# Both Float32 paths, measured on Linux against the separately assembled Float64 direct solve of
# this 2 kHz fixture, deviate by up to 2.2e-4 pointwise (BEM pressure and interface flux,
# depending on thread count). That is Float32 rounding of the condensed system, so the Float64
# bound is 1e-3. The two Float32 paths run the same
# arithmetic except for the BLAS calls of the device LU and the adopt-A download; their mutual
# difference is a fraction of the rounding error above and depends on the BLAS blocking:
# 1.37e-5 on macOS arm64 (CI, Julia 1.12.7), 2.3e-6 on Linux with two threads. 1e-4 keeps the
# path-vs-path check below the Float32 rounding level, so a path error larger than rounding fails.
const CUDA_HOST_PATH_TOLERANCE = 1e-4
const CUDA_HOST_FLOAT64_TOLERANCE = 1e-3
# The bound before Review #41. A path difference above it is still reported (warning in the CI log),
# so the owner sees output, index and both values when deciding on the bound above.
const CUDA_HOST_PATH_REPORT_THRESHOLD = 1e-5

# zip over per-excitation solution lists that refuses to stop early at a missing solution.
function zip_per_excitation(count, lists...)
    for list in lists
        length(list) == count ||
            throw(DimensionMismatch("expected $count solutions, one per excitation, got $(length(list))"))
    end
    return zip(lists...)
end

@testset "Pointwise report names the worst entry" begin
    r = condensed_pointwise_report(ComplexF32[1, 2 + 1im, 4], ComplexF64[1, 2, 4])
    @test r.index == 2 && r.maxrel ≈ 0.5 && r.value == 2 + 1im && r.reference == 2
    # A path error above Float32 rounding fails the path-vs-path bound.
    @test condensed_pointwise_report(ComplexF32[1, 1.001], ComplexF32[1, 1]).maxrel > CUDA_HOST_PATH_TOLERANCE
    # A missing reference solution is an error, not a shorter comparison (Review #45).
    @test collect(zip_per_excitation(2, [1, 2], [3, 4])) == [(1, 3), (2, 4)]
    @test_throws DimensionMismatch zip_per_excitation(2, [1, 2], [3])
    @test_throws DimensionMismatch zip_per_excitation(2, [1, 2], [3, 4], [5])
end

function cuda_condensed_float64_reference(excitations)
    T = Float64
    fem, bem, map, transducer = cuda_condensed_case(T)
    operators = assemble_transducer_operators(fem, bem, [transducer])
    retained = sort(unique(vcat(map.fem_vertex_indices, unique(findnz(operators.fem_surface)[1]))))
    cache = prepare_condensed_coupled_cache(fem, bem, map; quadrature_order=CONDENSED_QUADRATURE_ORDER,
        singular_order=CONDENSED_SINGULAR_ORDER, retained_fem_vertices=retained, bem_backend=:cpu)
    env = ("BLAB_COUPLED_DENSE_FLOAT64" => "1", "BLAB_COUPLED_FEM_FLOAT64" => "1",
           "BLAB_COUPLED_DENSE_SPLIT" => "off", "BLAB_COUPLED_DENSE_REFINEMENT" => "0",
           "BLAB_CUDA_CONDENSED" => "off")
    return withenv(env...) do
        system = build_condensed_coupled_system(fem, bem, map, T(2000), T(343), T(1.21);
            transducers=[transducer], transducer_operators=operators, cache=cache, bem_backend=:cpu,
            quadrature_order=CONDENSED_QUADRATURE_ORDER, singular_order=CONDENSED_SINGULAR_ORDER)
        x64 = [merge(e, (amplitude=Complex{T}(e.amplitude),)) for e in excitations]
        solutions = solve_condensed_coupled_excitations(system, x64)
        release_condensed_coupled_system!(system)
        solutions
    end
end

@testset "CUDA condensed path matches the CPU condensed path (simulated device)" begin
    CC = BeatEngineCoupledCondensed
    T = Float32
    fem, bem, map, transducer = cuda_condensed_case(T)
    common = ("BLAB_COUPLED_TRANSDUCER_CONDENSATION" => "1", "BLAB_COUPLED_INTERFACE_FLUX_ELIMINATION" => "1",
              "BLAB_COUPLED_INTERFACE_PRESSURE_ELIMINATION" => "0", "BLAB_COUPLED_FEM_SOLVER" => "umfpack",
              "BLAB_COUPLED_DENSE_REFINEMENT" => "1", "BLAB_COUPLED_DENSE_FLOAT64" => "0", "BLAB_COUPLED_FEM_FLOAT64" => "0",
              "BLAB_COUPLED_DENSE_SPLIT" => "auto", "BLAB_COUPLED_DENSE_SOLVER" => "lu", "BLAB_COUPLED_STAGE_OVERLAP" => "off",
              "BLAB_COUPLED_DENSE_SPILL" => "off", "BLAB_CUDA_CONDENSED" => "on", "BLAB_COUPLED_INTERFACE_BLOCKS" => "0", "BLAB_COUPLED_DEMAND_RECONSTRUCTION" => "0",
              "BLAB_METAL_COUPLED_ADOPT_A" => "on", "BLAB_CUDA_COUPLED_ADOPT_A" => "on")
    excitations = [(kind=:voltage, radiator_tag=0, transducer_index=1, amplitude=Complex{T}(1, 0)),
                   (kind=:voltage, radiator_tag=0, transducer_index=1, amplitude=Complex{T}(0, 2))]
    operators = assemble_transducer_operators(fem, bem, [transducer])
    retained = sort(unique(vcat(map.fem_vertex_indices, unique(findnz(operators.fem_surface)[1]))))
    cache = prepare_condensed_coupled_cache(fem, bem, map; quadrature_order=CONDENSED_QUADRATURE_ORDER,
        singular_order=CONDENSED_SINGULAR_ORDER, retained_fem_vertices=retained, bem_backend=:cpu)
    cuda_cache = merge(cache, (base=merge(cache.base, (bem_backend=:cuda,)),))
    build(backend, c) = build_condensed_coupled_system(fem, bem, map, T(2000), T(343), T(1.21);
        transducers=[transducer], transducer_operators=operators, cache=c, bem_backend=backend, quadrature_order=CONDENSED_QUADRATURE_ORDER,
        singular_order=CONDENSED_SINGULAR_ORDER)
    outputs(x) = (bem_pressure=x.bem_pressure, interface_flux=x.interface_flux,
                  diaphragm_velocity=x.diaphragm_velocity, voice_coil_current=x.voice_coil_current)
    maxrel(a, b) = maximum(abs.(a .- b) ./ abs.(b))
    hooks = (assemble=fake_cuda_combined, cuda=FakeCondensedCuda)
    CC.CUDA_CONDENSED_HOOKS[] = hooks
    try
        withenv(common...) do
            reference = build(:cpu, cache)
            ref_solutions = solve_condensed_coupled_excitations(reference, excitations)
            FakeCondensedCuda.uploads[] = 0; FakeCondensedCuda.freed[] = 0
            system = build(:cuda, cuda_cache)
            @test system.dense_lhs_adopted                   # A's host memory became the dense system
            @test system.dense_lu_device == "cuda" && system.coupled_bem_assembly == :combined
            @test system.interface_elimination == :flux
            @test CC.dense_solver_diagnostics(system)["dense_lu_device"] == "cuda"
            @test FakeCondensedCuda.uploads[] == 1           # the dense system, once
            @test FakeCondensedCuda.freed[] == 2             # device A and C after the download
            @test reference.dense_lhs_adopted == false       # the CPU path has no device A to adopt
            solutions = solve_condensed_coupled_excitations(system, excitations)
            float64_solutions = withenv(common...) do
                cuda_condensed_float64_reference(excitations)
            end
            for (excitation, x, y, z) in zip_per_excitation(length(excitations), eachindex(excitations), solutions, ref_solutions, float64_solutions),
                (name, value) in pairs(outputs(x))
                reference_value = getproperty(y, name)
                float64_value = getproperty(z, name)
                @test all(!iszero, reference_value)
                @test all(!iszero, float64_value)
                path = condensed_pointwise_report(value, reference_value)
                device64 = condensed_pointwise_report(value, float64_value)
                host64 = condensed_pointwise_report(reference_value, float64_value)
                report = "excitation $excitation $name: device vs host $(path.maxrel) at $(path.index) " *
                         "($(path.value) vs $(path.reference)); device vs Float64 $(device64.maxrel) at $(device64.index) " *
                         "($(device64.value) vs $(device64.reference)); host vs Float64 $(host64.maxrel) at $(host64.index) " *
                         "($(host64.value) vs $(host64.reference))"
                ok = path.maxrel < CUDA_HOST_PATH_REPORT_THRESHOLD && device64.maxrel < CUDA_HOST_FLOAT64_TOLERANCE &&
                     host64.maxrel < CUDA_HOST_FLOAT64_TOLERANCE
                ok ? (@debug report) : (@warn report)
                get(ENV, "BLAB_TEST_REPORT_CUDA_HOST", "0") == "1" && println("  ", report)
                @test path.maxrel < CUDA_HOST_PATH_TOLERANCE
                @test device64.maxrel < CUDA_HOST_FLOAT64_TOLERANCE
                @test host64.maxrel < CUDA_HOST_FLOAT64_TOLERANCE
                if name == :interface_flux
                    # From PR #38: both paths reconstruct the flux in Float32 in another operation
                    # order, so the difference is Float32 rounding of its largest entry, amplified at
                    # smaller ones (Linux x86-64 2.7e-7 scaled, macOS arm64 CI 1.37e-5 pointwise).
                    @test maximum(abs.(value .- reference_value)) / maximum(abs, reference_value) < 1e-5
                else
                    @test path.maxrel < 1e-5                    # the other outputs stay at the former bound
                end
            end
            before = FakeCondensedCuda.freed[]               # solves free their own device vectors
            release_condensed_coupled_system!(system)
            @test FakeCondensedCuda.freed[] == before + 2    # factors and pivots
            @test system.factorization.release_device === nothing
            CC.release_split_factor!(system.factorization)
            @test FakeCondensedCuda.freed[] == before + 2    # once
            release_condensed_coupled_system!(reference)

            # A GPU that cannot hold the dense system: host LU, recorded, same answers.
            FakeCondensedCuda.refuse_upload[] = true
            fallback = build(:cuda, cuda_cache)
            @test fallback.dense_lu_device == "host"
            @test any(contains("cuda dense LU"), fallback.optimization_fallback_reasons)
            for (x, y) in zip_per_excitation(length(excitations), solve_condensed_coupled_excitations(fallback, excitations), ref_solutions)
                @test maxrel(x.voice_coil_current, y.voice_coil_current) < 1e-5
            end
            release_condensed_coupled_system!(fallback)
            FakeCondensedCuda.refuse_upload[] = false

            # Without the switch the condensed solver still refuses CUDA.
            withenv("BLAB_CUDA_CONDENSED" => "off") do
                @test_throws "BLAB_CUDA_CONDENSED=on" build(:cuda, cuda_cache)
            end
        end
    finally
        CC.CUDA_CONDENSED_HOOKS[] = nothing
        FakeCondensedCuda.refuse_upload[] = false
    end
end
