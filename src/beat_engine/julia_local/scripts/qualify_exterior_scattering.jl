# Standalone exterior Robin feasibility check. Does not change the worker protocol.
using LinearAlgebra, StaticArrays, Test
include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "..", "src", "BeatEngineCoupled.jl"))
using .BeatEngineCoupled: miki_rigid_backed_surface_admittance

# Outward normals point from the obstacle into the exterior fluid. Positive
# wall admittance denotes flow INTO the obstacle, opposite to that normal.
function scattered_traces(mesh, A, B, frequency, directions, porous, device)
    rho, c = 1.21, 343.0
    omega = 2pi * frequency
    signed_k = outgoing_wavenumber(omega / c)
    beta = -neumann_scale(rho, omega) *
        miki_rigid_backed_surface_admittance(frequency, c, rho, 0.1, 19000.0)
    P = [cis(signed_k * dot(x, d)) for x in mesh.vertices, d in directions]
    Q = zeros(ComplexF64, length(mesh.faces), length(directions))
    # DP0 incident normal derivative: three-point triangle average.
    for (f, vertices) in enumerate(mesh.face_vertices), (j, d) in enumerate(directions)
        phase = sum(cis(signed_k * dot((3v + sum(vertices))/6, d)) for v in vertices) / 3
        Q[f, j] = im * signed_k * dot(mesh.normals[f], d) * phase
    end
    # Deliberately dense for this small reference fixture. Production assembly
    # can scatter each coefficient directly to its three P1 trial nodes.
    C = zeros(ComplexF64, length(mesh.faces), length(mesh.vertices))
    for f in findall(porous), vertex in mesh.faces[f]
        C[f, vertex] = beta / 3
    end
    Cdev, load = device(C), device(C * P - Q)
    pressure = Array((A - B * Cdev) \ (B * load))
    derivative = C * (pressure + P) - Q
    return pressure, derivative
end

function qualification(mesh, backend, frequency)
    device = backend == :cuda ? CUDA.CuArray : identity
    k = 2pi * frequency / 343
    rule = triangle_rule(Float64, 4)
    p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
    mass(a,b) = device(Matrix(assemble_l2_identity_matrix(mesh,p1,dp0,rule,a,b)))
    operators = assemble_regular_galerkin_operators(mesh,p1,dp0,k,rule;
        backend, skip_singular=false, singular_order=4, return_device=backend==:cuda)
    A,B = BeatEngineCore.burton_miller_neumann_matrices(operators,mass(:p1,:p1),mass(:p1,:dp0),k)
    directions = [SVector(0.,0.,-1.), normalize(SVector(1.,0.,-1.))]
    points = [SVector(0.,0.,1.), SVector(0.5,0.,1.), SVector(-0.5,0.,1.)]
    cpu_cache = build_field_evaluation_cache(mesh,rule)
    cache = backend == :cuda ? build_cuda_field_evaluation_cache(cpu_cache) : cpu_cache
    evaluate = backend == :cuda ? evaluate_galerkin_field_cuda : evaluate_galerkin_field_cpu
    fields = map((falses(length(mesh.faces)), mesh.physical_tags .== 2)) do porous
        p,q = scattered_traces(mesh,A,B,frequency,directions,porous,device)
        hcat([Array(evaluate(points,mesh,p[:,j],q[:,j],k,cache)) for j in axes(p,2)]...)
    end
    @test all(isfinite, fields[1]) && all(isfinite, fields[2])
    @test norm(fields[1]-fields[2]) > 1e-4 * norm(fields[1])
    return hcat(fields...)
end

gpu = "--cuda" in ARGS
gpu && (@eval import CUDA)
# Supply an optional Gmsh 2.2 panel in metres; the repository fixture is in mm.
mesh_files = filter(arg -> arg != "--cuda", ARGS)
length(mesh_files) <= 1 || error("usage: qualify_exterior_scattering.jl [--cuda] [panel-in-metres.msh]")
mesh = if isempty(mesh_files)
    load_gmsh22_with_tags(joinpath(@__DIR__, "..", "tests", "fixtures", "exterior_conforming.msh"), 0.001)
else
    load_gmsh22_with_tags(only(mesh_files), 1.0)
end
@test Set(mesh.physical_tags) == Set((1,2))
for frequency in (350., 1000., 2500.)
    cpu = qualification(mesh, :cpu, frequency)
    positive = with_phasor_convention(POSITIVE_TIME_PHASOR) do
        qualification(mesh, :cpu, frequency)
    end
    @test positive ≈ conj.(cpu) rtol=1e-8
    if gpu
        accelerated = qualification(mesh, :cuda, frequency)
        @test accelerated ≈ cpu rtol=1e-6
        println("CPU/CUDA relative field difference at $frequency Hz: ", norm(accelerated-cpu)/norm(cpu))
    end
    println("CPU rigid and treated reference at $frequency Hz: ", cpu[1,[1,3]])
end

# Negative-time partial-wave series for a 0.1 m sphere in air, incident
# wave travelling in -z, observation at (0,0,1) m. See docs/ExteriorScattering.md.
include(joinpath(@__DIR__, "..", "tests", "reference_sphere.jl"))
exact = [0.006443697829254094 + 0.03463956528756832im,
         0.0033899544789999063 + 0.012464000429983916im]
function sphere_error(level)
    sphere = reference_sphere(0.1, level; tag=2)
    result = qualification(sphere, :cpu, 1000.)
    return abs.(result[1,[1,3]] ./ exact .- 1)
end
coarse, fine = sphere_error(2), sphere_error(3)
println("Sphere complex relative errors (rigid, Miki): ", coarse, " -> ", fine)
@test all(fine .< coarse)
@test maximum(fine) < 0.05
