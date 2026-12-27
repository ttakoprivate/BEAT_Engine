# Check the fused operator against independent dense A, B, and face-to-node C.
@testset "mixed exterior Robin matrix and incident RHS" begin
    mesh = reference_sphere(0.1, 0)
    p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
    rule = triangle_rule(Float64, 4)
    k = 2pi * 1000 / 343
    mass(a,b) = assemble_l2_identity_matrix(mesh,p1,dp0,rule,a,b)
    operators = assemble_regular_galerkin_operators(mesh,p1,dp0,k,rule;
        backend=:cpu, skip_singular=false, singular_order=4)
    A,B = BeatEngineCore.burton_miller_neumann_matrices(operators,mass(:p1,:p1),mass(:p1,:dp0),k)
    C = zeros(ComplexF64, length(mesh.faces), length(mesh.vertices))
    weights = [isodd(f) ? 0.26-0.81im : 0im for f in eachindex(mesh.faces)]
    loads = [cis(0.17*f*j) for f in eachindex(mesh.faces), j in 1:2]
    for (f, nodes) in enumerate(mesh.faces), v in nodes
        C[f,v] = weights[f]
    end
    for kernel in (:scalar, :simd)
        system = assemble_burton_miller_neumann_system_cpu(mesh,p1,dp0,loads,k,rule;
            identity_p1_p1=nothing, identity_p1_dp0=nothing, robin_weights=weights,
            singular_order=4, regular_kernel=kernel, singular_kernel=kernel)
        @test isapprox(system.matrix, A - B*C)
        @test isapprox(system.rhs, B*loads)
    end
end
