module AbsorbedPowerTests
using Test, LinearAlgebra, StaticArrays
include(joinpath(@__DIR__, "..", "exterior_scattering.jl"))

@testset "open scatterer perimeter lies on the rigid wall" begin
    vertices = [SVector(-1.,0.,-1.), SVector(1.,0.,-1.), SVector(0.,0.,1.), SVector(0.,1.,0.)]
    faces = [(1,4,2), (2,4,3), (3,4,1)]
    surface(faces) = (; vertices, faces, face_vertices=[map(i -> vertices[i], f) for f in faces])
    @test isnothing(validate_scatterer(surface(faces), true))
    @test_throws "closed surface" validate_scatterer(surface(faces))
    @test_throws "closed surface" validate_scatterer(surface(faces[1:2]), true)
    @test_throws "outward" validate_scatterer(surface(reverse.(faces)), true)
    vertices[1] = SVector(-1.,-0.1,-1.)
    @test_throws "Y >= 0" validate_scatterer(surface(faces), true)
end

@testset "absorbed power of a linear total pressure trace" begin
    vertices = [SVector(0.,0.,0.), SVector(2.,0.,0.), SVector(0.,1.,0.)]
    mesh = (; vertices, faces=[(1,2,3)], areas=[1.0], physical_tags=[2])
    wave = (ground=false, amplitude=1., origin=vertices[1], direction=SVector(0.,0.,-1.))
    power(p, y) = exterior_absorbed_power(mesh, p, wave, 1., y)
    y = Dict(2 => 0.25+0.8im)
    @test isapprox(power(zeros(3), y), 0.125)
    @test power(fill(-1.,3), y) == 0
    # Total pressure is 3i times the second barycentric basis function.
    # Integral of that basis function squared over a unit-area triangle is 1/6.
    @test isapprox(power([-1., -1+3im, -1.], y), 0.125 * 9/6)
    @test power(zeros(3), Dict(1 => 0.25)) == 0
    @test power(zeros(3), Dict()) == 0
end
end
