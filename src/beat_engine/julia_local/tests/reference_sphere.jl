# Default closed-form fixture: 0.1 m radius, 1280 outward-facing triangles.
function reference_sphere(
    radius::Float64,
    subdivisions::Int;
    centre::SVector{3,Float64}=SVector{3,Float64}(0, 0, 0),
    tag::Int=1,
)
    subdivisions >= 0 || error("Icosphere subdivision level must be >= 0.")
    phi = (1 + sqrt(Float64(5))) / 2
    vertices = SVector{3,Float64}[
        SVector{3,Float64}(-1, phi, 0), SVector{3,Float64}(1, phi, 0),
        SVector{3,Float64}(-1, -phi, 0), SVector{3,Float64}(1, -phi, 0),
        SVector{3,Float64}(0, -1, phi), SVector{3,Float64}(0, 1, phi),
        SVector{3,Float64}(0, -1, -phi), SVector{3,Float64}(0, 1, -phi),
        SVector{3,Float64}(phi, 0, -1), SVector{3,Float64}(phi, 0, 1),
        SVector{3,Float64}(-phi, 0, -1), SVector{3,Float64}(-phi, 0, 1),
    ]
    faces = NTuple{3,Int}[
        (1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12),
        (2, 6, 10), (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9),
        (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10),
        (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2),
    ]

    for _ in 1:subdivisions
        midpoints = Dict{Tuple{Int,Int},Int}()
        function midpoint(a::Int, b::Int)
            key = a < b ? (a, b) : (b, a)
            index = get(midpoints, key, 0)
            index != 0 && return index
            push!(vertices, (vertices[a] + vertices[b]) / 2)
            midpoints[key] = length(vertices)
            return length(vertices)
        end
        next_faces = NTuple{3,Int}[]
        sizehint!(next_faces, 4 * length(faces))
        for (a, b, c) in faces
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            push!(next_faces, (a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))
        end
        faces = next_faces
    end

    vertices = [centre + radius * (vertex / norm(vertex)) for vertex in vertices]

    # Orient every winding outward before the mesh is built, so the normals the
    # BoundaryMesh constructor derives are outward by construction.
    oriented = similar(faces)
    for (index, face) in enumerate(faces)
        v1, v2, v3 = vertices[face[1]], vertices[face[2]], vertices[face[3]]
        outward = (v1 + v2 + v3) / 3 - centre
        oriented[index] = dot(cross(v2 - v1, v3 - v1), outward) >= 0 ?
            face : (face[1], face[3], face[2])
    end

    mesh = BoundaryMesh(vertices, oriented, fill(tag, length(oriented)))
    for index in eachindex(mesh.faces)
        dot(mesh.normals[index], mesh.centroids[index] - centre) > 0 ||
            error("Icosphere face $(index) has an inward normal.")
    end
    return mesh
end
