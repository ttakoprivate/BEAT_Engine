# Apple Silicon hardware qualification through the compiled and Deploy request handlers.
module MetalCoupledFeatureTests
using Base64, JSON, LinearAlgebra, SHA, Test
import BeatEngineCompiledMetalBundle as Compiled
import BeatEngineMetalBundle as Deploy
import Metal, p7zip_jll

function coupled_result(backend; axis=nothing, continuous=false)
    req = JSON.parse(JSON.json(Compiled.coupled_workload_request(; tiny=true, bem_backend=backend,
        radiation=axis !== nothing)))
    req["frequencies_hz"] = [140.0]
    opts = req["solver_options"]
    opts["phasor_convention"] = "exp(+i omega t)"
    opts["quadrature_order"] = opts["singular_order"] = 4
    if axis !== nothing
        system = req["compiled_system"]
        system["contract_version"] = 2
        exterior = only(b for b in system["boundaries"] if b["id"] == "boundary:exterior")
        exterior["kind"] = "moving"
        component = only(system["components"])
        component["kind"] = "ideal_velocity_source"
        component["boundary_ids"] = ["boundary:radiator", exterior["id"]]
        component["parameters"] = Dict("motion_profile" => "rigid_translation", "motion_axis" => axis,
            "boundary_motion_weights" => Dict("boundary:radiator" => 1.0, exterior["id"] => 0.25))
        only(system["excitation_ports"])["kind"] = "normal_velocity"
        filter!(q -> !(q["quantity"] in ("diaphragm_velocity", "voice_coil_current")), req["outputs"])
    end
    if continuous
        opts["continuous_speaker_rom"] = Dict("band_hz" => [100.0, 180.0], "max_rank" => 64,
            "max_training" => 8, "validation_count" => 3)
    end
    run = Compiled.solve_coupled_workload(req)
    @test !run.outcome.cancelled && run.outcome.solved_count == 1
    result = only(run.results)
    @test result["diagnostics"]["bem_backend"] == backend
    return result
end

function decoded_fields(result)
    fields = Dict{String,Vector{ComplexF32}}()
    for q in result["quantities"]
        @test q["values"]["dtype"] == "complex64"
        fields[q["id"]] = reinterpret(ComplexF32, base64decode(q["values"]["content_base64"]))
        if q["quantity"] == "interface_radiated_pressure"
            # The mixed source excites both the interface and the external moving surface.
            @test q["metadata"]["radiation_source_ids"] == [
                "interface:opening", "radiation:other-exterior", "radiation:total"]
            from_interface, from_exterior, combined = fields[q["id"]]
            @test !iszero(from_interface) && !iszero(from_exterior)
            @test isapprox(from_interface + from_exterior, combined; rtol=5e-4)
        end
    end
    return fields
end

@testset "mixed FEM/BEM axial velocity and interface radiation on Metal" begin
    @test Metal.functional()
    axis = [1.0, 0.0, 1.0]
    reference = decoded_fields(coupled_result("cpu"; axis))
    forward = decoded_fields(coupled_result("metal"; axis))
    reverse = decoded_fields(coupled_result("metal"; axis=-axis))
    @test keys(reference) == keys(forward) == keys(reverse)
    @test haskey(reference, "acoustic:interface-radiated-pressure")
    for (id, expected) in reference
        @test norm(expected) > 0
        @test isapprox(forward[id], expected; rtol=5e-4)
        @test isapprox(reverse[id], -forward[id]; rtol=1e-5)
    end
end

# Feed the model's exported node/face ordering into the same Gmsh reader as Deploy.
function write_scene_surface(path, geometry)
    open(path, "w") do io
        println(io, "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$Nodes\n", length(geometry["points"]))
        for (i, xyz) in enumerate(geometry["points"])
            println(io, i, " ", join(xyz, " "))
        end
        faces = geometry["triangles"]
        println(io, "\$EndNodes\n\$Elements\n", length(faces))
        for (i, face) in enumerate(faces)
            println(io, i, " 2 2 1 1 ", join(face .+ 1, " "))
        end
        println(io, "\$EndElements")
    end
end

function playback(request, backend)
    request["beat_engine_backend"] = backend
    result = mktemp() do _, io
        redirect_stdout(io) do
            Deploy.solve_request(request)
        end
        seekstart(io)
        events = JSON.parse.(readlines(io))
        only(e["result"] for e in events if e["type"] == "result")
    end
    @test result["diagnostics"]["backend"] == backend
    @test result["diagnostics"]["schur_gmres_relative_residual"] <= request["rom"]["gmres_tolerance"]
    return result
end

@testset "Metal continuous speaker export to in-band Deploy playback" begin
    mktempdir() do dir
        export_result = coupled_result("metal"; continuous=true)
        bytes = export_result["diagnostics"]["continuous_speaker_rom"]
        model = JSON.parse(bytes)
        info = model["metadata"]
        @test info["interior_factorization"] == "cpu_fp64"
        @test model["band"][1] < 137.0 < model["band"][2]
        @test !(137.0 in info["training"])
        member = "continuous_model.json"
        package = joinpath(dir, "speaker.blabsp")
        write(joinpath(dir, member), bytes)
        run(pipeline(Cmd(`$(p7zip_jll.p7zip()) a -tzip $package $member`; dir); stdout=devnull))
        ref = Dict("package" => package, "member" => member, "sha256" => bytes2hex(sha256(bytes)))
        mesh = joinpath(dir, "scene.msh")
        write_scene_surface(mesh, model["geometry"])
        nodes = length(model["geometry"]["points"])
        rank = model["matrices"]["K"]["shape"][1] + 2 * length(model["drivers"])
        rom = Dict("representation" => "continuous_speaker_rom", "compact_model" => ref,
            "symmetry_mode" => "off", "rank_per_sector" => rank, "sector_signs" => [[1,1]],
            "gmres_tolerance" => 1e-5, "instances" => [Dict("id" => "box", "node_offset" => 0,
                "face_offset" => 0, "input_real" => [1.0], "input_imag" => [0.2])])
        request = Dict{String,Any}("schema" => "boundary_lab_deploy_rom", "schema_version" => 3,
            "rom" => rom, "frequency_hz" => 137.0, "phasor_convention" => info["phasor"],
            "mesh_file" => mesh, "source_transform" => Dict("position_m" => [0.0, 1.0, 0.0]),
            "reference_boundary_pressure" => Dict("real" => zeros(nodes), "imag" => zeros(nodes)),
            "observation_points_m" => [[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]],
            "include_complex_pressure" => true, "solution_key" => "continuous-hardware-test")
        try
            cpu = playback(request, "cpu")
            metal = playback(request, "metal")
            @test metal["diagnostics"]["field_backend"] == "metal"
            # The same archived model drives both implementations. Compare complex
            # fields and terminal responses to catch phase or feedback differences.
            unpack(values) = complex.(values["real"], values["imag"])
            function compare(actual, expected)
                @test norm(unpack(expected)) > 0
                @test isapprox(unpack(actual), unpack(expected); rtol=5e-4)
            end
            compare(metal["field_pressure"], cpu["field_pressure"])
            for label in ("transducer_current", "transducer_velocity")
                compare(only(metal["diagnostics"][label]), only(cpu["diagnostics"][label]))
            end
        finally
            Deploy.release_deploy_geometry_state!()
            Deploy.prune_deploy_continuous_models!(nothing)
        end
    end
end
end
