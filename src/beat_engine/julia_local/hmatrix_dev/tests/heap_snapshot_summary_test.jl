# Regression tests for scripts/mac_kit/heap_snapshot_summary.jl (#53, ChatGPT review on 90f6bf6):
# shortest rooted path independent of edge order, no cycle in a path, unrooted objects marked, and
# medium-sized buffers summed per holder. Run: julia --project=<julia_local> heap_snapshot_summary_test.jl
using Test
import Profile
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "scripts", "mac_kit", "heap_snapshot_summary.jl"))

# Writes a snapshot in the streamed format: nodes (name, self size), edges (type index, name, from, to).
function write_snapshot(prefix, strs, nodes, edges)
    open(prefix * ".strings", "w") do io
        for s in strs; write(io, UInt(sizeof(s))); write(io, s); end
    end
    open(prefix * ".nodes", "w") do io
        for (k, (nm, sz)) in enumerate(nodes)
            write(io, Int8(0)); write(io, UInt(nm)); write(io, UInt(k)); write(io, Int(sz)); write(io, Int(0)); write(io, Int8(0))
        end
    end
    open(prefix * ".edges", "w") do io
        for (et, ni, from, to) in edges
            write(io, Int8(et)); write(io, UInt(ni)); write(io, UInt(from)); write(io, UInt(to))
        end
    end
    write(prefix * ".metadata.json", """{"node_count":$(length(nodes)),"edge_count":$(length(edges)),"edge_types":[["property","element","internal","hidden"]],"x":0}""")
end
run_summary(args) = (p = Pipe(); redirect_stdout(p) do; main(args); end; close(p.in); read(p, String))

const MiB = 2^20
# strings: 0 "", 1 root, 2 Owner, 3 LargeBuffer, 4 data, 5 self, 6 binding, 7 Ring, 8 next, 9 Small
strs = ["", "root", "Owner", "LargeBuffer", "data", "self", "binding", "Ring", "next", "Small"]

@testset "heap_snapshot_summary" begin
mktempdir() do dir
    # node 0 root, 1 Owner, 2 LargeBuffer (4 MiB), 3/4 Ring pair holding 5 (an unrooted 4 MiB buffer)
    nodes = [(1, 0), (2, 100), (3, 4MiB), (7, 10), (7, 10), (3, 4MiB)]
    root_first = [(0, 6, 0, 1), (0, 5, 1, 1), (0, 4, 1, 2), (0, 8, 3, 4), (0, 8, 4, 3), (0, 4, 3, 5)]
    self_first = [(0, 5, 1, 1), (0, 5, 1, 1), (0, 4, 1, 2), (0, 6, 0, 1), (0, 8, 4, 3), (0, 8, 3, 4), (0, 4, 3, 5)]
    outs = String[]
    for (k, edges) in enumerate((root_first, self_first))
        pre = joinpath(dir, "s$k"); write_snapshot(pre, strs, nodes, edges)
        out = run_summary([pre, "3", "10", "1"]); push!(outs, out)
        @test occursin("<- Owner.data\n    <- root.binding\n", out)
        @test !occursin("Owner.self", out)
        @test occursin("(unrooted: held only by a cycle or a chain without root)", out)
    end
    # The section of the rooted buffer is the same whatever the edge order.
    sec(o) = split(split(o, "== shortest")[2], "== bytes")[1]
    @test sec(outs[1]) == sec(outs[2])
    # Depth limit: a chain longer than `depth` is marked, not cut silently.
    pre = joinpath(dir, "chain")
    nodes = vcat([(1, 0)], [(2, 10) for _ in 1:5], [(3, 4MiB)])
    edges = vcat([(0, 4, i, i + 1) for i in 0:5])
    write_snapshot(pre, strs, nodes, edges)
    @test occursin("(no root path within 3 levels)", run_summary([pre, "3", "3", "1"]))
    @test !occursin("no root path", run_summary([pre, "3", "6", "1"]))
    # Twelve 2-MiB buffers under a 3-MiB path threshold: no single path, but summed per holder (24 MiB).
    pre = joinpath(dir, "many")
    nodes = vcat([(1, 0), (2, 100)], [(9, 2MiB) for _ in 1:12])
    edges = vcat([(0, 6, 0, 1)], [(1, i, 1, i + 1) for i in 1:12])
    write_snapshot(pre, strs, nodes, edges)
    out = run_summary([pre, "3", "10", "1"])
    @test occursin("objects >= 3.0 MiB (0,", out)
    @test occursin(r"24\.0\s+MiB\s+12\s+objects\s+Owner\[\*\]", out)
    # A real streamed Julia snapshot with one live 4-MiB buffer: a rooted path is found.
    global KEEP = zeros(UInt8, 4MiB)
    pre = joinpath(dir, "real"); Profile.take_heap_snapshot(pre; streaming=true)
    out = run_summary([pre, "3", "20", "1"])
    @test occursin("4.0 MiB", out) && !occursin("(unrooted", out) && !occursin("no root path", out)
end
end
