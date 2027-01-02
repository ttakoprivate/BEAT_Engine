# Summary of a streamed Julia heap snapshot (Profile.take_heap_snapshot(prefix; streaming=true)), issue #47.
#   julia heap_snapshot_summary.jl <prefix> [min_MB=50] [depth=10] [holder_MB=1]
# Prints
#   1. self size per object name (type);
#   2. for every object of at least `min_MB`, a SHORTEST retaining path to the snapshot root (node 0),
#      found by a backward breadth-first search over all incoming edges, up to `depth` levels. Cycles
#      (self references, rings) cannot appear in such a path. An object without a rooted path within
#      `depth` levels is marked as such ("no root path within depth", or "unrooted" when the backward
#      search ran out of edges: only a cycle or a chain without root holds it);
#   3. bytes summed per direct holder ("parent type.edge"), over all objects of at least `holder_MB`,
#      so many medium-sized buffers (e.g. ACA vectors) show up even when none reaches `min_MB`.
# Only type, field and variable names are printed: no values, so nothing of the model's geometry or data.
function main(args=ARGS)
prefix = args[1]
minmb = length(args) >= 2 ? parse(Float64, args[2]) : 50.0
depth = length(args) >= 3 ? parse(Int, args[3]) : 10
holdmb = length(args) >= 4 ? parse(Float64, args[4]) : 1.0
meta = read(prefix * ".metadata.json", String)
getcount(key) = (p = last(findfirst("$(key)\":", meta)) + 1; parse(Int, meta[p:findnext(==(','), meta, p) - 1]))
nn = getcount("node_count"); ne = getcount("edge_count")
strings = String[]
open(prefix * ".strings") do io
    while !eof(io)
        n = read(io, UInt); push!(strings, String(read(io, n)))
    end
end
sname(i) = 0 <= i < length(strings) ? strings[i + 1] : "?"
name = Vector{UInt32}(undef, nn); sz = Vector{Int}(undef, nn)
open(prefix * ".nodes") do io
    for i in 1:nn
        read(io, Int8); name[i] = UInt32(read(io, UInt)); read(io, UInt); sz[i] = read(io, Int)
        read(io, Int); read(io, Int8)
    end
end
tot = Dict{String,Tuple{Int,Int}}()
for i in 1:nn
    k = sname(name[i]); a, c = get(tot, k, (0, 0)); tot[k] = (a + sz[i], c + 1)
end
println("nodes $nn, edges $ne, total self size $(round(sum(sz) / 2^30; digits=2)) GiB")
println("== largest object names by total self size")
for (k, (b, c)) in first(sort(collect(tot); by=x -> -x[2][1]), 30)
    println(rpad(round(b / 2^20; digits=1), 10), " MiB  ", rpad(c, 10), " objects  ", first(k, 110))
end
# Edge names: for "property"/"internal" edges name_or_index is a string index, for "element" an index.
edgetypes = let p = findfirst("\"edge_types\":[[", meta)
    q = findnext("]", meta, last(p)); split(replace(meta[last(p)+1:first(q)-1], "\"" => ""), ",")
end
# All edges in memory (node ids are 0-based), and the incoming edges of every node as CSR.
efrom = Vector{UInt32}(undef, ne); eto = Vector{UInt32}(undef, ne)
etype = Vector{Int8}(undef, ne); eni = Vector{UInt}(undef, ne)
open(prefix * ".edges") do io
    for e in 1:ne
        etype[e] = read(io, Int8); eni[e] = read(io, UInt); efrom[e] = UInt32(read(io, UInt)); eto[e] = UInt32(read(io, UInt))
    end
end
inoff = zeros(Int, nn + 1)
for e in 1:ne; inoff[eto[e] + 2] += 1; end
inoff[1] = 1; for i in 2:nn + 1; inoff[i] += inoff[i - 1]; end
inedge = Vector{Int}(undef, ne); pos = copy(inoff)
for e in 1:ne; v = eto[e] + 1; inedge[pos[v]] = e; pos[v] += 1; end
# `grouped`: element indices become [*], so the elements of one array are summed under one holder.
function label(e, grouped=false)
    etn = 1 <= etype[e] + 1 <= length(edgetypes) ? edgetypes[etype[e] + 1] : "?"
    return etn in ("element", "hidden") ? (grouped ? "[*]" : "[$(eni[e])]") : "." * sname(eni[e])
end
holder(e, grouped=false) = "$(first(sname(name[efrom[e] + 1]), 60))$(label(e, grouped))"
# Backward BFS from one target to the root (node 0). Returns (edges target->root, status).
stamp = zeros(Int32, nn); via = zeros(Int, nn)
function rooted_path(t, tag)
    t == 0 && return Int[], :root
    frontier = [t]; stamp[t + 1] = tag; via[t + 1] = 0
    for _ in 1:depth
        next = Int[]
        for v in frontier, k in inoff[v + 1]:inoff[v + 2] - 1
            e = inedge[k]; u = Int(efrom[e])
            stamp[u + 1] == tag && continue
            stamp[u + 1] = tag; via[u + 1] = e
            if u == 0
                path = Int[]; x = u
                while x != t
                    e2 = via[x + 1]; push!(path, e2); x = Int(eto[e2])
                end
                return reverse(path), :root
            end
            push!(next, u)
        end
        isempty(next) && return Int[], :unrooted
        frontier = next
    end
    return Int[], :depth
end
targets = sort([i - 1 for i in 1:nn if sz[i] >= minmb * 2^20]; by=t -> -sz[t + 1])
println("== shortest retaining paths of objects >= $(minmb) MiB ($(length(targets)), depth $(depth))")
for (j, t) in enumerate(targets)
    println(round(sz[t + 1] / 2^20; digits=1), " MiB ", first(sname(name[t + 1]), 60))
    path, st = rooted_path(t, Int32(j))
    for e in path; println("    <- ", holder(e)); end
    st == :depth && println("    (no root path within $(depth) levels)")
    st == :unrooted && println("    (unrooted: held only by a cycle or a chain without root)")
end
# Bytes per direct holder. An object with several holders is counted once, under its first holder other
# than itself (shared ownership is therefore not split); an object held only by itself is "(self only)".
hold = Dict{String,Tuple{Int,Int}}()
for i in 1:nn
    sz[i] >= holdmb * 2^20 || continue
    k = "(no holder)"
    for q in inoff[i]:inoff[i + 1] - 1
        e = inedge[q]
        if efrom[e] + 1 != i
            k = holder(e, true); break
        end
        k = "(self only)"
    end
    a, c = get(hold, k, (0, 0)); hold[k] = (a + sz[i], c + 1)
end
println("== bytes per direct holder, objects >= $(holdmb) MiB")
for (k, (b, c)) in first(sort(collect(hold); by=x -> -x[2][1]), 30)
    println(rpad(round(b / 2^20; digits=1), 10), " MiB  ", rpad(c, 10), " objects  ", k)
end
end
(abspath(PROGRAM_FILE) == @__FILE__) && main()
