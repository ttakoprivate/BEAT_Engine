# Summary of a streamed Julia heap snapshot (Profile.take_heap_snapshot(prefix; streaming=true)), issue #47.
#   julia heap_snapshot_summary.jl <prefix> [min_MB=50] [depth=10]
# Prints self size per object name (type), and for every object above `min_MB` its retaining path
# (parent name via edge name) up to `depth` levels. Only type, field and variable names are printed:
# no values, so nothing of the model's geometry or data.
function main()
prefix = ARGS[1]
minmb = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 50.0
depth = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 10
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
targets = Set(i - 1 for i in 1:nn if sz[i] >= minmb * 2^20)
println("== retaining paths of objects >= $(minmb) MiB ($(length(targets)))")
paths = Dict(t => String[] for t in targets)
current = Dict(t => t for t in targets)       # target -> node whose parent is searched next
for level in 1:depth
    want = Dict{UInt,Vector{UInt}}()
    for (t, nodeid) in current; push!(get!(want, nodeid, UInt[]), t); end
    found = Dict{UInt,Tuple{UInt,String}}()
    open(prefix * ".edges") do io
        for _ in 1:ne
            et = read(io, Int8); ni = read(io, UInt); from = read(io, UInt); to = read(io, UInt)
            haskey(want, to) && !haskey(found, to) || continue
            etn = 1 <= et + 1 <= length(edgetypes) ? edgetypes[et + 1] : "?"
            lbl = etn in ("element", "hidden") ? "[$(ni)]" : "." * sname(ni)
            found[to] = (from, lbl)
        end
    end
    isempty(found) && break
    newcur = Dict{UInt,UInt}()
    for (nodeid, ts) in want
        haskey(found, nodeid) || continue
        from, lbl = found[nodeid]
        for t in ts
            push!(paths[t], "$(first(sname(name[from + 1]), 60))$(lbl)")
            newcur[t] = from
        end
    end
    current = newcur
    isempty(current) && break
end
for t in sort(collect(targets); by=t -> -sz[t + 1])
    println(round(sz[t + 1] / 2^20; digits=1), " MiB ", first(sname(name[t + 1]), 60))
    for p in paths[t]; println("    <- ", p); end
end
end
main()
