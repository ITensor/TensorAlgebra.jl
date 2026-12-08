import TupleTools

# `a ∖ b` as a `Vector`, preserving the order of `a`. A linear scan is faster than `Base.setdiff`
# for the small collections here.
function smallsetdiff(a, b)
    r = Vector{eltype(a)}(undef, 0)
    for x in a
        x ∉ b && push!(r, x)
    end
    return r
end

# The elements of `a` missing from `b` followed by those of `b` missing from `a`, as a `Vector`,
# preserving order. A linear scan, like `smallsetdiff`.
function smallsymdiff(a, b)
    r = Vector{promote_type(eltype(a), eltype(b))}(undef, 0)
    for x in a
        x ∉ b && push!(r, x)
    end
    for x in b
        x ∉ a && push!(r, x)
    end
    return r
end

# Position of each element of `x` in `y`, as a tuple. Linear scan, no hashing
# (`Base.indexin` builds a `Dict`), for the small collections here.
tuple_indexin(x::Tuple, y) = map(v -> findfirst(==(v), y), x)

# The positions of the groups `t1` and `t2` within `t`, which they must partition, as a
# bipartitioned permutation.
function biperm(t, t1, t2)
    length(t1) + length(t2) == length(t) || throw(
        ArgumentError(
            "groups of lengths $(length(t1)) and $(length(t2)) do not partition a collection of length $(length(t))"
        )
    )
    return tuple_indexin(t1, t), tuple_indexin(t2, t)
end

length_domain(t::BiTuple) = length(t.t2)
# Assume all dimensions are in the codomain by default
length_domain(t) = 0

length_codomain(t) = length(t) - length_domain(t)

# `findfirst` for a match the caller guarantees exists, so the result is an `Int` rather
# than `Union{Int, Nothing}` (the `Nothing` would otherwise break inference downstream).
checked_findfirst(pred, collection) = something(findfirst(pred, collection))

# codomain <-- domain
function labels_to_biperms(::typeof(contract), labels_dest, labels1, labels2)
    t1, t2 = Tuple(labels1), Tuple(labels2)
    contracted1 = map(in(t2), t1)
    return labels_to_biperms(
        contract,
        Val(count(contracted1)),
        labels_dest,
        t1,
        t2,
        contracted1
    )
end
# `K`, the number of contracted labels, is a `Val` so the permutations are concretely typed
# tuples. `contracted1` is the mask of contracted labels in `labels1`.
function labels_to_biperms(
        ::typeof(contract), ::Val{K}, labels_dest, labels1, labels2, contracted1
    ) where {K}
    n1, n2 = length(labels1), length(labels2)
    # `sortperm` of the boolean mask is a stable partition: uncontracted (`false`) indices
    # first, contracted (`true`) indices last, each in their original order.
    perm1_codomain, perm1_domain =
        bipartition(TupleTools.sortperm(contracted1), Val(n1 - K))
    perm2_domain, _ =
        bipartition(TupleTools.sortperm(map(in(labels1), labels2)), Val(n2 - K))
    # Align the contracted groups: list operand 2's contracted labels in operand 1's order.
    perm2_codomain = map(p -> checked_findfirst(==(labels1[p]), labels2), perm1_domain)
    # The operand groups are consistent by construction, so only the destination labels need
    # checking. `checked_findfirst` below catches any that are missing.
    length(labels_dest) == (n1 - K) + (n2 - K) ||
        throw(ArgumentError("Invalid contraction labels"))
    pos_dest = (
        map(p -> checked_findfirst(==(labels1[p]), labels_dest), perm1_codomain)...,
        map(p -> checked_findfirst(==(labels2[p]), labels_dest), perm2_domain)...,
    )
    TupleTools.isperm(pos_dest) || throw(ArgumentError("Invalid contraction labels"))
    biperm_dest = bipartition(TupleTools.invperm(pos_dest), Val(n1 - K))
    return biperm_dest, (perm1_codomain, perm1_domain), (perm2_codomain, perm2_domain)
end
