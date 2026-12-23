# A tuple split into a codomain part `t1` and a domain part `t2`, which are its two fields. It acts
# like the flat tuple `(t1..., t2...)` for iteration, indexing, `length` and equality.

unval(::Val{N}) where {N} = N

struct BiTuple{N1, N2, T1 <: NTuple{N1, Any}, T2 <: NTuple{N2, Any}}
    t1::T1
    t2::T2
end

# Split `t` after its first `N1` entries.
function BiTuple(t::NTuple{N, Any}, ::Val{N1}) where {N, N1}
    return BiTuple(ntuple(i -> t[i], Val(N1)), ntuple(i -> t[N1 + i], Val(N - N1)))
end

Base.Tuple(bt::BiTuple) = (bt.t1..., bt.t2...)
Base.length(::BiTuple{N1, N2}) where {N1, N2} = N1 + N2
Base.iterate(bt::BiTuple, args...) = iterate(Tuple(bt), args...)
Base.getindex(bt::BiTuple, i::Integer) = Tuple(bt)[i]
function Base.eltype(::Type{<:BiTuple{<:Any, <:Any, T1, T2}}) where {T1, T2}
    return promote_type(eltype(T1), eltype(T2))
end

function Base.show(io::IO, bt::BiTuple)
    return print(io, "BiTuple(", bt.t1, ", ", bt.t2, ")")
end

# Equality and `hash` ignore the split and compare the flattened contents.
Base.:(==)(a::BiTuple, b::BiTuple) = Tuple(a) == Tuple(b)
Base.:(==)(bt::BiTuple, t::Tuple) = Tuple(bt) == t
Base.:(==)(t::Tuple, bt::BiTuple) = t == Tuple(bt)
Base.hash(bt::BiTuple, h::UInt) = hash(Tuple(bt), h)

function Base.invperm(bt::BiTuple{N1}) where {N1}
    t = Tuple(bt)
    TupleTools.isperm(t) || throw(ArgumentError("argument is not a permutation"))
    return BiTuple(TupleTools.invperm(t), Val(N1))
end

# Only single-argument `map` preserves the split, since with several operands the split to keep
# would be ambiguous.
Base.map(f, bt::BiTuple) = BiTuple(map(f, bt.t1), map(f, bt.t2))
bipartition(bt::BiTuple, length1::Val) = bipartition(Tuple(bt), length1)
function bipartition(bt::BiTuple, group1::Tuple, group2::Tuple)
    return bipartition(Tuple(bt), group1, group2)
end

"""
    bipartition(t::Tuple, length1::Val) -> (t1, t2)
    bipartition(t::Tuple, perm1::Tuple, perm2::Tuple) -> (t1, t2)

Split `t` into two tuples. The first form takes the first `length1` entries as `t1` and the rest
as `t2`. The second form returns `t1 = t[perm1...]` and `t2 = t[perm2...]`.
"""
function bipartition(t::Tuple, length1::Val)
    bt = BiTuple(t, length1)
    return bt.t1, bt.t2
end
function bipartition(t::Tuple, perm1::Tuple, perm2::Tuple)
    return map(i -> t[i], perm1), map(i -> t[i], perm2)
end
# Split `t` by the two groups of a `BiTuple`.
bipartition(t::Tuple, bt::BiTuple) = bipartition(t, bt.t1, bt.t2)

# Whether `perm_codomain` and `perm_domain` together form a valid bipartitioned permutation.
isbiperm(perm_codomain, perm_domain) = isperm((perm_codomain..., perm_domain...))

"""
    isidentitybiperm(perm_codomain, perm_domain) -> Bool

Whether the bipartitioned permutation `(perm_codomain, perm_domain)` is the identity, that
is, whether `(perm_codomain..., perm_domain...)` is `(1, 2, ..., n)`.
"""
function isidentitybiperm(perm_codomain, perm_domain)
    n = length(perm_codomain)
    return isidentityperm(perm_codomain) &&
        all(i -> perm_domain[i] == n + i, eachindex(perm_domain))
end

"""
    isidentityperm(perm) -> Bool

Whether the permutation `perm` is the identity, that is, whether `perm` is `(1, 2, ..., n)`.
`perm` can be a `Tuple` or an `AbstractVector`.
"""
isidentityperm(perm) = all(i -> perm[i] == i, eachindex(perm))

# The identity bipermutation of `K` dimensions with the first `K_codomain` in the codomain. Both
# are `Val`s so the result is inferrable.
function identitybiperm(::Val{K_codomain}, ::Val{K}) where {K_codomain, K}
    return ntuple(identity, Val(K_codomain)),
        ntuple(i -> K_codomain + i, Val(K - K_codomain))
end
