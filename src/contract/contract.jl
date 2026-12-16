# TODO: Add `contract!!` definitions as pass-throughs to `contract!`.
# TODO: Add `scaledcontract(a1, labels1, a2, labels2, α) = α * contract(a1, labels1, a2, labels2)`.

"""
    contract(a1, labels1, a2, labels2; alg = nothing) -> a_dest, labels_dest

Contract the arrays over the labels they share, returning the result along with the labels of its
dimensions. A label appearing on two operands is summed over, one appearing on a single operand
survives, and `labels_dest` reports the surviving labels in the order the result carries them.

```jldoctest
julia> using TensorAlgebra: contract

julia> a, b = randn(2, 3), randn(3, 4);

julia> ab, labels = contract(a, (:i, :j), b, (:j, :k));

julia> labels
2-element Vector{Symbol}:
 :i
 :k

julia> ab ≈ a * b
true
```

See also [`contractalign`](@ref) to name the output dimensions and get back just the array.
"""
function contract(a1, labels1, a2, labels2; kwargs...)
    return contractconj(false, a1, labels1, false, a2, labels2; kwargs...)
end

"""
    contractalign(labels_dest, a1, labels1, a2, labels2; alg = nothing) -> a_dest

Contract the input arrays over the shared labels, aligning the output array according to the
specified destination labels `labels_dest`. `labels_dest` must match the uncontracted labels,
i.e. `issetequal(labels_dest, symdiff(labels1, labels2))` must be `true`.

```jldoctest
julia> using TensorAlgebra: contractalign

julia> a, b = randn(2, 3), randn(3, 4);

julia> contractalign((:k, :i), a, (:i, :j), b, (:j, :k)) ≈ permutedims(a * b, (2, 1))
true
```
"""
function contractalign(labels_dest, a1, labels1, a2, labels2; kwargs...)
    return contractconjalign(
        labels_dest,
        false,
        a1,
        labels1,
        false,
        a2,
        labels2;
        kwargs...
    )
end

"""
    contractperm(a1, perm1_codomain, perm1_domain, a2, perm2_codomain, perm2_domain;
                 alg = nothing) -> a_dest

Contract `a1` with `a2` over the dimensions `perm1_domain` of `a1` and `perm2_codomain` of
`a2`. The result has the dimensions `perm1_codomain` of `a1` as its codomain and `perm2_domain`
of `a2` as its domain.

See also [`contractpermalign`](@ref).
"""
function contractperm(
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermconj(
        false, a1, perm1_codomain, perm1_domain,
        false, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
end

"""
    contractpermalign(perm_dest_codomain, perm_dest_domain,
                      a1, perm1_codomain, perm1_domain,
                      a2, perm2_codomain, perm2_domain; alg = nothing) -> a_dest

Contract `a1` with `a2` over the dimensions `perm1_domain` of `a1` and `perm2_codomain` of
`a2`, with the result's dimensions in the order given by the destination permutations.
"""
function contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        allocator = DefaultAllocator(), kwargs...
    )
    a_dest = allocate_output(
        contract,
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        allocator_kwargs(output_allocator(allocator))...
    )
    return contractperm!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        allocator_kwargs(allocator)..., kwargs...
    )
end

"""
    contractop(op1, a1, labels1, op2, a2, labels2; alg = nothing) -> a_dest, labels_dest

Contract `op1.(a1)` with `op2.(a2)` over the labels they share, as in [`contract`](@ref).
Each `op` is `identity` or `conj`.
"""
function contractop(op1, a1, labels1, op2, a2, labels2; kwargs...)
    return contractconj(isopconj(op1), a1, labels1, isopconj(op2), a2, labels2; kwargs...)
end

"""
    contractconj(isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2; alg = nothing)
        -> a_dest, labels_dest

[`contractop`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconj(isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2; kwargs...)
    l1, l2 = encode_contraction_labels(labels1, labels2)
    l_dest = contract_labels(l1, l2)
    a_dest =
        contractconjalign(l_dest, isconj1, a1, l1, isconj2, a2, l2; kwargs...)
    return a_dest, decode_contraction_labels(l_dest, labels1, labels2)
end

"""
    contractopalign(labels_dest, op1, a1, labels1, op2, a2, labels2; alg = nothing) -> a_dest

Contract `op1.(a1)` with `op2.(a2)` over the labels they share, with the dimensions of the
result ordered by `labels_dest`, as in [`contractalign`](@ref). Each `op` is `identity` or
`conj`.
"""
function contractopalign(labels_dest, op1, a1, labels1, op2, a2, labels2; kwargs...)
    return contractconjalign(
        labels_dest,
        isopconj(op1),
        a1,
        labels1,
        isopconj(op2),
        a2,
        labels2;
        kwargs...
    )
end

"""
    contractconjalign(labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2;
                      alg = nothing) -> a_dest

[`contractopalign`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconjalign(
        labels_dest,
        isconj1::Bool,
        a1,
        labels1,
        isconj2::Bool,
        a2,
        labels2;
        kwargs...
    )
    isconj1′, a1′ = _unwrap_conj(isconj1, a1)
    isconj2′, a2′ = _unwrap_conj(isconj2, a2)
    return _contractconjalign(
        labels_dest, isconj1′, a1′, labels1, isconj2′, a2′, labels2; kwargs...
    )
end
function _contractconjalign(
        labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2; kwargs...
    )
    t1 = ntuple(i -> labels1[i], Val(ndims(a1)))
    t2 = ntuple(i -> labels2[i], Val(ndims(a2)))
    contracted1 = map(in(t2), t1)
    # Computed from the dimensions, so it is a compile-time constant when `labels_dest` is a tuple.
    K = (ndims(a1) + ndims(a2) - length(labels_dest)) ÷ 2
    count(contracted1) == K || throw(ArgumentError("Invalid contraction labels"))
    # Otherwise `K` is only known at run time, and inferring `_contractconjalign` for an unknown
    # `Val` would analyze the whole contraction with abstract argument types for nothing.
    f = if labels_dest isa Tuple
        _contractconjalign
    else
        Base.inferencebarrier(_contractconjalign)
    end
    return f(Val(K), labels_dest, isconj1, a1, t1, isconj2, a2, t2, contracted1; kwargs...)
end
function _contractconjalign(
        ::Val{K}, labels_dest, isconj1, a1, labels1, isconj2, a2, labels2, contracted1;
        kwargs...
    ) where {K}
    biperm_dest, biperm1, biperm2 =
        labels_to_biperms(contract, Val(K), labels_dest, labels1, labels2, contracted1)
    return contractpermconjalign(
        biperm_dest..., isconj1, a1, biperm1..., isconj2, a2, biperm2...;
        kwargs...
    )
end

"""
    contractpermop(op1, a1, perm1_codomain, perm1_domain, op2, a2, perm2_codomain, perm2_domain;
                   alg = nothing) -> a_dest

Contract `op1.(a1)` with `op2.(a2)` as in [`contractperm`](@ref). Each `op` is `identity` or
`conj`.
"""
function contractpermop(
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermconj(
        isopconj(op1),
        a1,
        perm1_codomain,
        perm1_domain,
        isopconj(op2),
        a2,
        perm2_codomain,
        perm2_domain;
        kwargs...
    )
end

"""
    contractpermconj(isconj1::Bool, a1, perm1_codomain, perm1_domain,
                     isconj2::Bool, a2, perm2_codomain, perm2_domain; alg = nothing) -> a_dest

[`contractpermop`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractpermconj(
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    Ndest_codomain = Val(length(perm1_codomain))
    Ndest = Val(length(perm1_codomain) + length(perm2_domain))
    perm_dest_codomain, perm_dest_domain =
        bipartition(ntuple(identity, Ndest), Ndest_codomain)
    return contractpermconjalign(
        perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
end

"""
    contractpermopalign(perm_dest_codomain, perm_dest_domain,
                        op1, a1, perm1_codomain, perm1_domain,
                        op2, a2, perm2_codomain, perm2_domain; alg = nothing) -> a_dest

Contract `op1.(a1)` with `op2.(a2)` as in [`contractpermalign`](@ref). Each `op` is `identity`
or `conj`.
"""
function contractpermopalign(
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermconjscalealign(
        perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain,
        true; kwargs...
    )
end
# Transition method: without an `op`, take the `contractpermalign` path, since registered
# downstream releases overload it and the `allocate_output(contract, ...)` it calls. Remove once
# they overload `contractpermopscalealign` instead.
function contractpermopalign(
        perm_dest_codomain, perm_dest_domain,
        ::typeof(identity), a1, perm1_codomain, perm1_domain,
        ::typeof(identity), a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        kwargs...
    )
end

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
"""
    contractpermconjalign(perm_dest_codomain, perm_dest_domain,
                          isconj1::Bool, a1, perm1_codomain, perm1_domain,
                          isconj2::Bool, a2, perm2_codomain, perm2_domain; alg = nothing)
        -> a_dest

[`contractpermopalign`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractpermconjalign(
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    isconj1′, a1′ = _unwrap_conj(isconj1, a1)
    isconj2′, a2′ = _unwrap_conj(isconj2, a2)
    return _contractpermconjalign(
        perm_dest_codomain, perm_dest_domain,
        isconj1′, a1′, perm1_codomain, perm1_domain,
        isconj2′, a2′, perm2_codomain, perm2_domain;
        kwargs...
    )
end
function _contractpermconjalign(
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermopalign(
        perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain;
        kwargs...
    )
end

"""
    contractpermopscalealign(perm_dest_codomain, perm_dest_domain,
                             op1, a1, perm1_codomain, perm1_domain,
                             op2, a2, perm2_codomain, perm2_domain, α; alg = nothing) -> a_dest

Return `α` times the contraction of `op1.(a1)` with `op2.(a2)` as in
[`contractpermopalign`](@ref), with the element type promoted over `α`.
"""
function contractpermopscalealign(
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number;
        kwargs...
    )
    return contractpermconjscalealign(
        perm_dest_codomain,
        perm_dest_domain,
        isopconj(op1),
        a1,
        perm1_codomain,
        perm1_domain,
        isopconj(op2),
        a2,
        perm2_codomain,
        perm2_domain,
        α;
        kwargs...
    )
end

"""
    contractpermconjscalealign(perm_dest_codomain, perm_dest_domain,
                               isconj1::Bool, a1, perm1_codomain, perm1_domain,
                               isconj2::Bool, a2, perm2_codomain, perm2_domain, α;
                               alg = nothing) -> a_dest

[`contractpermopscalealign`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractpermconjscalealign(
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number;
        kwargs...
    )
    isconj1′, a1′ = _unwrap_conj(isconj1, a1)
    isconj2′, a2′ = _unwrap_conj(isconj2, a2)
    return _contractpermconjscalealign(
        perm_dest_codomain, perm_dest_domain,
        isconj1′, a1′, perm1_codomain, perm1_domain,
        isconj2′, a2′, perm2_codomain, perm2_domain,
        α; kwargs...
    )
end
function _contractpermconjscalealign(
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number;
        allocator = DefaultAllocator(), kwargs...
    )
    a_dest = allocate_output(
        contractpermconjscalealign,
        perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α; allocator_kwargs(output_allocator(allocator))...
    )
    return contractpermconjscale!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α; allocator_kwargs(allocator)..., kwargs...
    )
end

"""
    contractpermopscale!(a_dest, perm_dest_codomain, perm_dest_domain,
                         op1, a1, perm1_codomain, perm1_domain,
                         op2, a2, perm2_codomain, perm2_domain, α; alg = nothing) -> a_dest

In-place counterpart of [`contractpermopscalealign`](@ref): overwrite `a_dest` with `α` times
the contraction of `op1.(a1)` with `op2.(a2)`.
"""
function contractpermopscale!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number;
        kwargs...
    )
    return contractpermconjscale!(
        a_dest,
        perm_dest_codomain,
        perm_dest_domain,
        isopconj(op1),
        a1,
        perm1_codomain,
        perm1_domain,
        isopconj(op2),
        a2,
        perm2_codomain,
        perm2_domain,
        α;
        kwargs...
    )
end

"""
    contractpermconjscale!(a_dest, perm_dest_codomain, perm_dest_domain,
                           isconj1::Bool, a1, perm1_codomain, perm1_domain,
                           isconj2::Bool, a2, perm2_codomain, perm2_domain, α;
                           alg = nothing) -> a_dest

[`contractpermopscale!`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractpermconjscale!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number;
        kwargs...
    )
    return contractpermconjadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α, false; kwargs...
    )
end

"""
    contract!(a_dest, labels_dest, a1, labels1, a2, labels2; alg = nothing) -> a_dest

Overwrite `a_dest`, with dimensions labeled by `labels_dest`, with the contraction of `a1` and
`a2` over their shared labels.

See also [`contract`](@ref) and [`contractadd!`](@ref).
"""
function contract!(
        a_dest, labels_dest,
        a1, labels1,
        a2, labels2;
        kwargs...
    )
    return contractadd!(
        a_dest, labels_dest, a1, labels1, a2, labels2, true, false; kwargs...
    )
end

"""
    contractperm!(a_dest, perm_dest_codomain, perm_dest_domain,
                  a1, perm1_codomain, perm1_domain,
                  a2, perm2_codomain, perm2_domain; alg = nothing) -> a_dest

Overwrite `a_dest` with the contraction of `a1` and `a2` as in [`contractpermalign`](@ref).

See also [`contractperm`](@ref) and [`contractpermadd!`](@ref).
"""
function contractperm!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain,
        true, false; kwargs...
    )
end

"""
    contractop!(a_dest, labels_dest, op1, a1, labels1, op2, a2, labels2; alg = nothing) -> a_dest

Overwrite `a_dest` with the contraction of `op1.(a1)` and `op2.(a2)` as in
[`contract!`](@ref). Each `op` is `identity` or `conj`.

See also [`contractopadd!`](@ref).
"""
function contractop!(
        a_dest, labels_dest,
        op1, a1, labels1,
        op2, a2, labels2;
        kwargs...
    )
    return contractconj!(
        a_dest,
        labels_dest,
        isopconj(op1),
        a1,
        labels1,
        isopconj(op2),
        a2,
        labels2;
        kwargs...
    )
end

"""
    contractconj!(a_dest, labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2;
                  alg = nothing) -> a_dest

[`contractop!`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconj!(
        a_dest, labels_dest,
        isconj1::Bool, a1, labels1,
        isconj2::Bool, a2, labels2;
        kwargs...
    )
    return contractconjadd!(
        a_dest, labels_dest, isconj1, a1, labels1, isconj2, a2, labels2, true,
        false; kwargs...
    )
end

"""
    contractpermop!(a_dest, perm_dest_codomain, perm_dest_domain,
                    op1, a1, perm1_codomain, perm1_domain,
                    op2, a2, perm2_codomain, perm2_domain; alg = nothing) -> a_dest

Overwrite `a_dest` with the contraction of `op1.(a1)` and `op2.(a2)` as in
[`contractperm!`](@ref). Each `op` is `identity` or `conj`.

See also [`contractpermopadd!`](@ref).
"""
function contractpermop!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermconj!(
        a_dest,
        perm_dest_codomain,
        perm_dest_domain,
        isopconj(op1),
        a1,
        perm1_codomain,
        perm1_domain,
        isopconj(op2),
        a2,
        perm2_codomain,
        perm2_domain;
        kwargs...
    )
end

"""
    contractpermconj!(a_dest, perm_dest_codomain, perm_dest_domain,
                      isconj1::Bool, a1, perm1_codomain, perm1_domain,
                      isconj2::Bool, a2, perm2_codomain, perm2_domain; alg = nothing) -> a_dest

[`contractpermop!`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractpermconj!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain;
        kwargs...
    )
    return contractpermconjadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        true, false; kwargs...
    )
end

"""
    contractadd!(a_dest, labels_dest, a1, labels1, a2, labels2, α, β; alg = nothing) -> a_dest

`a_dest = β * a_dest + α * a1 * a2`, contracting over the labels shared by `a1` and `a2`,
with `labels_dest` labeling the dimensions of `a_dest`.

See also [`contract!`](@ref).
"""
function contractadd!(
        a_dest, labels_dest,
        a1, labels1,
        a2, labels2,
        α::Number, β::Number;
        kwargs...
    )
    return contractconjadd!(
        a_dest, labels_dest, false, a1, labels1, false, a2, labels2, α, β; kwargs...
    )
end

"""
    contractpermadd!(a_dest, perm_dest_codomain, perm_dest_domain,
                     a1, perm1_codomain, perm1_domain,
                     a2, perm2_codomain, perm2_domain, α, β; alg = nothing) -> a_dest

`a_dest = β * a_dest + α * a1 * a2`, contracting over the dimensions `perm1_domain` of `a1`
and `perm2_codomain` of `a2`, with the dimensions of `a_dest` ordered by the destination
permutations.

See also [`contractperm!`](@ref).
"""
function contractpermadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain,
        α::Number, β::Number;
        kwargs...
    )
    return contractpermconjadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        false, a1, perm1_codomain, perm1_domain,
        false, a2, perm2_codomain, perm2_domain,
        α, β; kwargs...
    )
end

"""
    contractopadd!(a_dest, labels_dest, op1, a1, labels1, op2, a2, labels2, α, β;
                   alg = nothing) -> a_dest

`a_dest = β * a_dest + α * op1.(a1) * op2.(a2)`, contracting over the labels shared by `a1`
and `a2`, with `labels_dest` labeling the dimensions of `a_dest`. Each `op` is `identity` or
`conj`.
"""
function contractopadd!(
        a_dest, labels_dest,
        op1, a1, labels1,
        op2, a2, labels2,
        α::Number, β::Number;
        kwargs...
    )
    return contractconjadd!(
        a_dest,
        labels_dest,
        isopconj(op1),
        a1,
        labels1,
        isopconj(op2),
        a2,
        labels2,
        α,
        β;
        kwargs...
    )
end

"""
    contractconjadd!(a_dest, labels_dest, isconj1::Bool, a1, labels1,
                     isconj2::Bool, a2, labels2, α, β; alg = nothing) -> a_dest

[`contractopadd!`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconjadd!(
        a_dest, labels_dest,
        isconj1::Bool, a1, labels1,
        isconj2::Bool, a2, labels2,
        α::Number, β::Number;
        kwargs...
    )
    isconj1′, a1′ = _unwrap_conj(isconj1, a1)
    isconj2′, a2′ = _unwrap_conj(isconj2, a2)
    return _contractconjadd!(
        a_dest, labels_dest, isconj1′, a1′, labels1, isconj2′, a2′, labels2, α, β; kwargs...
    )
end
function _contractconjadd!(
        a_dest, labels_dest,
        isconj1::Bool, a1, labels1,
        isconj2::Bool, a2, labels2,
        α::Number, β::Number;
        kwargs...
    )
    t1 = ntuple(i -> labels1[i], Val(ndims(a1)))
    t2 = ntuple(i -> labels2[i], Val(ndims(a2)))
    contracted1 = map(in(t2), t1)
    # Computed from the dimensions, so it is a compile-time constant.
    K = (ndims(a1) + ndims(a2) - ndims(a_dest)) ÷ 2
    count(contracted1) == K || throw(ArgumentError("Invalid contraction labels"))
    return _contractconjadd!(
        Val(K), a_dest, labels_dest,
        isconj1, a1, t1, isconj2, a2, t2, α, β, contracted1; kwargs...
    )
end
function _contractconjadd!(
        ::Val{K}, a_dest, labels_dest,
        isconj1, a1, labels1, isconj2, a2, labels2,
        α::Number, β::Number, contracted1; kwargs...
    ) where {K}
    biperm_dest, biperm1, biperm2 =
        labels_to_biperms(contract, Val(K), labels_dest, labels1, labels2, contracted1)
    return contractpermconjadd!(
        a_dest, biperm_dest..., isconj1, a1, biperm1..., isconj2, a2,
        biperm2..., α, β; kwargs...
    )
end

"""
    contractpermopadd!(a_dest, perm_dest_codomain, perm_dest_domain,
                       op1, a1, perm1_codomain, perm1_domain,
                       op2, a2, perm2_codomain, perm2_domain, α, β;
                       alg = nothing, backend = nothing,
                       allocator = TensorAlgebra.DefaultAllocator()) -> a_dest
    contractpermopadd!(alg, a_dest, perm_dest_codomain, perm_dest_domain,
                       op1, a1, perm1_codomain, perm1_domain,
                       op2, a2, perm2_codomain, perm2_domain, α, β) -> a_dest

`a_dest = β * a_dest + α * op1.(a1) * op2.(a2)`, contracting over the dimensions
`perm1_domain` of `a1` and `perm2_codomain` of `a2`, with the dimensions of `a_dest` ordered
by the destination permutations. Each `op` is `identity` or `conj`. Passing only `backend` uses
the algorithm that backend implements, [`MatricizeContract`](@ref) unless it only provides a
[`DirectContract`](@ref). The algorithm allocates its temporaries from `allocator` and releases
them before returning.

An array type overloads the second form for the algorithms it supports.
"""
function contractpermopadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number;
        alg = nothing, backend = nothing, allocator = DefaultAllocator()
    )
    # Inputs are validated by the algorithm's method.
    kwargs = isnothing(backend) ? (;) : (; backend)
    algorithm = select_algorithm(contract!, alg, (a_dest, a1, a2); kwargs...)
    return contractpermconjadd!(
        algorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain,
        α, β; allocator_kwargs(allocator)...
    )
end

# Required interface of a contraction backend other than `MatricizeContract`.
function contractpermopadd!(
        algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number; kwargs...
    )
    return throw(
        MethodError(
            contractpermopadd!,
            (
                algorithm,
                a_dest, perm_dest_codomain, perm_dest_domain,
                op1, a1, perm1_codomain, perm1_domain,
                op2, a2, perm2_codomain, perm2_domain,
                α, β,
            )
        )
    )
end

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
"""
    contractpermconjadd!(a_dest, perm_dest_codomain, perm_dest_domain,
                         isconj1::Bool, a1, perm1_codomain, perm1_domain,
                         isconj2::Bool, a2, perm2_codomain, perm2_domain, α, β;
                         alg = nothing) -> a_dest
    contractpermconjadd!(alg::ContractAlgorithm, a_dest, perm_dest_codomain, perm_dest_domain,
                         isconj1::Bool, a1, perm1_codomain, perm1_domain,
                         isconj2::Bool, a2, perm2_codomain, perm2_domain, α, β) -> a_dest

[`contractpermopadd!`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractpermconjadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number;
        kwargs...
    )
    isconj1′, a1′ = _unwrap_conj(isconj1, a1)
    isconj2′, a2′ = _unwrap_conj(isconj2, a2)
    return _contractpermconjadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1′, a1′, perm1_codomain, perm1_domain,
        isconj2′, a2′, perm2_codomain, perm2_domain,
        α, β; kwargs...
    )
end
function _contractpermconjadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number;
        kwargs...
    )
    return contractpermopadd!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α, β; kwargs...
    )
end
function contractpermconjadd!(
        algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number; kwargs...
    )
    return contractpermopadd!(
        algorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α, β; kwargs...
    )
end

# Keyed on `contract!` rather than `contract` so a backend can choose on the destination as well
# as on the operands.
function default_algorithm(
        ::typeof(contract!), ::Type{<:Tuple{AbstractArray, AbstractArray, AbstractArray}}
    )
    return MatricizeContract()
end
# With a backend, the algorithm is the one that backend implements, `MatricizeContract` unless the
# backend type says otherwise.
function default_algorithm(::typeof(contract!), args::Tuple; backend = nothing, kwargs...)
    isnothing(backend) && isempty(kwargs) &&
        return default_algorithm(contract!, typeof(args))
    return default_contract_algorithm(something(backend, DefaultBackend()), args; kwargs...)
end
function default_contract_algorithm(backend, args::Tuple; kwargs...)
    return MatricizeContract(; backend, kwargs...)
end

function contractpermopadd!(
        algorithm::DirectContract,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number; allocator = DefaultAllocator()
    )
    backend = resolve_backend(contract!, algorithm.backend, (a_dest, a1, a2))
    return contractpermconjadd_direct!(
        backend,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain,
        α, β; allocator_kwargs(allocator)...
    )
end

# The backend levels of `DirectContract` and `MatricizeContract`, overloaded for each backend type.
function contractpermconjadd_direct! end
function contractpermconjadd_matricize! end
