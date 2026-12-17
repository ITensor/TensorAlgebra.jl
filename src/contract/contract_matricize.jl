using LinearAlgebra: mul!

function contractpermopadd!(
        algorithm::MatricizeContract,
        a_dest::AbstractArray, biperm_dest_codomain, biperm_dest_domain,
        op1, a1::AbstractArray, biperm1_codomain, biperm1_domain,
        op2, a2::AbstractArray, biperm2_codomain, biperm2_domain,
        α::Number, β::Number; allocator = DefaultAllocator()
    )
    backend = resolve_backend(contract!, algorithm.backend, (a_dest, a1, a2))
    return contractpermconjadd_matricize!(
        backend, algorithm.permute_alg,
        a_dest, biperm_dest_codomain, biperm_dest_domain,
        isopconj(op1), a1, biperm1_codomain, biperm1_domain,
        isopconj(op2), a2, biperm2_codomain, biperm2_domain,
        α, β; allocator_kwargs(allocator)...
    )
end

# Matricize both operands, multiply, and write the product into the destination.
function contractpermconjadd_matricize!(
        ::NativeBackend, permute_alg,
        a_dest, biperm_dest_codomain, biperm_dest_domain,
        isconj1::Bool, a1, biperm1_codomain, biperm1_domain,
        isconj2::Bool, a2, biperm2_codomain, biperm2_domain,
        α::Number, β::Number; allocator = DefaultAllocator()
    )
    biperm_dest = (biperm_dest_codomain..., biperm_dest_domain...)
    TupleTools.isperm(biperm_dest) ||
        throw(ArgumentError("destination permutation is not a permutation"))
    invperm_codomain, invperm_domain =
        bipartition(TupleTools.invperm(biperm_dest), Val(length(biperm1_codomain)))
    check_input(
        contractpermconjadd!,
        a_dest, biperm_dest_codomain, biperm_dest_domain,
        isconj1, a1, biperm1_codomain, biperm1_domain,
        isconj2, a2, biperm2_codomain, biperm2_domain,
        α, β
    )
    (; swap, contracted1, contracted2) = matricized_contract_layout(
        a_dest, invperm_codomain, invperm_domain,
        isconj1, a1, biperm1_codomain, biperm1_domain,
        isconj2, a2, biperm2_codomain, biperm2_domain
    )
    # Released GradedArrays overloads of the matricize functions take no keywords, so pass `alg`
    # and `allocator` only when one was chosen. The matricized copies and the product are
    # temporaries, released once the product is written into `a_dest`.
    kwargs = (;
        (permute_alg === DefaultAlgorithm() ? (;) : (; alg = permute_alg))...,
        allocator_kwargs(temporary_allocator(allocator))...,
    )
    checkpoint(allocator) do
        if swap
            contractpermconjadd_layout!(
                a_dest, invperm_domain, invperm_codomain,
                isconj2, a2, biperm2_domain, contracted2,
                isconj1, a1, contracted1, biperm1_codomain,
                α, β; kwargs...
            )
        else
            contractpermconjadd_layout!(
                a_dest, invperm_codomain, invperm_domain,
                isconj1, a1, biperm1_codomain, contracted1,
                isconj2, a2, contracted2, biperm2_domain,
                α, β; kwargs...
            )
        end
        return nothing
    end
    return a_dest
end

# The layout of a matricized contraction that copies the fewest elements. With `swap` the
# product is `a2 * a1` instead of `a1 * a2`, and `contracted1` and `contracted2` are the
# contracted legs of `a1` and `a2`, both in `a1`'s or both in `a2`'s storage order. Inlined, since
# the call alone measurably slows down small contractions.
@inline function matricized_contract_layout(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, open1, contracted1,
        isconj2::Bool, a2, contracted2, open2
    )
    p = TupleTools.sortperm(contracted2)
    contracted1_alt = map(i -> contracted1[i], p)
    contracted2_alt = map(i -> contracted2[i], p)
    # `a1 * a2` with the contracted legs in `a1`'s and then in `a2`'s order, followed by `a2 * a1`
    # likewise.
    splits1 = (
        (open1, contracted1), (open1, contracted1_alt),
        (contracted1, open1), (contracted1_alt, open1),
    )
    splits2 = (
        (contracted2, open2), (contracted2_alt, open2),
        (open2, contracted2), (open2, contracted2_alt),
    )
    split_dest = (perm_dest_codomain, perm_dest_domain)
    split_dest_swapped = (perm_dest_domain, perm_dest_codomain)
    splits_dest = (split_dest, split_dest, split_dest_swapped, split_dest_swapped)
    costs = map(splits1, splits2, splits_dest) do split1, split2, split_dest
        return cost(matricizeconj, isconj1, a1, split1...) +
            cost(matricizeconj, isconj2, a2, split2...) +
            cost(unmatricizeadd!, a_dest, split_dest...)
    end
    i = argmin(costs)
    return (;
        swap = i > 2,
        contracted1 = isodd(i) ? contracted1 : contracted1_alt,
        contracted2 = isodd(i) ? contracted2 : contracted2_alt,
    )
end

# The number of elements copied to matricize `a`, or to write the destination, through one split.
# Each sees one array and is kept out of line, so it compiles per array type rather than per pair
# of operands.
@noinline function cost(
        ::typeof(matricizeconj), isconj::Bool, a, perm_codomain, perm_domain
    )
    isoutputview(matricizeconj, isconj, a, perm_codomain, perm_domain) && return 0
    return length(a)
end
@noinline function cost(::typeof(unmatricizeadd!), a_dest, perm_codomain, perm_domain)
    iswritethrough(a_dest, perm_codomain, perm_domain) && return 0
    return length(a_dest)
end

# Only a plain (not transposed) view is written through, since `mul!` into a lazy `transpose` does
# not use BLAS.
function iswritethrough(a_dest, perm_codomain, perm_domain)
    return isidentitybiperm(perm_codomain, perm_domain) &&
        isoutputview(matricizeconj, false, a_dest, perm_codomain, perm_domain)
end

# One storage layout of the matricized contraction, with `a1` and `a2` the left and right factor.
function contractpermconjadd_layout!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α, β; kwargs...
    )
    a1_mat = matricizeconj(isconj1, a1, perm1_codomain, perm1_domain; kwargs...)
    a2_mat = matricizeconj(isconj2, a2, perm2_codomain, perm2_domain; kwargs...)
    # The matricizations are inferred as a `Union` of `Matrix`, `Transpose` and `Adjoint`, which
    # would make the compiler analyze the matrix product on that `Union`. Dispatching at run time
    # reaches the method for the concrete types, which is usually already compiled.
    if iswritethrough(a_dest, perm_dest_codomain, perm_dest_domain)
        a_dest_mat = matricizeconjview(false, a_dest, perm_dest_codomain, perm_dest_domain)
        Base.inferencebarrier(mul!)(a_dest_mat, a1_mat, a2_mat, α, β)
    else
        Base.inferencebarrier(unmatricizemuladd!)(
            a_dest, a1_mat, a2_mat, perm_dest_codomain, perm_dest_domain, α, β; kwargs...
        )
    end
    return a_dest
end

# `a_dest = β * a_dest + α * unmatricize(m1 * m2)`. The product is scattered into `a_dest` with `α`
# and `β` folded in, so `a_dest` is never gathered.
function unmatricizemuladd!(
        a_dest, m1, m2, perm_codomain, perm_domain, α, β;
        allocator = DefaultAllocator(), kwargs...
    )
    m = if allocator === DefaultAllocator()
        m1 * m2
    else
        mul!(allocate_output(*, m1, m2; allocator), m1, m2)
    end
    unmatricizeadd!(
        a_dest, m, perm_codomain, perm_domain, α, β; allocator_kwargs(allocator)...,
        kwargs...
    )
    return nothing
end
