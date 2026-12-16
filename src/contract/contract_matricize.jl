using LinearAlgebra: BlasFloat, mul!

# Matricize both operands, multiply, and write the product into the destination.
function contractpermopadd!(
        ::MatricizeContract,
        a_dest::AbstractArray, biperm_dest_codomain, biperm_dest_domain,
        op1, a1::AbstractArray, biperm1_codomain, biperm1_domain,
        op2, a2::AbstractArray, biperm2_codomain, biperm2_domain,
        α::Number, β::Number
    )
    isconj1 = isopconj(op1)
    isconj2 = isopconj(op2)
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
    if swap
        contractpermconjadd_layout!(
            a_dest, invperm_domain, invperm_codomain,
            isconj2, a2, biperm2_domain, contracted2,
            isconj1, a1, contracted1, biperm1_codomain,
            α, β
        )
    else
        contractpermconjadd_layout!(
            a_dest, invperm_codomain, invperm_domain,
            isconj1, a1, biperm1_codomain, contracted1,
            isconj2, a2, contracted2, biperm2_domain,
            α, β
        )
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
    function layout_cost(split1, split2, split_dest)
        return cost(matricizeconj, isconj1, a1, split1...) +
            cost(matricizeconj, isconj2, a2, split2...) +
            cost(unmatricizeadd!, a_dest, split_dest...)
    end
    split_dest = (perm_dest_codomain, perm_dest_domain)
    # Comparing all the layouts takes a significant part of a small contraction, so skip it when
    # the first one, which `argmin` would pick on a tie, copies nothing.
    cost1 = layout_cost((open1, contracted1), (contracted2, open2), split_dest)
    iszero(cost1) && return (; swap = false, contracted1, contracted2)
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
    split_dest_swapped = (perm_dest_domain, perm_dest_codomain)
    splits_dest = (split_dest, split_dest, split_dest_swapped, split_dest_swapped)
    costs = (
        cost1,
        map(layout_cost, Base.tail(splits1), Base.tail(splits2), Base.tail(splits_dest))...,
    )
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
    # A conjugated complex `StridedView` is a different type, so that case takes the generic path.
    # Other element types also take it, since Strided's non-BLAS matrix product compiles slowly.
    T = eltype(a_dest)
    if T <: BlasFloat && eltype(a1) === T && eltype(a2) === T &&
            SV.isstrided(a_dest) && SV.isstrided(a1) && SV.isstrided(a2) &&
            (!isconj1 || T <: Real) && (!isconj2 || T <: Real)
        return contractpermadd_strided!(
            a_dest, perm_dest_codomain, perm_dest_domain,
            a1, perm1_codomain, perm1_domain,
            a2, perm2_codomain, perm2_domain,
            α, β; kwargs...
        )
    end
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

# The layout of strided arrays as `StridedView` matrices. Views and copies have the same type,
# unlike the `Matrix`, `Transpose` and `Adjoint` of the generic path, so the matrix product
# dispatches statically.
function contractpermadd_strided!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain,
        α, β; kwargs...
    )
    m1 = matricize_strided(a1, perm1_codomain, perm1_domain; kwargs...)
    m2 = matricize_strided(a2, perm2_codomain, perm2_domain; kwargs...)
    if isoutputview(matricizeconj, false, a_dest, perm_dest_codomain, perm_dest_domain)
        m_dest = matricize_strided(a_dest, perm_dest_codomain, perm_dest_domain)
        mul!(m_dest, m1, m2, α, β)
    else
        m = similar(
            a_dest,
            promote_type(eltype(m1), eltype(m2)),
            (size(m1, 1), size(m2, 2))
        )
        mul!(SV.StridedView(m), m1, m2)
        # Behind a barrier so that the scatter is compiled only for contractions that need it.
        Base.inferencebarrier(unmatricizeadd!)(
            a_dest, m, perm_dest_codomain, perm_dest_domain, α, β; kwargs...
        )
    end
    return a_dest
end

# Built from the sizes and strides rather than with `sreshape`, which costs a noticeable part of a
# small contraction. A view merges each group of dimensions, so the group's stride is that of its
# first dimension of size other than 1.
function matricize_strided(a, perm_codomain, perm_domain; kwargs...)
    isoutputview(matricizeconj, false, a, perm_codomain, perm_domain) ||
        return SV.StridedView(
        matricizeconjcopy(false, a, perm_codomain, perm_domain; kwargs...)
    )
    a_strided = SV.StridedView(a)
    sz = size(a_strided)
    st = strides(a_strided)
    sizes = (prod(map(i -> sz[i], perm_codomain)), prod(map(i -> sz[i], perm_domain)))
    strides_m = (groupstride(sz, st, perm_codomain), groupstride(sz, st, perm_domain))
    return SV.unsafe_stridedview(a_strided, sizes, strides_m)
end
groupstride(sz, st, ::Tuple{}) = 1
function groupstride(sz, st, perm::Tuple)
    return isone(sz[first(perm)]) ? groupstride(sz, st, Base.tail(perm)) : st[first(perm)]
end

# `a_dest = β * a_dest + α * unmatricize(m1 * m2)`. The product is scattered into `a_dest` with `α`
# and `β` folded in, so `a_dest` is never gathered.
function unmatricizemuladd!(a_dest, m1, m2, perm_codomain, perm_domain, α, β; kwargs...)
    unmatricizeadd!(a_dest, m1 * m2, perm_codomain, perm_domain, α, β; kwargs...)
    return nothing
end
