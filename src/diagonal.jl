using LinearAlgebra: Diagonal

# Preserve `Diagonal` wherever the result is still diagonal. These methods hook the lowest-level
# primitives, so the wrappers built on them preserve it too.

# `similar` of a `Diagonal` at a rank other than 2 gives an `Array` whatever the storage, so
# allocate from the diagonal to keep the result on the same device.
function similar_map(a::Diagonal, ::Type{T}, axes_codomain, axes_domain) where {T}
    return similar_map(a.diag, T, axes_codomain, axes_domain)
end
function similar_map(
        allocator, a::Diagonal, ::Type{T}, axes_codomain, axes_domain
    ) where {T}
    return similar_map(allocator, a.diag, T, axes_codomain, axes_domain)
end

# Write through the diagonal vector. A fill or broadcast into a `Diagonal` of a GPU vector visits
# every entry of the full matrix, and GPUArrays' `fill!` kernel for it fails to compile on Julia 1.10
# (the off-diagonal error message in `setindex!` is built eagerly there).
zero!(a::Diagonal) = (zero!(a.diag); a)
scale!(a::Diagonal, β::Number) = (scale!(a.diag, β); a)

# Permuting the two axes of a square `Diagonal` (identity or transpose) leaves it
# unchanged, so the lazy permutation is the matrix itself.
permuteddims(a::Diagonal, perm) = a

# Same reasoning for the in-place accumulate: skip the permutation and accumulate
# straight onto the destination.
function bipermutedimsopadd!(
        dest::Diagonal, op, src::Diagonal,
        perm_codomain, perm_domain,
        α::Number, β::Number
    )
    check_input(bipermutedimsconjadd!, dest, isopconj(op), src, perm_codomain, perm_domain)
    _conjadd!(dest.diag, isopconj(op), src.diag, α, β)
    return dest
end

# The bipermutation of a square `Diagonal` is again a square `Diagonal`. This is decided from
# `src` since the axes alone do not encode that the result is square.
function allocate_output(
        ::typeof(bipermutedimsconjscale), isconj::Bool, src::Diagonal, perm_codomain,
        perm_domain, α; allocator = DefaultAllocator()
    )
    T = Base.promote_op(*, typeof(α), eltype(src))
    allocator === DefaultAllocator() && return Diagonal(similar(src.diag, T))
    return Diagonal(similar_map(allocator, src.diag, T, axes(src.diag), ()))
end

# The `{1,1}` matricization of a `Diagonal` is `a` itself, which keeps it a `Diagonal`
# downstream.
function isoutputview(
        ::typeof(matricizeop), op, a::Diagonal, perm_codomain::Tuple{Int},
        perm_domain::Tuple{Int}
    )
    return op === identity && isidentitybiperm(perm_codomain, perm_domain)
end
function matricizeopview(
        op, a::Diagonal, perm_codomain::Tuple{Int}, perm_domain::Tuple{Int}
    )
    return a
end
# A `{1,1}` unmatricize is the identity, so the result stays `Diagonal`.
function isoutputview(
        ::typeof(unmatricize), m::Diagonal,
        axes_codomain::Tuple{<:AbstractUnitRange}, axes_domain::Tuple{<:AbstractUnitRange}
    )
    return true
end
function unmatricizeview(
        m::Diagonal,
        axes_codomain::Tuple{<:AbstractUnitRange}, axes_domain::Tuple{<:AbstractUnitRange}
    )
    check_input(unmatricize, m, axes_codomain, axes_domain)
    return m
end
function unmatricize(
        m::Diagonal,
        axes_codomain::Tuple{<:AbstractUnitRange}, axes_domain::Tuple{<:AbstractUnitRange}
    )
    return unmatricizeview(m, axes_codomain, axes_domain)
end
# `similar(::Diagonal, ...)` keeps the storage type only for one or two dimensions.
function allocate_output(
        ::typeof(unmatricize), m::Diagonal, axes_codomain, axes_domain;
        allocator = DefaultAllocator()
    )
    allocator === DefaultAllocator() &&
        return similar(m.diag, eltype(m), (axes_codomain..., conj.(axes_domain)...))
    return similar_map(allocator, m.diag, eltype(m), axes_codomain, axes_domain)
end
# Any other split is not representable as a `Diagonal`. `similar(m, axes(m))` densifies while
# keeping `m`'s array backend, where a plain `Array` would force the result onto the CPU.
function unmatricize(m::Diagonal, axes_codomain::Tuple, axes_domain::Tuple)
    return unmatricize(copyto!(similar(m, axes(m)), m), axes_codomain, axes_domain)
end

# Contracting two `Diagonal`s to a `{1,1}` destination gives a `Diagonal`. Other destination
# shapes fall back to the generic dense allocation.
function allocate_output(
        ::typeof(contractpermopscalealign),
        perm_dest_codomain::Tuple{Int}, perm_dest_domain::Tuple{Int},
        op1, a1::Diagonal, perm1_codomain, perm1_domain,
        op2, a2::Diagonal, perm2_codomain, perm2_domain,
        α; allocator = DefaultAllocator()
    )
    axes_codomain_dest, _ = output_axes(
        contractpermconjalign,
        perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain
    )
    T = Base.promote_op(*, typeof(α), Base.promote_op(matprod, eltype(a1), eltype(a2)))
    allocator === DefaultAllocator() &&
        return Diagonal(zero!(similar(a1.diag, T, (only(axes_codomain_dest),))))
    return Diagonal(zero!(similar_map(allocator, a1.diag, T, axes_codomain_dest, ())))
end

function allocate_output(
        ::typeof(*), m1::Diagonal, m2::Diagonal; allocator = DefaultAllocator()
    )
    T = Base.promote_op(matprod, eltype(m1), eltype(m2))
    return Diagonal(similar_map(allocator, m2.diag, T, axes(m2.diag), ()))
end
