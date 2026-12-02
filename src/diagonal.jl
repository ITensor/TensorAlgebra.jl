using LinearAlgebra: Diagonal

# Preserve `Diagonal` wherever the result is still diagonal. These methods hook the lowest-level
# primitives, so the wrappers built on them preserve it too.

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
    check_input(bipermutedimsopadd!, dest, op, src, perm_codomain, perm_domain)
    _opadd!(dest.diag, op, src.diag, α, β)
    return dest
end

# The bipermutation of a square `Diagonal` is again a square `Diagonal`. This is decided from
# `src` since the axes alone do not encode that the result is square.
function allocate_output(
        ::typeof(permutedimsop),
        op,
        src::Diagonal,
        perm_codomain,
        perm_domain
    )
    T = Base.promote_op(op, eltype(src))
    return Diagonal(similar(src.diag, T))
end

# The `{1,1}` matricization of a `Diagonal` is `a` itself, which keeps it a `Diagonal`
# downstream.
function is_output_view(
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
function unmatricize(
        m::Diagonal,
        axes_codomain::Tuple{<:AbstractUnitRange}, axes_domain::Tuple{<:AbstractUnitRange}
    )
    check_input(unmatricize, m, axes_codomain, axes_domain)
    return m
end
# Any other split is not representable as a `Diagonal`. `similar(m, axes(m))` densifies while
# keeping `m`'s array backend, where a plain `Array` would force the result onto the CPU.
function unmatricize(m::Diagonal, axes_codomain::Tuple, axes_domain::Tuple)
    return unmatricize(copyto!(similar(m, axes(m)), m), axes_codomain, axes_domain)
end

# Contracting two `Diagonal`s to a `{1,1}` destination gives a `Diagonal`. Other destination
# shapes fall back to the generic dense allocation.
function allocate_output(
        ::typeof(contractpermalign),
        perm_dest_codomain::Tuple{Int}, perm_dest_domain::Tuple{Int},
        a1::Diagonal, perm1_codomain, perm1_domain,
        a2::Diagonal, perm2_codomain, perm2_domain
    )
    check_input(
        contractpermalign,
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    axes_codomain_dest, _ = output_axes(
        contractpermalign,
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    T = Base.promote_op(matprod, eltype(a1), eltype(a2))
    return Diagonal(zero!(similar(a1.diag, T, (only(axes_codomain_dest),))))
end
