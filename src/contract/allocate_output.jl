using LinearAlgebra: Adjoint, Transpose

# Kept out of line so it compiles per array type, not per pair of operands.
@noinline function check_biperm(a, perm_codomain, perm_domain)
    ndims(a) == length(perm_codomain) + length(perm_domain) ||
        throw(ArgumentError("Invalid bipartitioned permutation"))
    isbiperm(perm_codomain, perm_domain) ||
        throw(ArgumentError("Invalid bipartitioned permutation"))
    return nothing
end

# Each pair of contracted axes must be dual to each other. Kept out of line and given only the
# axes, so it compiles per axis type rather than per pair of operands.
@noinline function check_contracted_axes(
        isconj1::Bool, axes1::Tuple, isconj2::Bool, axes2::Tuple
    )
    axes1 = isconj1 ? map(conj, axes1) : axes1
    axes2 = isconj2 ? map(conj, axes2) : axes2
    length(axes1) == length(axes2) || throw(
        ArgumentError(
            "Number of contracted axes do not match: `a1` has $(length(axes1)), `a2` has $(length(axes2))"
        )
    )
    for (k, (ax1, ax2)) in enumerate(zip(axes1, axes2))
        dual(ax1) == ax2 || throw(
            ArgumentError(
                "Contracted axes do not match: contracted pair $k is $ax1 in the first operand and $ax2 in the second"
            )
        )
    end
    return nothing
end

function check_input(
        ::typeof(contractpermconjadd!),
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    check_biperm(a1, perm1_codomain, perm1_domain)
    check_biperm(a2, perm2_codomain, perm2_domain)
    length(perm_dest_codomain) + length(perm_dest_domain) ==
        length(perm1_codomain) + length(perm2_domain) &&
        isbiperm(perm_dest_codomain, perm_dest_domain) ||
        throw(ArgumentError("Invalid destination bipartitioned permutation"))
    check_contracted_axes(
        isconj1, map(i -> axes(a1, i), perm1_domain),
        isconj2, map(i -> axes(a2, i), perm2_codomain)
    )
    axes_codomain, axes_domain = contract_output_axes(
        perm_dest_codomain, perm_dest_domain,
        isconj1, axes(a1), perm1_codomain, perm1_domain,
        isconj2, axes(a2), perm2_codomain, perm2_domain
    )
    axes(a_dest) == (axes_codomain..., conj.(axes_domain)...) || throw(
        DimensionMismatch("destination axes do not match the axes of the contraction")
    )
    return nothing
end
# Deprecated key, still called downstream.
function check_input(
        ::typeof(contractpermopadd!),
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    return check_input(
        contractpermconjadd!,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain,
        α, β
    )
end

# Deprecated keys, still called downstream. `contract` takes the arguments of `contractperm` and
# `contract!` those of `contractperm!`, which do not have checks of their own. The `contract!`
# check does not compare the destination's axes, only that its permutation is valid, since
# downstream callers pass its inverse.
function check_input(
        ::typeof(contract),
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    check_biperm(a1, perm1_codomain, perm1_domain)
    check_biperm(a2, perm2_codomain, perm2_domain)
    length(perm1_domain) == length(perm2_codomain) || throw(
        ArgumentError(
            "Number of contracted axes do not match: `a1` has $(length(perm1_domain)), `a2` has $(length(perm2_codomain))"
        )
    )
    for (i, j) in zip(perm1_domain, perm2_codomain)
        ax1 = axes(a1, i)
        ax2 = axes(a2, j)
        dual(ax1) == ax2 || throw(
            ArgumentError(
                "Contracted axes do not match: `axes(a1, $i) = $ax1` and `axes(a2, $j) = $ax2`"
            )
        )
    end
    return nothing
end
function check_input(
        ::typeof(contract!),
        a_dest, perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    check_input(
        contract,
        a1,
        perm1_codomain,
        perm1_domain,
        a2,
        perm2_codomain,
        perm2_domain
    )
    check_biperm(a_dest, perm_dest_codomain, perm_dest_domain)
    return nothing
end

"""
    output_axes(f, args...) -> (axes_codomain, axes_domain)

The codomain and domain axes of the result of `f` called with `args`.
"""
function output_axes end

function output_axes(
        ::typeof(contractpermconjalign),
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain
    )
    return contract_output_axes(
        perm_dest_codomain, perm_dest_domain,
        isconj1, axes(a1), perm1_codomain, perm1_domain,
        isconj2, axes(a2), perm2_codomain, perm2_domain
    )
end
# Kept out of line and given only the axes, so it compiles per axis type rather than per pair of
# operands.
@noinline function contract_output_axes(
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, axes1::Tuple, perm1_codomain, perm1_domain,
        isconj2::Bool, axes2::Tuple, perm2_codomain, perm2_domain
    )
    axes1 = isconj1 ? map(conj, axes1) : axes1
    axes2 = isconj2 ? map(conj, axes2) : axes2
    axes_codomain = map(i -> axes1[i], perm1_codomain)
    axes_domain = map(i -> axes2[i], perm2_domain)
    axes_uncontracted = (axes_codomain..., axes_domain...)
    axes_codomain_dest, axes_domain_dest = bipartition(
        axes_uncontracted, perm_dest_codomain, perm_dest_domain
    )
    # `similar_map` takes the domain axes un-dualized.
    return axes_codomain_dest, conj.(axes_domain_dest)
end
# Deprecated keys, forwarding to `contractpermconjalign`. Remove in the next breaking release.
function output_axes(
        ::typeof(contractpermopalign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    return output_axes(
        contractpermconjalign,
        perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain
    )
end
function output_axes(
        ::typeof(contractpermalign),
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    return output_axes(
        contractpermconjalign,
        perm_dest_codomain, perm_dest_domain,
        false, a1, perm1_codomain, perm1_domain,
        false, a2, perm2_codomain, perm2_domain
    )
end

# TODO: Use `ArrayLayouts`-like `MulAdd` object,
# i.e. `ContractAdd`?
function allocate_output(
        ::typeof(contractpermopscalealign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α; allocator = DefaultAllocator()
    )
    axes_codomain_dest, axes_domain_dest = contract_output_axes(
        perm_dest_codomain, perm_dest_domain,
        isopconj(op1), axes(a1), perm1_codomain, perm1_domain,
        isopconj(op2), axes(a2), perm2_codomain, perm2_domain
    )
    T = Base.promote_op(*, typeof(α), Base.promote_op(matprod, eltype(a1), eltype(a2)))
    return zero!(similar_map(allocator, a1, T, axes_codomain_dest, axes_domain_dest))
end

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
function allocate_output(
        ::typeof(contractpermconjscalealign),
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α; kwargs...
    )
    return allocate_output(
        contractpermopscalealign,
        perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α; kwargs...
    )
end
# Deprecated keys, forwarding toward `contractpermopscalealign`. Remove in the next breaking release.
function allocate_output(
        ::typeof(contractpermopalign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain; kwargs...
    )
    return allocate_output(
        contractpermconjscalealign,
        perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain,
        true; kwargs...
    )
end
function allocate_output(
        ::typeof(contractpermalign),
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain; kwargs...
    )
    return allocate_output(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        identity, a1, perm1_codomain, perm1_domain,
        identity, a2, perm2_codomain, perm2_domain; kwargs...
    )
end

# Deprecated keys, still overloaded and called downstream. Use `contractpermalign`, whose
# arguments these take. `contractpermalign` still calls `allocate_output(contract, ...)` so that
# downstream overloads of the old key are reached.
output_axes(::typeof(contract), args...) = output_axes(contractpermalign, args...)
function allocate_output(::typeof(contract), args...; kwargs...)
    return allocate_output(contractpermalign, args...; kwargs...)
end

# The product of two matrices. A lazily transposed right factor is allocated like its parent,
# which is passed on so that an allocator for the parent's type can serve it.
function allocate_output(
        ::typeof(*), m1::AbstractMatrix, m2::AbstractMatrix; allocator = DefaultAllocator()
    )
    T = Base.promote_op(matprod, eltype(m1), eltype(m2))
    prototype = m2 isa Union{Adjoint, Transpose} ? parent(m2) : m2
    return similar_map(allocator, prototype, T, (axes(m1, 1),), (axes(m2, 2),))
end
