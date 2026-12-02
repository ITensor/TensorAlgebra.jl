function check_biperm(a, perm_codomain, perm_domain)
    ndims(a) == length(perm_codomain) + length(perm_domain) ||
        throw(ArgumentError("Invalid bipartitioned permutation"))
    isbiperm(perm_codomain, perm_domain) ||
        throw(ArgumentError("Invalid bipartitioned permutation"))
    return nothing
end

function check_input(
        ::typeof(contractpermopalign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    check_biperm(a1, perm1_codomain, perm1_domain)
    check_biperm(a2, perm2_codomain, perm2_domain)
    length(perm_dest_codomain) + length(perm_dest_domain) ==
        length(perm1_codomain) + length(perm2_domain) &&
        isbiperm(perm_dest_codomain, perm_dest_domain) ||
        throw(ArgumentError("Invalid destination bipartitioned permutation"))
    # Each pair of contracted axes must be dual to each other.
    length(perm1_domain) == length(perm2_codomain) || throw(
        ArgumentError(
            "Number of contracted axes do not match: `a1` has $(length(perm1_domain)), `a2` has $(length(perm2_codomain))"
        )
    )
    for (i, j) in zip(perm1_domain, perm2_codomain)
        ax1 = op1(axes(a1, i))
        ax2 = op2(axes(a2, j))
        dual(ax1) == ax2 || throw(
            ArgumentError(
                "Contracted axes do not match: `$op1(axes(a1, $i)) = $ax1` and `$op2(axes(a2, $j)) = $ax2`"
            )
        )
    end
    return nothing
end
function check_input(
        ::typeof(contractpermalign),
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    return check_input(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        identity, a1, perm1_codomain, perm1_domain,
        identity, a2, perm2_codomain, perm2_domain
    )
end

function check_input(
        ::typeof(contractpermopadd!),
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    check_input(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    axes_codomain, axes_domain = output_axes(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    axes(a_dest) == (axes_codomain..., conj.(axes_domain)...) || throw(
        DimensionMismatch("destination axes do not match the axes of the contraction")
    )
    if eltype(a_dest) <: Real
        α isa Real && β isa Real && eltype(a1) <: Real && eltype(a2) <: Real || throw(
            ArgumentError("a real destination cannot hold a complex contraction")
        )
    end
    return nothing
end

# Deprecated keys, still called downstream. `contract` takes the arguments of `contractperm` and
# `contract!` those of `contractperm!`, which do not have checks of their own. The `contract!`
# check validates the destination permutation only, since downstream callers pass its inverse.
function check_input(
        ::typeof(contract),
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    n1, n2 = length(perm1_codomain), length(perm2_domain)
    return check_input(
        contractpermopalign,
        ntuple(identity, n1), ntuple(i -> n1 + i, n2),
        identity, a1, perm1_codomain, perm1_domain,
        identity, a2, perm2_codomain, perm2_domain
    )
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
        ::typeof(contractpermopalign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    axes_codomain, _ = bipartition(map(op1, axes(a1)), perm1_codomain, perm1_domain)
    _, axes_domain = bipartition(map(op2, axes(a2)), perm2_codomain, perm2_domain)
    axes_uncontracted = (axes_codomain..., axes_domain...)
    axes_codomain_dest, axes_domain_dest = bipartition(
        axes_uncontracted, perm_dest_codomain, perm_dest_domain
    )
    # `similar_map` takes the domain axes un-dualized.
    return axes_codomain_dest, conj.(axes_domain_dest)
end
function output_axes(
        ::typeof(contractpermalign),
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    return output_axes(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        identity, a1, perm1_codomain, perm1_domain,
        identity, a2, perm2_codomain, perm2_domain
    )
end

# TODO: Use `ArrayLayouts`-like `MulAdd` object,
# i.e. `ContractAdd`?
function allocate_output(
        ::typeof(contractpermopalign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    check_input(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    axes_codomain_dest, axes_domain_dest = output_axes(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain
    )
    T = Base.promote_op(matprod, eltype(a1), eltype(a2))
    return zero!(similar_map(a1, T, axes_codomain_dest, axes_domain_dest))
end
function allocate_output(
        ::typeof(contractpermalign),
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain
    )
    return allocate_output(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        identity, a1, perm1_codomain, perm1_domain,
        identity, a2, perm2_codomain, perm2_domain
    )
end

# Deprecated keys, still overloaded and called downstream. Use `contractpermalign`, whose
# arguments these take. `contractpermalign` still calls `allocate_output(contract, ...)` so that
# downstream overloads of the old key are reached.
output_axes(::typeof(contract), args...) = output_axes(contractpermalign, args...)
allocate_output(::typeof(contract), args...) = allocate_output(contractpermalign, args...)
