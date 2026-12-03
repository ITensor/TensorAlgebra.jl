# The `conj` forms take `isconj::Bool` where the `op` forms take `op`, with
# `op = isconj ? conj : identity`. For now each forwards to its `op` form, where the
# implementations and downstream overloads live. In the next breaking release the
# implementations move here and the `op` forms forward to these.

conjop(isconj::Bool) = isconj ? conj : identity
function isopconj(op)
    op === conj && return true
    op === identity && return false
    return throw(ArgumentError("`op` must be `identity` or `conj`, got `$op`"))
end

# ---------------------------------------------------------------------------- #
# Permute
# ---------------------------------------------------------------------------- #

"""
    permutedimsconj(isconj::Bool, src, perm) -> dest
    permutedimsconj(isconj::Bool, src, perm_codomain, perm_domain) -> dest

[`permutedimsop`](@ref) with `op = isconj ? conj : identity`.
"""
permutedimsconj(isconj::Bool, src, perm) = permutedimsop(conjop(isconj), src, perm)
function permutedimsconj(isconj::Bool, src, perm_codomain, perm_domain)
    return permutedimsop(conjop(isconj), src, perm_codomain, perm_domain)
end

"""
    permutedimsconj!(dest, isconj::Bool, src, perm) -> dest
    permutedimsconj!(dest, isconj::Bool, src, perm_codomain, perm_domain) -> dest

[`permutedimsop!`](@ref) with `op = isconj ? conj : identity`.
"""
function permutedimsconj!(dest, isconj::Bool, src, perm)
    return permutedimsop!(dest, conjop(isconj), src, perm)
end
function permutedimsconj!(dest, isconj::Bool, src, perm_codomain, perm_domain)
    return permutedimsop!(dest, conjop(isconj), src, perm_codomain, perm_domain)
end

"""
    permutedimsconjadd!(dest, isconj::Bool, src, perm, α, β) -> dest
    permutedimsconjadd!(dest, isconj::Bool, src, perm_codomain, perm_domain, α, β) -> dest

[`permutedimsopadd!`](@ref) with `op = isconj ? conj : identity`.
"""
function permutedimsconjadd!(dest, isconj::Bool, src, perm, α::Number, β::Number)
    return permutedimsopadd!(dest, conjop(isconj), src, perm, α, β)
end
function permutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return permutedimsopadd!(dest, conjop(isconj), src, perm_codomain, perm_domain, α, β)
end

"""
    bipermutedimsconj(isconj::Bool, a, perm_codomain, perm_domain) -> dest

[`bipermutedimsop`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconj(isconj::Bool, a, perm_codomain, perm_domain)
    return bipermutedimsop(conjop(isconj), a, perm_codomain, perm_domain)
end

"""
    bipermutedimsconj!(dest, isconj::Bool, a, perm_codomain, perm_domain) -> dest

[`bipermutedimsop!`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconj!(dest, isconj::Bool, a, perm_codomain, perm_domain)
    return bipermutedimsop!(dest, conjop(isconj), a, perm_codomain, perm_domain)
end

"""
    bipermutedimsconjscale(isconj::Bool, a, perm_codomain, perm_domain, α) -> dest

[`bipermutedimsopscale`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjscale(isconj::Bool, a, perm_codomain, perm_domain, α::Number)
    return bipermutedimsopscale(conjop(isconj), a, perm_codomain, perm_domain, α)
end

"""
    bipermutedimsconjscale!(dest, isconj::Bool, a, perm_codomain, perm_domain, α) -> dest

[`bipermutedimsopscale!`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjscale!(
        dest, isconj::Bool, a, perm_codomain, perm_domain, α::Number
    )
    return bipermutedimsopscale!(dest, conjop(isconj), a, perm_codomain, perm_domain, α)
end

"""
    bipermutedimsconjadd(b, isconj::Bool, a, perm_codomain, perm_domain, α, β) -> dest

[`bipermutedimsopadd`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjadd(
        b, isconj::Bool, a, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsopadd(b, conjop(isconj), a, perm_codomain, perm_domain, α, β)
end

"""
    bipermutedimsconjadd!(dest, isconj::Bool, src, perm_codomain, perm_domain, α, β) -> dest

[`bipermutedimsopadd!`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsopadd!(dest, conjop(isconj), src, perm_codomain, perm_domain, α, β)
end

function allocate_output(
        ::typeof(bipermutedimsconjscale), isconj::Bool, src, perm_codomain, perm_domain, α
    )
    return allocate_output(
        bipermutedimsopscale, conjop(isconj), src, perm_codomain, perm_domain, α
    )
end
function allocate_output(
        ::typeof(bipermutedimsconjadd), b, isconj::Bool, a, perm_codomain, perm_domain, α, β
    )
    return allocate_output(
        bipermutedimsopadd, b, conjop(isconj), a, perm_codomain, perm_domain, α, β
    )
end
function check_input(
        ::typeof(bipermutedimsconjadd!), dest, isconj::Bool, src, perm_codomain, perm_domain
    )
    return check_input(
        bipermutedimsopadd!, dest, conjop(isconj), src, perm_codomain, perm_domain
    )
end

# ---------------------------------------------------------------------------- #
# Matricize
# ---------------------------------------------------------------------------- #

"""
    matricizeconj(isconj::Bool, a, perm_codomain, perm_domain) -> m
    matricizeconj(isconj::Bool, a, ndims_codomain::Val) -> m

[`matricizeop`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconj(isconj::Bool, a, perm_codomain, perm_domain)
    return matricizeop(conjop(isconj), a, perm_codomain, perm_domain)
end
function matricizeconj(isconj::Bool, a, ndims_codomain::Val)
    return matricizeop(conjop(isconj), a, ndims_codomain)
end

"""
    matricizeconj!(dest, isconj::Bool, a, perm_codomain, perm_domain) -> dest

[`matricizeop!`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconj!(dest, isconj::Bool, a, perm_codomain, perm_domain)
    return matricizeop!(dest, conjop(isconj), a, perm_codomain, perm_domain)
end

"""
    matricizeconjcopy(isconj::Bool, a, perm_codomain, perm_domain) -> m

[`matricizeopcopy`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconjcopy(isconj::Bool, a, perm_codomain, perm_domain)
    return matricizeopcopy(conjop(isconj), a, perm_codomain, perm_domain)
end

"""
    matricizeconjview(isconj::Bool, a, perm_codomain, perm_domain) -> m

[`matricizeopview`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconjview(isconj::Bool, a, perm_codomain, perm_domain)
    return matricizeopview(conjop(isconj), a, perm_codomain, perm_domain)
end

function allocate_output(
        ::typeof(matricizeconj), isconj::Bool, a, perm_codomain, perm_domain
    )
    return allocate_output(matricizeop, conjop(isconj), a, perm_codomain, perm_domain)
end
function is_output_view(
        ::typeof(matricizeconj), isconj::Bool, a, perm_codomain, perm_domain
    )
    return is_output_view(matricizeop, conjop(isconj), a, perm_codomain, perm_domain)
end

# ---------------------------------------------------------------------------- #
# Contract
# ---------------------------------------------------------------------------- #

"""
    contractconj(isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2; alg = nothing)
        -> a_dest, labels_dest

[`contractop`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconj(isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2; kwargs...)
    return contractop(conjop(isconj1), a1, labels1, conjop(isconj2), a2, labels2; kwargs...)
end

"""
    contractconjalign(labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2;
                      alg = nothing) -> a_dest

[`contractopalign`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconjalign(
        labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2; kwargs...
    )
    return contractopalign(
        labels_dest, conjop(isconj1), a1, labels1, conjop(isconj2), a2, labels2; kwargs...
    )
end

"""
    contractconj!(a_dest, labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2;
                  alg = nothing) -> a_dest

[`contractop!`](@ref) with `op1 = isconj1 ? conj : identity` and
`op2 = isconj2 ? conj : identity`.
"""
function contractconj!(
        a_dest, labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2;
        kwargs...
    )
    return contractop!(
        a_dest, labels_dest, conjop(isconj1), a1, labels1, conjop(isconj2), a2, labels2;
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
        a_dest, labels_dest, isconj1::Bool, a1, labels1, isconj2::Bool, a2, labels2,
        α::Number, β::Number; kwargs...
    )
    return contractopadd!(
        a_dest, labels_dest, conjop(isconj1), a1, labels1, conjop(isconj2), a2, labels2,
        α, β; kwargs...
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
    return contractpermop(
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain;
        kwargs...
    )
end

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
    return contractpermopalign(
        perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain;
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
    return contractpermopscalealign(
        perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α; kwargs...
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
    return contractpermop!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain;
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
    return contractpermopscale!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α; kwargs...
    )
end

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
        α::Number, β::Number
    )
    return contractpermopadd!(
        algorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α, β
    )
end

function check_input(
        ::typeof(contractpermconjadd!),
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    return check_input(
        contractpermopadd!,
        a_dest, perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α, β
    )
end
function output_axes(
        ::typeof(contractpermconjalign),
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain
    )
    return output_axes(
        contractpermopalign,
        perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain
    )
end
function allocate_output(
        ::typeof(contractpermconjscalealign),
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α
    )
    return allocate_output(
        contractpermopscalealign,
        perm_dest_codomain, perm_dest_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α
    )
end
