# The `conj` forms take `isconj::Bool` where the `op` forms take `op`, with
# `op = isconj ? conj : identity`. Most implementations live on the `conj` forms, with the `op`
# forms forwarding to them. The forms below are the exceptions: downstream packages overload
# their `op` names, so the implementations stay there and these forward to them. In the next
# breaking release the implementations move here and the `op` forms forward instead.

conjop(isconj::Bool) = isconj ? conj : identity
function isopconj(op)
    op === conj && return true
    op === identity && return false
    return throw(ArgumentError("`op` must be `identity` or `conj`, got `$op`"))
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

function is_output_view(
        ::typeof(matricizeconj), isconj::Bool, a, perm_codomain, perm_domain
    )
    return is_output_view(matricizeop, conjop(isconj), a, perm_codomain, perm_domain)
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
