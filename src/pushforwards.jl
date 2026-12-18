# Forward-mode pushforwards of `contractpermconjadd!`, `bipermutedimsconjadd!` and `scale!`,
# independent of any AD package, written with TensorAlgebra's own operations so they apply to any
# array type that implements them. As for the pullbacks, the tangents are passed aligned with the
# arguments, with `nothing` for an argument that isn't differentiated.
#
# They apply the operation to the tangents, which is linear in each argument:
# `d(β * C + α * A * B) = β * dC + dβ * C + dα * A * B + α * dA * B + α * A * dB`. The first term
# scales `dC` by `β` and the rest add to it, so `dC` isn't scaled in a separate pass, and they all
# read `C`, so they run before the primal call overwrites it. `add_dβ_term!` returns the
# coefficient of `dC` for the next term.
function add_dβ_term!(Δa_dest, a_dest, Δβ, β)
    isnothing(Δβ) && return β
    scaleadd!(Δa_dest, a_dest, Δβ, β)
    return true
end

"""
    contractpermconjadd_pushforward!(Δargs::Tuple, algorithm::ContractAlgorithm,
                                     a_dest, perm_dest_codomain, perm_dest_domain,
                                     isconj1::Bool, a1, perm1_codomain, perm1_domain,
                                     isconj2::Bool, a2, perm2_codomain, perm2_domain,
                                     α, β) -> Δa_dest

Forward-mode pushforward of [`contractpermconjadd!`](@ref) called with the same algorithm and
arguments, independent of any automatic differentiation package. It reads `a_dest`, so it is
called before the call overwrites it. The tangents are formed by contractions that use
`algorithm`.

`Δargs` holds a tangent for each argument, in the same order, or `nothing` for an argument that
isn't differentiated. The tangent `Δa_dest` of `a_dest` (position 2) is overwritten with the
tangent of the output and returned.

See also [`contractpermconjadd_pullback!`](@ref).
"""
function contractpermconjadd_pushforward!(
        Δargs::NTuple{14, Any}, algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    Δa_dest, Δa1, Δa2, Δα, Δβ = Δargs[2], Δargs[6], Δargs[10], Δargs[13], Δargs[14]
    isnothing(Δa_dest) && return Δa_dest
    β′ = add_dβ_term!(Δa_dest, a_dest, Δβ, β)
    for (x1, x2, γ) in ((Δa1, a2, α), (a1, Δa2, α), (a1, a2, Δα))
        (isnothing(x1) || isnothing(x2) || isnothing(γ)) && continue
        contractpermconjadd!(
            algorithm, Δa_dest, perm_dest_codomain, perm_dest_domain,
            isconj1, x1, perm1_codomain, perm1_domain,
            isconj2, x2, perm2_codomain, perm2_domain, γ, β′
        )
        β′ = true
    end
    β′ === true || scale!(Δa_dest, β)
    return Δa_dest
end

"""
    bipermutedimsconjadd_pushforward!(Δargs::Tuple, dest, isconj::Bool, src,
                                      perm_codomain, perm_domain, α, β) -> Δdest

Forward-mode pushforward of [`bipermutedimsconjadd!`](@ref) called with the same arguments,
independent of any automatic differentiation package. It reads `dest`, so it is called before the
call overwrites it.

`Δargs` holds a tangent for each argument, in the same order, or `nothing` for an argument that
isn't differentiated. The tangent `Δdest` of `dest` (position 1) is overwritten with the tangent of
the output and returned.

See also [`bipermutedimsconjadd_pullback!`](@ref).
"""
function bipermutedimsconjadd_pushforward!(
        Δargs::NTuple{7, Any}, dest, isconj::Bool, src, perm_codomain, perm_domain,
        α::Number, β::Number
    )
    Δdest, Δsrc, Δα, Δβ = Δargs[1], Δargs[3], Δargs[6], Δargs[7]
    isnothing(Δdest) && return Δdest
    # In an in-place update such as `a = β * a + α * a` the two tangents are the same array.
    mightalias(Δsrc, Δdest) && (Δsrc = copy(Δsrc))
    β′ = add_dβ_term!(Δdest, dest, Δβ, β)
    for (x, γ) in ((Δsrc, α), (src, Δα))
        (isnothing(x) || isnothing(γ)) && continue
        bipermutedimsconjadd!(Δdest, isconj, x, perm_codomain, perm_domain, γ, β′)
        β′ = true
    end
    β′ === true || scale!(Δdest, β)
    return Δdest
end

"""
    scale_pushforward!(Δargs::Tuple, a, β) -> Δa

Forward-mode pushforward of [`scale!(a, β)`](@ref scale!), independent of any automatic
differentiation package. It reads `a`, so it is called before the call overwrites it.

`Δargs` holds the tangents of `a` and `β`, or `nothing` for one that isn't differentiated. The
tangent `Δa` of `a` is overwritten with the tangent of the output and returned.

See also [`scale_pullback!`](@ref).
"""
function scale_pushforward!(Δargs::NTuple{2, Any}, a, β::Number)
    Δa, Δβ = Δargs
    isnothing(Δa) && return Δa
    add_dβ_term!(Δa, a, Δβ, β) === true || scale!(Δa, β)
    return Δa
end
