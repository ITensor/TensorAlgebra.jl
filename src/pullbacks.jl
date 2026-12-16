# Reverse-mode pullbacks of `contractpermconjadd!` and `bipermutedimsconjadd!`, independent of any
# AD package, written with TensorAlgebra's own operations so they apply to any array type that
# implements them. The formulas follow TensorOperations.jl's `tensorcontract_pullback!` and
# `tensoradd_pullback!`.

# The cotangent of the coefficient `x` of the term `f()` in a sum whose cotangent is `Δa`. `f` defers
# forming the term until it is known to be needed.
scalar_cotangent(f, x::Union{Integer, Complex{<:Integer}}, Δa) = nothing
function scalar_cotangent(f, x::Number, Δa)
    Δx = LinearAlgebra.dot(f(), Δa)
    return x isa Real ? oftype(x, real(Δx)) : oftype(x, Δx)
end

"""
    contractpermconjadd_pullback!(Δa_dest, Δa1, Δa2,
                                  a_dest, perm_dest_codomain, perm_dest_domain,
                                  isconj1::Bool, a1, perm1_codomain, perm1_domain,
                                  isconj2::Bool, a2, perm2_codomain, perm2_domain,
                                  α, β; alg = nothing) -> Δa_dest, Δa1, Δa2, Δα, Δβ
    contractpermconjadd_pullback!(algorithm::ContractAlgorithm, Δa_dest, Δa1, Δa2,
                                  a_dest, perm_dest_codomain, perm_dest_domain,
                                  isconj1::Bool, a1, perm1_codomain, perm1_domain,
                                  isconj2::Bool, a2, perm2_codomain, perm2_domain,
                                  α, β) -> Δa_dest, Δa1, Δa2, Δα, Δβ

Reverse-mode pullback of [`contractpermconjadd!`](@ref) called with the same arguments,
independent of any automatic differentiation package. `a_dest` is the value of the destination
before the call overwrote it. The contractions forming the cotangents of `a1` and `a2` use the
algorithm of the forward call.

On entry `Δa_dest` holds the cotangent of the output, and it is overwritten with the cotangent of
the original `a_dest`. The cotangents of `a1` and `a2` are accumulated into `Δa1` and `Δa2`. `Δα`
and `Δβ` are the cotangents of `α` and `β`, or `nothing` for an integer or `Bool` coefficient,
which is not differentiable.

Packages overload the second form for array types whose cotangents need more than the generic
contractions, for example to apply fermionic signs.

See also [`bipermutedimsconjadd_pullback!`](@ref).
"""
function contractpermconjadd_pullback!(
        Δa_dest, Δa1, Δa2,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number;
        alg = nothing
    )
    algorithm = select_algorithm(contract!, alg, (a_dest, a1, a2))
    return contractpermconjadd_pullback!(
        algorithm, Δa_dest, Δa1, Δa2,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α, β
    )
end
function contractpermconjadd_pullback!(
        algorithm::ContractAlgorithm, Δa_dest, Δa1, Δa2,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    contractpermconjadd_pullback_a1!(
        algorithm, Δa1, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α
    )
    contractpermconjadd_pullback_a2!(
        algorithm, Δa2, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α
    )
    Δα = scalar_cotangent(α, Δa_dest) do
        return contractpermconjalign(
            perm_dest_codomain, perm_dest_domain,
            isconj1, a1, perm1_codomain, perm1_domain,
            isconj2, a2, perm2_codomain, perm2_domain
        )
    end
    Δβ = scalar_cotangent(Returns(a_dest), β, Δa_dest)
    scale!(Δa_dest, conj(β))
    return Δa_dest, Δa1, Δa2, Δα, Δβ
end

# Accumulate the cotangent of `a1` (respectively `a2`) into `Δa1` (`Δa2`).
function contractpermconjadd_pullback_a1!(
        algorithm::ContractAlgorithm, Δa1, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    # The axes of `Δa_dest` ordered as the uncontracted axes of `a1` followed by those of `a2`.
    Δperm_codomain, Δperm_domain = bipartition(
        TupleTools.invperm((perm_dest_codomain..., perm_dest_domain...)),
        Val(length(perm1_codomain))
    )
    invperm1_codomain, invperm1_domain = bipartition(
        TupleTools.invperm((perm1_codomain..., perm1_domain...)),
        Val(length(perm1_codomain))
    )
    return contractpermconjadd_cotangent!(
        algorithm, Δa1, invperm1_codomain, invperm1_domain,
        isconj1, Δa_dest, Δperm_codomain, Δperm_domain,
        isconj1 == isconj2, a2, perm2_domain, perm2_codomain,
        isconj1 ? α : conj(α)
    )
end
function contractpermconjadd_pullback_a2!(
        algorithm::ContractAlgorithm, Δa2, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    Δperm_codomain, Δperm_domain = bipartition(
        TupleTools.invperm((perm_dest_codomain..., perm_dest_domain...)),
        Val(length(perm1_codomain))
    )
    invperm2_codomain, invperm2_domain = bipartition(
        TupleTools.invperm((perm2_codomain..., perm2_domain...)),
        Val(length(perm2_codomain))
    )
    return contractpermconjadd_cotangent!(
        algorithm, Δa2, invperm2_codomain, invperm2_domain,
        isconj1 == isconj2, a1, perm1_domain, perm1_codomain,
        isconj2, Δa_dest, Δperm_codomain, Δperm_domain,
        isconj2 ? α : conj(α)
    )
end

# Whether the cotangent `Δa` spans a restricted space that can't hold a general result of the
# operation accumulated into it, such as a `Diagonal`. The pullbacks then form the full result and
# project it onto `Δa` with `projectto!`.
isrestrictedcotangent(Δa) = false

# `Δa += α * conj?(a1) * conj?(a2)`. A real `Δa` of a complex contraction takes the real part.
function contractpermconjadd_cotangent!(
        algorithm::ContractAlgorithm, Δa, perm_codomain, perm_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    T = promote_type(typeof(α), eltype(a1), eltype(a2))
    if !(eltype(Δa) <: Real && T <: Complex || isrestrictedcotangent(Δa))
        return contractpermconjadd!(
            algorithm, Δa, perm_codomain, perm_domain,
            isconj1, a1, perm1_codomain, perm1_domain,
            isconj2, a2, perm2_codomain, perm2_domain,
            α, true
        )
    end
    Δa_full = allocate_output(
        contractpermopscalealign,
        perm_codomain, perm_domain,
        conjop(isconj1), a1, perm1_codomain, perm1_domain,
        conjop(isconj2), a2, perm2_codomain, perm2_domain,
        α
    )
    contractpermconjadd!(
        algorithm, Δa_full, perm_codomain, perm_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α, false
    )
    Δa_full′ = eltype(Δa) <: Real ? real(Δa_full) : Δa_full
    add!(Δa, projectto!(similar(Δa), Δa_full′))
    return Δa
end

"""
    bipermutedimsconjadd_pullback!(Δdest, Δsrc, dest, isconj::Bool, src,
                                   perm_codomain, perm_domain, α, β) -> Δdest, Δsrc, Δα, Δβ

Reverse-mode pullback of [`bipermutedimsconjadd!`](@ref) called with the same arguments,
independent of any automatic differentiation package. `dest` is the value of the destination
before the call overwrote it.

On entry `Δdest` holds the cotangent of the output, and it is overwritten with the cotangent of
the original `dest`. The cotangent of `src` is accumulated into `Δsrc`. `Δα` and `Δβ` are the
cotangents of `α` and `β`, or `nothing` for an integer or `Bool` coefficient, which is not
differentiable.

See also [`contractpermconjadd_pullback!`](@ref).
"""
function bipermutedimsconjadd_pullback!(
        Δdest, Δsrc, dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    invperm_codomain, invperm_domain = bipartition(
        TupleTools.invperm((perm_codomain..., perm_domain...)),
        Val(length(perm_codomain))
    )
    α′ = isconj ? α : conj(α)
    T = promote_type(typeof(α′), eltype(Δdest))
    if !(eltype(Δsrc) <: Real && T <: Complex || isrestrictedcotangent(Δsrc))
        bipermutedimsconjadd!(
            Δsrc,
            isconj,
            Δdest,
            invperm_codomain,
            invperm_domain,
            α′,
            true
        )
    else
        Δsrc_full = allocate_output(
            bipermutedimsconjscale, isconj, Δdest, invperm_codomain, invperm_domain, α′
        )
        bipermutedimsconjscale!(
            Δsrc_full,
            isconj,
            Δdest,
            invperm_codomain,
            invperm_domain,
            α′
        )
        Δsrc_full′ = eltype(Δsrc) <: Real ? real(Δsrc_full) : Δsrc_full
        add!(Δsrc, projectto!(similar(Δsrc), Δsrc_full′))
    end
    Δα = scalar_cotangent(α, Δdest) do
        return bipermutedimsconj(isconj, src, perm_codomain, perm_domain)
    end
    Δβ = scalar_cotangent(Returns(dest), β, Δdest)
    scale!(Δdest, conj(β))
    return Δdest, Δsrc, Δα, Δβ
end
