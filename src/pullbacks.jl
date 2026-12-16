# Reverse-mode pullbacks of `contractpermopadd!` and `bipermutedimsopadd!`, independent of any AD
# package, written with TensorAlgebra's own operations so they apply to any array type that
# implements them. The formulas follow TensorOperations.jl's `tensorcontract_pullback!` and
# `tensoradd_pullback!`. Each takes the cotangent `Δa_dest` of the output and the original value of
# `a_dest` (before the call overwrote it), accumulates into the cotangents of the array inputs,
# overwrites `Δa_dest` with the cotangent of the original `a_dest`, and returns the cotangents of
# `α` and `β` (`nothing` for integers and `Bool`s, which are not differentiable).

function scalar_cotangent(x::Number, Δx::Number)
    return x isa Real ? oftype(x, real(Δx)) : oftype(x, Δx)
end

function contractpermopadd_pullback!(
        Δa_dest, Δa1, Δa2,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    isconj1 = isopconj(op1)
    isconj2 = isopconj(op2)
    # The axes of `Δa_dest` ordered as the uncontracted axes of `a1` followed by those of `a2`.
    Δperm_codomain, Δperm_domain = bipartition(
        TupleTools.invperm((perm_dest_codomain..., perm_dest_domain...)),
        Val(length(perm1_codomain))
    )
    invperm1_codomain, invperm1_domain = bipartition(
        TupleTools.invperm((perm1_codomain..., perm1_domain...)),
        Val(length(perm1_codomain))
    )
    contractpermopadd_cotangent!(
        Δa1, invperm1_codomain, invperm1_domain,
        conjop(isconj1), Δa_dest, Δperm_codomain, Δperm_domain,
        conjop(isconj1 == isconj2), a2, perm2_domain, perm2_codomain,
        isconj1 ? α : conj(α)
    )
    invperm2_codomain, invperm2_domain = bipartition(
        TupleTools.invperm((perm2_codomain..., perm2_domain...)),
        Val(length(perm2_codomain))
    )
    contractpermopadd_cotangent!(
        Δa2, invperm2_codomain, invperm2_domain,
        conjop(isconj1 == isconj2), a1, perm1_domain, perm1_codomain,
        conjop(isconj2), Δa_dest, Δperm_codomain, Δperm_domain,
        isconj2 ? α : conj(α)
    )
    Δα = if α isa Union{Integer, Complex{<:Integer}}
        nothing
    else
        a_dest_α = contractpermopalign(
            perm_dest_codomain, perm_dest_domain,
            op1, a1, perm1_codomain, perm1_domain,
            op2, a2, perm2_codomain, perm2_domain
        )
        scalar_cotangent(α, LinearAlgebra.dot(a_dest_α, Δa_dest))
    end
    Δβ = if β isa Union{Integer, Complex{<:Integer}}
        nothing
    else
        scalar_cotangent(β, LinearAlgebra.dot(a_dest, Δa_dest))
    end
    scale!(Δa_dest, conj(β))
    return Δa_dest, Δa1, Δa2, Δα, Δβ
end

# `Δa += α * op1.(a1) * op2.(a2)`, keeping only the real part when `Δa` is real but the
# contraction is complex, as for a real input of a complex contraction.
function contractpermopadd_cotangent!(
        Δa, perm_codomain, perm_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    if eltype(Δa) <: Real && !(promote_type(eltype(a1), eltype(a2), typeof(α)) <: Real)
        Δa_complex = contractpermopscalealign(
            perm_codomain, perm_domain,
            op1, a1, perm1_codomain, perm1_domain,
            op2, a2, perm2_codomain, perm2_domain,
            α
        )
        Δa .+= real.(Δa_complex)
    else
        contractpermopadd!(
            Δa, perm_codomain, perm_domain,
            op1, a1, perm1_codomain, perm1_domain,
            op2, a2, perm2_codomain, perm2_domain,
            α, true
        )
    end
    return Δa
end

function bipermutedimsopadd_pullback!(
        Δdest, Δsrc, dest, op, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    isconj = isopconj(op)
    invperm_codomain, invperm_domain = bipartition(
        TupleTools.invperm((perm_codomain..., perm_domain...)),
        Val(length(perm_codomain))
    )
    α′ = isconj ? α : conj(α)
    if eltype(Δsrc) <: Real && !(promote_type(eltype(Δdest), typeof(α)) <: Real)
        Δsrc_complex =
            bipermutedimsopscale(op, Δdest, invperm_codomain, invperm_domain, α′)
        Δsrc .+= real.(Δsrc_complex)
    else
        bipermutedimsopadd!(Δsrc, op, Δdest, invperm_codomain, invperm_domain, α′, true)
    end
    Δα = if α isa Union{Integer, Complex{<:Integer}}
        nothing
    else
        dest_α = bipermutedimsop(op, src, perm_codomain, perm_domain)
        scalar_cotangent(α, LinearAlgebra.dot(dest_α, Δdest))
    end
    Δβ = if β isa Union{Integer, Complex{<:Integer}}
        nothing
    else
        scalar_cotangent(β, LinearAlgebra.dot(dest, Δdest))
    end
    scale!(Δdest, conj(β))
    return Δdest, Δsrc, Δα, Δβ
end
