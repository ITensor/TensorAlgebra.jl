# Reverse-mode pullbacks of `contractpermopadd!` and `bipermutedimsopadd!`, independent of any AD
# package, written with TensorAlgebra's own operations so they apply to any array type that
# implements them. The formulas follow TensorOperations.jl's `tensorcontract_pullback!` and
# `tensoradd_pullback!`. Each takes the cotangent `Δa_dest` of the output and the original value of
# `a_dest` (before the call overwrote it), accumulates into the cotangents of the array inputs,
# overwrites `Δa_dest` with the cotangent of the original `a_dest`, and returns the cotangents of
# `α` and `β` (`nothing` for integers and `Bool`s, which are not differentiable).

# The cotangent of the coefficient `x` of the term `f()` in a sum whose cotangent is `Δa`. `f` defers
# forming the term until it is known to be needed.
scalar_cotangent(f, x::Union{Integer, Complex{<:Integer}}, Δa) = nothing
function scalar_cotangent(f, x::Number, Δa)
    Δx = LinearAlgebra.dot(f(), Δa)
    return x isa Real ? oftype(x, real(Δx)) : oftype(x, Δx)
end

function contractpermopadd_pullback!(
        Δa_dest, Δa1, Δa2,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    contractpermopadd_pullback_a1!(
        Δa1, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α
    )
    contractpermopadd_pullback_a2!(
        Δa2, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α
    )
    Δα = scalar_cotangent(α, Δa_dest) do
        return contractpermopalign(
            perm_dest_codomain, perm_dest_domain,
            op1, a1, perm1_codomain, perm1_domain,
            op2, a2, perm2_codomain, perm2_domain
        )
    end
    Δβ = scalar_cotangent(Returns(a_dest), β, Δa_dest)
    scale!(Δa_dest, conj(β))
    return Δa_dest, Δa1, Δa2, Δα, Δβ
end

# Accumulate the cotangent of `a1` (respectively `a2`) into `Δa1` (`Δa2`). These are the steps
# a package overloads to change how one operand's cotangent is formed, for example to twist the
# other operand of a fermionic contraction.
function contractpermopadd_pullback_a1!(
        Δa1, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    isconj1 = isopconj(op1)
    # The axes of `Δa_dest` ordered as the uncontracted axes of `a1` followed by those of `a2`.
    Δperm_codomain, Δperm_domain = bipartition(
        TupleTools.invperm((perm_dest_codomain..., perm_dest_domain...)),
        Val(length(perm1_codomain))
    )
    invperm1_codomain, invperm1_domain = bipartition(
        TupleTools.invperm((perm1_codomain..., perm1_domain...)),
        Val(length(perm1_codomain))
    )
    return contractpermopadd_cotangent!(
        Δa1, invperm1_codomain, invperm1_domain,
        conjop(isconj1), Δa_dest, Δperm_codomain, Δperm_domain,
        conjop(isconj1 == isopconj(op2)), a2, perm2_domain, perm2_codomain,
        isconj1 ? α : conj(α)
    )
end
function contractpermopadd_pullback_a2!(
        Δa2, Δa_dest,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    isconj2 = isopconj(op2)
    Δperm_codomain, Δperm_domain = bipartition(
        TupleTools.invperm((perm_dest_codomain..., perm_dest_domain...)),
        Val(length(perm1_codomain))
    )
    invperm2_codomain, invperm2_domain = bipartition(
        TupleTools.invperm((perm2_codomain..., perm2_domain...)),
        Val(length(perm2_codomain))
    )
    return contractpermopadd_cotangent!(
        Δa2, invperm2_codomain, invperm2_domain,
        conjop(isopconj(op1) == isconj2), a1, perm1_domain, perm1_codomain,
        conjop(isconj2), Δa_dest, Δperm_codomain, Δperm_domain,
        isconj2 ? α : conj(α)
    )
end

# Whether the cotangent `Δa` spans a restricted space that can't hold a general result of the
# operation accumulated into it, such as a `Diagonal`. The pullbacks then form the full result and
# project it onto `Δa` with `projectto!`. Packages overload it for their restricted array types.
isrestrictedcotangent(Δa) = false

# `Δa += α * op1.(a1) * op2.(a2)`. A real `Δa` of a complex contraction takes the real part.
function contractpermopadd_cotangent!(
        Δa, perm_codomain, perm_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number
    )
    T = promote_type(typeof(α), eltype(a1), eltype(a2))
    if !(eltype(Δa) <: Real && T <: Complex || isrestrictedcotangent(Δa))
        return contractpermopadd!(
            Δa, perm_codomain, perm_domain,
            op1, a1, perm1_codomain, perm1_domain,
            op2, a2, perm2_codomain, perm2_domain,
            α, true
        )
    end
    Δa_full = allocate_output(
        contractpermopscalealign,
        perm_codomain, perm_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α
    )
    contractpermopscale!(
        Δa_full, perm_codomain, perm_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α
    )
    Δa_full′ = eltype(Δa) <: Real ? real(Δa_full) : Δa_full
    add!(Δa, projectto!(similar(Δa), Δa_full′))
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
    T = promote_type(typeof(α′), eltype(Δdest))
    if !(eltype(Δsrc) <: Real && T <: Complex || isrestrictedcotangent(Δsrc))
        bipermutedimsopadd!(Δsrc, op, Δdest, invperm_codomain, invperm_domain, α′, true)
    else
        Δsrc_full = allocate_output(
            bipermutedimsconjscale, isconj, Δdest, invperm_codomain, invperm_domain, α′
        )
        bipermutedimsopscale!(Δsrc_full, op, Δdest, invperm_codomain, invperm_domain, α′)
        Δsrc_full′ = eltype(Δsrc) <: Real ? real(Δsrc_full) : Δsrc_full
        add!(Δsrc, projectto!(similar(Δsrc), Δsrc_full′))
    end
    Δα = scalar_cotangent(α, Δdest) do
        return bipermutedimsop(op, src, perm_codomain, perm_domain)
    end
    Δβ = scalar_cotangent(Returns(dest), β, Δdest)
    scale!(Δdest, conj(β))
    return Δdest, Δsrc, Δα, Δβ
end
