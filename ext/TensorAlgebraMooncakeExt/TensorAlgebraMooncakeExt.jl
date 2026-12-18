module TensorAlgebraMooncakeExt

using Mooncake: Mooncake, @is_primitive, @zero_derivative, CoDual, DefaultCtx, Dual,
    NoPullback, NoRData, NoTangent, arrayify, primal, tangent, tangent_type, zero_dual,
    zero_fcodual
using TensorAlgebra: BiTuple, ConjArray, ConjBroadcasted, ContractAlgorithm, PermutedDims,
    PermutedDimsArray, _compose_op, _unwrap_permconj, allocate_output, bipartition, biperm,
    bipermutedimsconjadd!, bipermutedimsconjadd_pullback!, bipermutedimsopadd!, check_input,
    conjop, contract, contract!, contract_labels, contractpermalign, contractpermconjadd!,
    contractpermconjadd_pullback!, contractpermconjscalealign, contractpermopadd!,
    contractpermopalign, contractpermopscalealign, decode_contraction_labels,
    default_algorithm, dot, encode_contraction_labels, labels_to_biperms, labels_to_perm,
    scalar_cotangent, scale!, scaleadd!, select_algorithm

Mooncake.tangent_type(::Type{<:BiTuple}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:ContractAlgorithm}) = Mooncake.NoTangent

@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contract), Any, Any, Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermalign), Any, Any, Any, Any, Any, Any, Any,
    Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermopalign), Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermopscalealign), Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermconjscalealign), Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{typeof(biperm), Any, Any, Any}
@zero_derivative DefaultCtx Tuple{
    typeof(labels_to_biperms),
    typeof(contract),
    Any,
    Any,
    Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(labels_to_biperms),
    typeof(contract),
    Val,
    Any,
    Any,
    Any,
    Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contract), Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contract!), Any, Any, Any, Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contractpermopadd!), Any, Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contractpermconjadd!), Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{typeof(labels_to_perm), typeof(dot), Val, Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(contract_labels), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(contract_labels), Any, Any, Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(encode_contraction_labels), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(decode_contraction_labels), Any, Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(default_algorithm), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(select_algorithm), Any, Any, Any}

# The `Bool` forms get rules too, since an array type can implement and be reached through either
# form. The rules cover both forward and reverse mode.
for f in (:contractpermopadd!, :contractpermconjadd!)
    @eval @is_primitive DefaultCtx Tuple{
        typeof($f), ContractAlgorithm, Any, Any, Any,
        Any, Any, Any, Any, Any, Any, Any, Any, Number, Number,
    }
end
for f in (:bipermutedimsopadd!, :bipermutedimsconjadd!)
    @eval @is_primitive DefaultCtx Tuple{
        typeof($f), Any, Any, Any, Any, Any, Number, Number,
    }
end

# `_unwrap_permconj` folds lazy conjugates and permutations of an input into its conjugation flag
# and permutation. The rules unwrap the tangent alongside, which every wrapper keeps in the
# `parent` field, so the rules see the parent array.
function unwrap_permconj(op, a, perm_codomain, perm_domain)
    isconj, _, perm = _unwrap_permconj(op, primal(a), (perm_codomain..., perm_domain...))
    return isconj,
        unwrap_parent(a),
        bipartition(perm, Val(length(perm_codomain)))...
end
unwrap_parent(a::CoDual) = a
unwrap_parent(a::Dual) = a
for W in (:ConjArray, :PermutedDimsArray, :PermutedDims, :(Base.PermutedDimsArray))
    @eval function unwrap_parent(a::CoDual{<:$W})
        return unwrap_parent(CoDual(parent(primal(a)), tangent(a).data.parent))
    end
    @eval function unwrap_parent(a::Dual{<:$W})
        return unwrap_parent(Dual(parent(primal(a)), tangent(a).fields.parent))
    end
end

# `arrayify` gives the tangent or cotangent of an array in the array's own type. A package whose
# array type is its own tangent type opts into these rules by defining `arrayify` for it. An array
# whose elements aren't differentiable, such as an integer array, has none.
for D in (:CoDual, :Dual)
    @eval function tangent_array(a::$D)
        tangent_type(eltype(primal(a))) == NoTangent && return nothing
        return last(arrayify(a))
    end
end

function Mooncake.rrule!!(
        f::CoDual{typeof(contractpermopadd!)}, args::Vararg{CoDual, 14}
    )
    algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β = map(primal, args)
    isconj1, a1′, perm1_codomain′, perm1_domain′ =
        unwrap_permconj(op1, args[6], perm1_codomain, perm1_domain)
    isconj2, a2′, perm2_codomain′, perm2_domain′ =
        unwrap_permconj(op2, args[10], perm2_codomain, perm2_domain)
    Δa_dest = tangent_array(args[2])
    Δa1 = tangent_array(a1′)
    Δa2 = tangent_array(a2′)
    a_dest_copy = copy(a_dest)
    contractpermopadd!(
        algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β
    )
    function contractpermopadd!_pullback(Δ::NoRData)
        copy!(a_dest, a_dest_copy)
        isnothing(Δa_dest) && return NoPullback(f, args...)(Δ)
        _, _, _, Δα, Δβ = contractpermconjadd_pullback!(
            algorithm, Δa_dest, Δa1, Δa2, a_dest, perm_dest_codomain, perm_dest_domain,
            isconj1, primal(a1′), perm1_codomain′, perm1_domain′,
            isconj2, primal(a2′), perm2_codomain′, perm2_domain′, α, β
        )
        return (
            ntuple(Returns(NoRData()), 13)...,
            something(Δα, NoRData()), something(Δβ, NoRData()),
        )
    end
    return args[2], contractpermopadd!_pullback
end

function Mooncake.rrule!!(f::CoDual{typeof(bipermutedimsopadd!)}, args::Vararg{CoDual, 7})
    dest, op, src, perm_codomain, perm_domain, α, β = map(primal, args)
    isconj, src′, perm_codomain′, perm_domain′ =
        unwrap_permconj(op, args[3], perm_codomain, perm_domain)
    Δdest = tangent_array(args[1])
    Δsrc = tangent_array(src′)
    dest_copy = copy(dest)
    bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β)
    function bipermutedimsopadd!_pullback(Δ::NoRData)
        copy!(dest, dest_copy)
        isnothing(Δdest) && return NoPullback(f, args...)(Δ)
        _, _, Δα, Δβ = bipermutedimsconjadd_pullback!(
            Δdest, Δsrc, dest, isconj, primal(src′), perm_codomain′, perm_domain′, α, β
        )
        return (
            ntuple(Returns(NoRData()), 6)...,
            something(Δα, NoRData()), something(Δβ, NoRData()),
        )
    end
    return args[1], bipermutedimsopadd!_pullback
end
function Mooncake.rrule!!(
        f::CoDual{typeof(bipermutedimsopadd!)}, dest::CoDual, op::CoDual,
        src::CoDual{<:ConjBroadcasted}, args::Vararg{CoDual, 4}
    )
    return Mooncake.rrule!!(
        f, dest, zero_fcodual(_compose_op(primal(op), conj)),
        CoDual(parent(primal(src)), tangent(src).data.parent), args...
    )
end

# The forward rules apply the operation to the tangents, which is linear in each argument:
# `d(β * C + α * A * B) = β * dC + dβ * C + dα * A * B + α * dA * B + α * A * dB`. The first term
# scales `dC` by `β` and the rest add to it, so `dC` isn't scaled in a separate pass, and they all
# read `C` before the primal call overwrites it. `add_dβ_term!` returns the coefficient of `dC`
# for the next term.
function add_dβ_term!(da_dest, a_dest, dβ, β)
    dβ isa NoTangent && return β
    scaleadd!(da_dest, a_dest, dβ, β)
    return true
end

function Mooncake.frule!!(::Dual{typeof(contractpermopadd!)}, args::Vararg{Dual, 14})
    algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β = map(primal, args)
    da_dest = tangent_array(args[2])
    if !isnothing(da_dest)
        isconj1, a1′, perm1_codomain′, perm1_domain′ =
            unwrap_permconj(op1, args[6], perm1_codomain, perm1_domain)
        isconj2, a2′, perm2_codomain′, perm2_domain′ =
            unwrap_permconj(op2, args[10], perm2_codomain, perm2_domain)
        da1 = tangent_array(a1′)
        da2 = tangent_array(a2′)
        dα = tangent(args[13])
        β′ = add_dβ_term!(da_dest, a_dest, tangent(args[14]), β)
        for (x1, x2, γ) in (
                (da1, primal(a2′), α), (primal(a1′), da2, α), (primal(a1′), primal(a2′), dα),
            )
            (isnothing(x1) || isnothing(x2) || γ isa NoTangent) && continue
            contractpermconjadd!(
                algorithm, da_dest, perm_dest_codomain, perm_dest_domain,
                isconj1, x1, perm1_codomain′, perm1_domain′,
                isconj2, x2, perm2_codomain′, perm2_domain′, γ, β′
            )
            β′ = true
        end
        β′ === true || scale!(da_dest, β)
    end
    contractpermopadd!(
        algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β
    )
    return args[2]
end

function Mooncake.frule!!(::Dual{typeof(bipermutedimsopadd!)}, args::Vararg{Dual, 7})
    dest, op, src, perm_codomain, perm_domain, α, β = map(primal, args)
    ddest = tangent_array(args[1])
    if !isnothing(ddest)
        isconj, src′, perm_codomain′, perm_domain′ =
            unwrap_permconj(op, args[3], perm_codomain, perm_domain)
        dsrc = tangent_array(src′)
        # In an in-place update such as `a = β * a + α * a` the two tangents are the same array.
        dsrc === ddest && (dsrc = copy(dsrc))
        dα = tangent(args[6])
        β′ = add_dβ_term!(ddest, dest, tangent(args[7]), β)
        for (x, γ) in ((dsrc, α), (primal(src′), dα))
            (isnothing(x) || γ isa NoTangent) && continue
            bipermutedimsconjadd!(ddest, isconj, x, perm_codomain′, perm_domain′, γ, β′)
            β′ = true
        end
        β′ === true || scale!(ddest, β)
    end
    bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β)
    return args[1]
end
function Mooncake.frule!!(
        f::Dual{typeof(bipermutedimsopadd!)}, dest::Dual, op::Dual,
        src::Dual{<:ConjBroadcasted}, args::Vararg{Dual, 4}
    )
    return Mooncake.frule!!(
        f, dest, zero_dual(_compose_op(primal(op), conj)),
        Dual(parent(primal(src)), tangent(src).fields.parent), args...
    )
end

# `scale!` is the one in-place kernel without a source. It is declared for dense arrays, whose
# tangents `arrayify` can always reach. Other array types opt in by declaring it themselves.
@is_primitive DefaultCtx Tuple{typeof(scale!), DenseArray, Number}
function Mooncake.rrule!!(f::CoDual{typeof(scale!)}, a_da::CoDual, β_dβ::CoDual{<:Number})
    a, β = primal(a_da), primal(β_dβ)
    da = tangent_array(a_da)
    a_copy = copy(a)
    scale!(a, β)
    function scale!_pullback(Δ::NoRData)
        copy!(a, a_copy)
        isnothing(da) && return NoPullback(f, a_da, β_dβ)(Δ)
        Δβ = scalar_cotangent(Returns(a), β, da)
        scale!(da, conj(β))
        return NoRData(), NoRData(), something(Δβ, NoRData())
    end
    return a_da, scale!_pullback
end
function Mooncake.frule!!(::Dual{typeof(scale!)}, a_da::Dual, β_dβ::Dual{<:Number})
    a, β = primal(a_da), primal(β_dβ)
    da = tangent_array(a_da)
    if !isnothing(da)
        add_dβ_term!(da, a, tangent(β_dβ), β) === true || scale!(da, β)
    end
    scale!(a, β)
    return a_da
end

# The `Bool` forms forward to the rules of the `op` forms, whose arguments line up one to one.
function Mooncake.rrule!!(::CoDual{typeof(contractpermconjadd!)}, args::Vararg{CoDual, 14})
    isconj1, isconj2 = primal(args[5]), primal(args[9])
    return Mooncake.rrule!!(
        zero_fcodual(contractpermopadd!), args[1:4]...,
        zero_fcodual(conjop(isconj1)), args[6:8]...,
        zero_fcodual(conjop(isconj2)), args[10:14]...
    )
end
function Mooncake.rrule!!(::CoDual{typeof(bipermutedimsconjadd!)}, args::Vararg{CoDual, 7})
    return Mooncake.rrule!!(
        zero_fcodual(bipermutedimsopadd!), args[1],
        zero_fcodual(conjop(primal(args[2]))), args[3:7]...
    )
end
function Mooncake.frule!!(::Dual{typeof(contractpermconjadd!)}, args::Vararg{Dual, 14})
    isconj1, isconj2 = primal(args[5]), primal(args[9])
    return Mooncake.frule!!(
        zero_dual(contractpermopadd!), args[1:4]...,
        zero_dual(conjop(isconj1)), args[6:8]...,
        zero_dual(conjop(isconj2)), args[10:14]...
    )
end
function Mooncake.frule!!(::Dual{typeof(bipermutedimsconjadd!)}, args::Vararg{Dual, 7})
    return Mooncake.frule!!(
        zero_dual(bipermutedimsopadd!), args[1], zero_dual(conjop(primal(args[2]))),
        args[3:7]...
    )
end

end
