module TensorAlgebraMooncakeExt

using Mooncake: Mooncake, @is_primitive, @zero_derivative, CoDual, DefaultCtx, NoPullback,
    NoRData, NoTangent, ReverseMode, arrayify, primal, tangent, tangent_type, zero_fcodual
using TensorAlgebra: BiTuple, ConjArray, ConjBroadcasted, ContractAlgorithm, PermutedDims,
    PermutedDimsArray, _compose_op, _unwrap_permconj, allocate_output, bipartition, biperm,
    bipermutedimsconjadd!, bipermutedimsconjadd_pullback!, bipermutedimsopadd!, check_input,
    conjop, contract, contract!, contract_labels, contractpermalign, contractpermconjadd!,
    contractpermconjadd_pullback!, contractpermconjscalealign, contractpermopadd!,
    contractpermopalign, contractpermopscalealign, decode_contraction_labels,
    default_algorithm, dot, encode_contraction_labels, labels_to_biperms, labels_to_perm,
    select_algorithm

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
# form.
for f in (:contractpermopadd!, :contractpermconjadd!)
    @eval @is_primitive DefaultCtx ReverseMode Tuple{
        typeof($f), ContractAlgorithm, Any, Any, Any,
        Any, Any, Any, Any, Any, Any, Any, Any, Number, Number,
    }
end
for f in (:bipermutedimsopadd!, :bipermutedimsconjadd!)
    @eval @is_primitive DefaultCtx ReverseMode Tuple{
        typeof($f), Any, Any, Any, Any, Any, Number, Number,
    }
end

# `_unwrap_permconj` folds lazy conjugates and permutations of an input into its conjugation flag
# and permutation. The rules unwrap the tangent alongside, which every wrapper keeps in the
# `parent` field, so the pullbacks see the parent array.
function unwrap_permconj(op, a::CoDual, perm_codomain, perm_domain)
    isconj, _, perm = _unwrap_permconj(op, primal(a), (perm_codomain..., perm_domain...))
    return isconj,
        unwrap_codual(a),
        bipartition(perm, Val(length(perm_codomain)))...
end
unwrap_codual(a::CoDual) = a
for W in (:ConjArray, :PermutedDimsArray, :PermutedDims, :(Base.PermutedDimsArray))
    @eval function unwrap_codual(a::CoDual{<:$W})
        return unwrap_codual(CoDual(parent(primal(a)), tangent(a).data.parent))
    end
end

# `arrayify` gives the cotangent of an array in the array's own type. A package whose array type
# is its own tangent type opts into these rules by defining `arrayify` for it. An array whose
# elements aren't differentiable, such as an integer array, has no cotangent.
function cotangent(a::CoDual)
    tangent_type(eltype(primal(a))) == NoTangent && return nothing
    return last(arrayify(a))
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
    Δa_dest = cotangent(args[2])
    Δa1 = cotangent(a1′)
    Δa2 = cotangent(a2′)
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
    Δdest = cotangent(args[1])
    Δsrc = cotangent(src′)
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

end
