module TensorAlgebraMooncakeExt

using Mooncake:
    Mooncake, @zero_derivative, CoDual, DefaultCtx, NoRData, ReverseMode, arrayify, primal
using TensorAlgebra: BiTuple, ConjArray, ContractAlgorithm, LinearBroadcasted, PermutedDims,
    PermutedDimsArray, allocate_output, biperm, bipermutedimsopadd!,
    bipermutedimsopadd_pullback!, check_input, contract, contract!, contract_labels,
    contractpermalign, contractpermconjadd!, contractpermconjscalealign, contractpermopadd!,
    contractpermopadd_pullback!, contractpermopalign, contractpermopscalealign,
    decode_contraction_labels, default_algorithm, dot, encode_contraction_labels,
    labels_to_biperms, labels_to_perm, select_algorithm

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

const ConjOp = Union{typeof(identity), typeof(conj)}

# Lazy wrappers that the methods of `contractpermopadd!` and `bipermutedimsopadd!` unwrap before
# calling the generic implementation. They are left out of the rules below, so Mooncake steps
# through the unwrapping and reaches the rule with the parent array.
const LazyArray = Union{
    ConjArray, PermutedDimsArray, PermutedDims, Base.PermutedDimsArray,
    LinearBroadcasted,
}

# `@is_primitive` can't express the `LazyArray` exclusion, so the method it would define is
# written out.
function Mooncake._is_primitive(
        ::Type{DefaultCtx}, ::Type{<:ReverseMode},
        sig::Type{
            <:Tuple{
                typeof(contractpermopadd!), ContractAlgorithm, Any, Any, Any,
                ConjOp, Any, Any, Any, ConjOp, Any, Any, Any, Number, Number,
            },
        }
    )
    return !(fieldtype(sig, 7) <: LazyArray || fieldtype(sig, 11) <: LazyArray)
end
function Mooncake._is_primitive(
        ::Type{DefaultCtx}, ::Type{<:ReverseMode},
        sig::Type{
            <:Tuple{
                typeof(bipermutedimsopadd!), Any, ConjOp, Any, Any, Any, Number, Number,
            },
        }
    )
    return !(fieldtype(sig, 4) <: LazyArray)
end

# `arrayify` gives the cotangent of an array in the array's own type. A package whose array type
# is its own tangent type opts into these rules by defining `arrayify` for it.
function Mooncake.rrule!!(
        ::CoDual{typeof(contractpermopadd!)}, args::Vararg{CoDual, 14}
    )
    algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β = map(primal, args)
    _, Δa_dest = arrayify(args[2])
    _, Δa1 = arrayify(args[6])
    _, Δa2 = arrayify(args[10])
    a_dest_copy = copy(a_dest)
    contractpermopadd!(
        algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β
    )
    function contractpermopadd!_pullback(::NoRData)
        copyto!(a_dest, a_dest_copy)
        _, _, _, Δα, Δβ = contractpermopadd_pullback!(
            Δa_dest, Δa1, Δa2, a_dest, perm_dest_codomain, perm_dest_domain,
            op1, a1, perm1_codomain, perm1_domain,
            op2, a2, perm2_codomain, perm2_domain, α, β
        )
        return (
            ntuple(Returns(NoRData()), 13)...,
            something(Δα, NoRData()), something(Δβ, NoRData()),
        )
    end
    return args[2], contractpermopadd!_pullback
end

function Mooncake.rrule!!(::CoDual{typeof(bipermutedimsopadd!)}, args::Vararg{CoDual, 7})
    dest, op, src, perm_codomain, perm_domain, α, β = map(primal, args)
    _, Δdest = arrayify(args[1])
    _, Δsrc = arrayify(args[3])
    dest_copy = copy(dest)
    bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β)
    function bipermutedimsopadd!_pullback(::NoRData)
        copyto!(dest, dest_copy)
        _, _, Δα, Δβ = bipermutedimsopadd_pullback!(
            Δdest, Δsrc, dest, op, src, perm_codomain, perm_domain, α, β
        )
        return (
            ntuple(Returns(NoRData()), 6)...,
            something(Δα, NoRData()), something(Δβ, NoRData()),
        )
    end
    return args[1], bipermutedimsopadd!_pullback
end

end
