module TensorAlgebraEnzymeExt

using Enzyme.EnzymeCore: EnzymeRules
using Enzyme: Active, Annotation, Const, Duplicated, DuplicatedNoNeed
using TensorAlgebra: BiTuple, ConjArray, ConjBroadcasted, ContractAlgorithm, PermutedDims,
    PermutedDimsArray, _compose_op, _unwrap_permconj, bipartition, biperm,
    bipermutedimsconjadd!, bipermutedimsconjadd_pullback!,
    bipermutedimsconjadd_pushforward!, bipermutedimsopadd!, check_input, conjop,
    contract_labels, contractpermconjadd!, contractpermconjadd_pullback!,
    contractpermconjadd_pushforward!, contractpermopadd!, decode_contraction_labels,
    default_algorithm, encode_contraction_labels, labels_to_biperms, labels_to_perm,
    mightalias, scale!, scale_pullback!, scale_pushforward!, select_algorithm

EnzymeRules.inactive_type(::Type{<:BiTuple}) = true
EnzymeRules.inactive_type(::Type{<:ContractAlgorithm}) = true

for f in (
        :biperm, :check_input, :contract_labels, :decode_contraction_labels,
        :default_algorithm, :encode_contraction_labels, :labels_to_biperms, :labels_to_perm,
        :select_algorithm,
    )
    @eval EnzymeRules.inactive(::typeof($f), args...) = true
end

const RevConfig = EnzymeRules.RevConfigWidth{1}
const FwdConfig = EnzymeRules.FwdConfigWidth{1}

# Under runtime activity, Enzyme can pass an argument that is inactive at run time with a shadow
# that is the primal itself, so writing to the shadow would overwrite the primal.
is_inactive(config, ::Const) = true
function is_inactive(config, x::Annotation)
    return EnzymeRules.runtime_activity(config) && x.dval === x.val
end
# The tangent or cotangent of an array, or `nothing` if it has none.
shadow(config, x::Annotation) = is_inactive(config, x) ? nothing : x.dval

# The tangent of a coefficient in forward mode, or `nothing` if it has none.
scalar_tangent(::Const) = nothing
scalar_tangent(x::Annotation) = x.dval
# The cotangent the pullbacks add the cotangent of a coefficient to, or `nothing` if it isn't
# active. The reverse rules return the result.
initial_cotangent(x::Active) = zero(x.val)
initial_cotangent(::Annotation) = nothing

function forward_return(config, a_dest)
    EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config) && return a_dest
    EnzymeRules.needs_primal(config) && return a_dest.val
    EnzymeRules.needs_shadow(config) && return a_dest.dval
    return nothing
end
function augmented_return(config, a_dest, cache)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? a_dest.val : nothing,
        EnzymeRules.needs_shadow(config) ? a_dest.dval : nothing,
        cache
    )
end

# `_unwrap_permconj` folds lazy conjugates and permutations of an input into its conjugation flag
# and permutation. The shadow of a wrapper wraps the shadow of the parent, so the rules unwrap both
# and see the parent array.
function unwrap_permconj(op, a::Annotation, perm_codomain, perm_domain)
    isconj, _, perm = _unwrap_permconj(op, a.val, (perm_codomain..., perm_domain...))
    return isconj, unwrap_parent(a), bipartition(perm, Val(length(perm_codomain)))...
end
unwrap_parent(a::Annotation) = a
for W in (:ConjArray, :PermutedDimsArray, :PermutedDims, :(Base.PermutedDimsArray))
    @eval unwrap_parent(a::Const{<:$W}) = unwrap_parent(Const(parent(a.val)))
    for D in (:Duplicated, :DuplicatedNoNeed)
        @eval function unwrap_parent(a::$D{<:$W})
            return unwrap_parent($D(parent(a.val), parent(a.dval)))
        end
    end
end

# A lazily conjugated source of a permutation is folded into the operation.
unwrap_conjbroadcasted(op, src::Annotation) = op, src
function unwrap_conjbroadcasted(op, src::Const{<:ConjBroadcasted})
    return _compose_op(op, conj), Const(parent(src.val))
end
for D in (:Duplicated, :DuplicatedNoNeed)
    @eval function unwrap_conjbroadcasted(op, src::$D{<:ConjBroadcasted})
        return _compose_op(op, conj), $D(parent(src.val), parent(src.dval))
    end
end

# Contraction
# -----------

function EnzymeRules.augmented_primal(
        config::RevConfig, ::Const{typeof(contractpermopadd!)}, ::Type{RT},
        args::Vararg{Annotation, 14}
    ) where {RT}
    algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β = map(x -> x.val, args)
    a1′ = unwrap_permconj(op1, args[6], perm1_codomain, perm1_domain)[2]
    a2′ = unwrap_permconj(op2, args[10], perm2_codomain, perm2_domain)[2]
    overwritten = EnzymeRules.overwritten(config)
    a1_cache = overwritten[7] ? copy(a1′.val) : nothing
    a2_cache = overwritten[11] ? copy(a2′.val) : nothing
    a_dest_cache =
        args[14] isa Active && !is_inactive(config, args[2]) ? copy(a_dest) : nothing
    contractpermopadd!(
        algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β
    )
    return augmented_return(config, args[2], (a1_cache, a2_cache, a_dest_cache))
end

function EnzymeRules.reverse(
        config::RevConfig, ::Const{typeof(contractpermopadd!)}, ::Type{RT}, cache,
        args::Vararg{Annotation, 14}
    ) where {RT}
    a1_cache, a2_cache, a_dest_cache = cache
    algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, _, perm1_codomain, perm1_domain,
        op2, _, perm2_codomain, perm2_domain, α, β = map(x -> x.val, args)
    isconj1, a1′, perm1_codomain′, perm1_domain′ =
        unwrap_permconj(op1, args[6], perm1_codomain, perm1_domain)
    isconj2, a2′, perm2_codomain′, perm2_domain′ =
        unwrap_permconj(op2, args[10], perm2_codomain, perm2_domain)
    Δargs = (
        nothing, shadow(config, args[2]), nothing, nothing, nothing,
        shadow(config, a1′),
        nothing, nothing, nothing, shadow(config, a2′), nothing, nothing,
        initial_cotangent(args[13]), initial_cotangent(args[14]),
    )
    Δargs = contractpermconjadd_pullback!(
        Δargs, algorithm, something(a_dest_cache, a_dest), perm_dest_codomain,
        perm_dest_domain, isconj1, something(a1_cache, a1′.val), perm1_codomain′,
        perm1_domain′, isconj2, something(a2_cache, a2′.val), perm2_codomain′,
        perm2_domain′, α, β
    )
    return (ntuple(Returns(nothing), Val(12))..., Δargs[13], Δargs[14])
end

function EnzymeRules.forward(
        config::FwdConfig, ::Const{typeof(contractpermopadd!)}, ::Type{RT},
        args::Vararg{Annotation, 14}
    ) where {RT}
    algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β = map(x -> x.val, args)
    Δa_dest = shadow(config, args[2])
    if !isnothing(Δa_dest)
        isconj1, a1′, perm1_codomain′, perm1_domain′ =
            unwrap_permconj(op1, args[6], perm1_codomain, perm1_domain)
        isconj2, a2′, perm2_codomain′, perm2_domain′ =
            unwrap_permconj(op2, args[10], perm2_codomain, perm2_domain)
        Δargs = (
            nothing, Δa_dest, nothing, nothing, nothing, shadow(config, a1′), nothing,
            nothing, nothing, shadow(config, a2′), nothing, nothing,
            scalar_tangent(args[13]), scalar_tangent(args[14]),
        )
        contractpermconjadd_pushforward!(
            Δargs, algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
            isconj1, a1′.val, perm1_codomain′, perm1_domain′,
            isconj2, a2′.val, perm2_codomain′, perm2_domain′, α, β
        )
    end
    contractpermopadd!(
        algorithm, a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain, α, β
    )
    return forward_return(config, args[2])
end

# Permutation
# -----------

function EnzymeRules.augmented_primal(
        config::RevConfig, ::Const{typeof(bipermutedimsopadd!)}, ::Type{RT},
        args::Vararg{Annotation, 7}
    ) where {RT}
    dest, op, src, perm_codomain, perm_domain, α, β = map(x -> x.val, args)
    op′, src_ann = unwrap_conjbroadcasted(op, args[3])
    src′ = unwrap_permconj(op′, src_ann, perm_codomain, perm_domain)[2]
    # The source is read in the reverse pass, so it is saved if a later call or this one, in an
    # in-place update such as `a = β * a + α * a`, overwrites it.
    src_cache = if EnzymeRules.overwritten(config)[4] || mightalias(src′.val, dest)
        copy(src′.val)
    else
        nothing
    end
    dest_cache = args[7] isa Active && !is_inactive(config, args[1]) ? copy(dest) : nothing
    bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β)
    return augmented_return(config, args[1], (src_cache, dest_cache))
end

function EnzymeRules.reverse(
        config::RevConfig, ::Const{typeof(bipermutedimsopadd!)}, ::Type{RT}, cache,
        args::Vararg{Annotation, 7}
    ) where {RT}
    src_cache, dest_cache = cache
    dest, op, _, perm_codomain, perm_domain, α, β = map(x -> x.val, args)
    op′, src_ann = unwrap_conjbroadcasted(op, args[3])
    isconj, src′, perm_codomain′, perm_domain′ =
        unwrap_permconj(op′, src_ann, perm_codomain, perm_domain)
    Δargs = (
        shadow(config, args[1]), nothing, shadow(config, src′), nothing, nothing,
        initial_cotangent(args[6]), initial_cotangent(args[7]),
    )
    Δargs = bipermutedimsconjadd_pullback!(
        Δargs, something(dest_cache, dest), isconj, something(src_cache, src′.val),
        perm_codomain′, perm_domain′, α, β
    )
    return (ntuple(Returns(nothing), Val(5))..., Δargs[6], Δargs[7])
end

function EnzymeRules.forward(
        config::FwdConfig, ::Const{typeof(bipermutedimsopadd!)}, ::Type{RT},
        args::Vararg{Annotation, 7}
    ) where {RT}
    dest, op, src, perm_codomain, perm_domain, α, β = map(x -> x.val, args)
    Δdest = shadow(config, args[1])
    if !isnothing(Δdest)
        op′, src_ann = unwrap_conjbroadcasted(op, args[3])
        isconj, src′, perm_codomain′, perm_domain′ =
            unwrap_permconj(op′, src_ann, perm_codomain, perm_domain)
        Δargs = (
            Δdest, nothing, shadow(config, src′), nothing, nothing,
            scalar_tangent(args[6]), scalar_tangent(args[7]),
        )
        bipermutedimsconjadd_pushforward!(
            Δargs, dest, isconj, src′.val, perm_codomain′, perm_domain′, α, β
        )
    end
    bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β)
    return forward_return(config, args[1])
end

# Scaling
# -------

function EnzymeRules.augmented_primal(
        config::RevConfig, ::Const{typeof(scale!)}, ::Type{RT}, a::Annotation,
        β::Annotation{<:Number}
    ) where {RT}
    a_cache = β isa Active && !is_inactive(config, a) ? copy(a.val) : nothing
    scale!(a.val, β.val)
    return augmented_return(config, a, a_cache)
end
function EnzymeRules.reverse(
        config::RevConfig, ::Const{typeof(scale!)}, ::Type{RT}, a_cache, a::Annotation,
        β::Annotation{<:Number}
    ) where {RT}
    Δargs = scale_pullback!(
        (shadow(config, a), initial_cotangent(β)), something(a_cache, a.val), β.val
    )
    return nothing, Δargs[2]
end
function EnzymeRules.forward(
        config::FwdConfig, ::Const{typeof(scale!)}, ::Type{RT}, a::Annotation,
        β::Annotation{<:Number}
    ) where {RT}
    scale_pushforward!((shadow(config, a), scalar_tangent(β)), a.val, β.val)
    scale!(a.val, β.val)
    return forward_return(config, a)
end

# The `Bool` forms forward to the rules of the `op` forms, whose arguments line up one to one.
# Their methods without an algorithm reach these rules through the methods they call.
function conj_to_op(args, inds)
    return ntuple(i -> i in inds ? Const(conjop(args[i].val)) : args[i], Val(length(args)))
end
for (f, f_op, inds, nargs) in (
        (:contractpermconjadd!, :contractpermopadd!, (5, 9), 14),
        (:bipermutedimsconjadd!, :bipermutedimsopadd!, (2,), 7),
    )
    @eval begin
        function EnzymeRules.augmented_primal(
                config::RevConfig, ::Const{typeof($f)}, RT::Type,
                args::Vararg{Annotation, $nargs}
            )
            return EnzymeRules.augmented_primal(
                config, Const($f_op), RT, conj_to_op(args, $inds)...
            )
        end
        function EnzymeRules.reverse(
                config::RevConfig, ::Const{typeof($f)}, RT::Type, cache,
                args::Vararg{Annotation, $nargs}
            )
            return EnzymeRules.reverse(
                config, Const($f_op), RT, cache, conj_to_op(args, $inds)...
            )
        end
        function EnzymeRules.forward(
                config::FwdConfig, ::Const{typeof($f)}, RT::Type,
                args::Vararg{Annotation, $nargs}
            )
            return EnzymeRules.forward(config, Const($f_op), RT, conj_to_op(args, $inds)...)
        end
    end
end

end
