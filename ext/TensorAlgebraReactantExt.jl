module TensorAlgebraReactantExt

using Reactant: Reactant, @opcall, AnyTracedRArray, TracedRArray, TracedRNumber
using TensorAlgebra: TensorAlgebra as TA, ContractAlgorithm, contract!, isopconj

# Under tracing an array is a value in the program being built, not memory. The generic kernels
# write through `StridedView`s, and Reactant loses writes made through a wrapper it doesn't know,
# so traced arrays go straight to Reactant's operations instead. That also keeps the compiled
# program free of the generic code's intermediate copies.

function traced_input(::Type{T}, op, a) where {T}
    a′ = Reactant.promote_to(
        TracedRArray{T}, Reactant.TracedUtils.materialize_traced_array(a)
    )
    return isopconj(op) ? conj.(a′) : a′
end

# `α` and `β` may be traced numbers, whose value isn't known while tracing.
isknownzero(x) = !(x isa TracedRNumber) && iszero(x)
isknownone(x) = !(x isa TracedRNumber) && isone(x)

# `dest .= β .* dest .+ α .* x`. A known zero `α` or `β` skips reading `x` or `dest`, so `NaN` or
# `Inf` entries in them don't leak into the result, as in the generic kernels.
function scaleadd!(dest, x, α, β)
    if isknownzero(α)
        if isknownzero(β)
            dest .= zero(eltype(dest))
        elseif !isknownone(β)
            dest .= β .* dest
        end
    elseif isknownzero(β)
        dest .= isknownone(α) ? x : α .* x
    else
        dest .= β .* dest .+ α .* x
    end
    return dest
end

function TA.bipermutedimsopadd!(
        dest::AnyTracedRArray, op, src::AnyTracedRArray,
        perm_codomain, perm_domain,
        α::Number, β::Number
    )
    TA.check_input(
        TA.bipermutedimsconjadd!, dest, isopconj(op), src, perm_codomain, perm_domain
    )
    src′ = traced_input(Reactant.unwrapped_eltype(dest), op, src)
    return scaleadd!(dest, permutedims(src′, (perm_codomain..., perm_domain...)), α, β)
end
# Resolve ambiguities with the methods that absorb a lazy permutation or conjugation into the
# call.
function TA.bipermutedimsopadd!(
        dest::AnyTracedRArray, op, src::TA.PermutedDimsArray{<:TracedRNumber},
        perm_codomain, perm_domain,
        α::Number, β::Number
    )
    return TA.bipermutedimsopadd_permuted!(
        dest, op, parent(src), src.perm, perm_codomain, perm_domain, α, β
    )
end
function TA.bipermutedimsopadd!(
        dest::AnyTracedRArray, op, src::Base.PermutedDimsArray{<:TracedRNumber, <:Any, perm},
        perm_codomain, perm_domain,
        α::Number, β::Number
    ) where {perm}
    return TA.bipermutedimsopadd_permuted!(
        dest, op, parent(src), perm, perm_codomain, perm_domain, α, β
    )
end
function TA.bipermutedimsopadd!(
        dest::AnyTracedRArray, op, src::TA.ConjArray{<:TracedRNumber},
        perm_codomain, perm_domain,
        α::Number, β::Number
    )
    return TA.bipermutedimsconjadd!(
        dest, !isopconj(op), parent(src), perm_codomain, perm_domain, α, β
    )
end

# Contracts with a single `dot_general` over all contracted dimensions, followed by at most one
# transpose into the destination order.
struct ReactantContract <: ContractAlgorithm end

function TA.default_algorithm(
        ::typeof(contract!),
        ::Type{<:Tuple{AnyTracedRArray, AnyTracedRArray, AnyTracedRArray}}
    )
    return ReactantContract()
end

function TA.contractpermopadd!(
        ::ReactantContract,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    TA.check_input(
        TA.contractpermconjadd!,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isopconj(op1), a1, perm1_codomain, perm1_domain,
        isopconj(op2), a2, perm2_codomain, perm2_domain,
        α, β
    )
    T = Reactant.unwrapped_eltype(a_dest)
    a12 = @opcall dot_general(
        traced_input(T, op1, a1), traced_input(T, op2, a2);
        contracting_dimensions = (collect(Int, perm1_domain), collect(Int, perm2_codomain))
    )
    # `dot_general` orders the open dimensions of each operand by storage order, while the
    # destination permutation indexes them in the order `perm1_codomain`, `perm2_domain`.
    open_positions = [
        invperm(sortperm(collect(Int, perm1_codomain)));
        length(perm1_codomain) .+ invperm(sortperm(collect(Int, perm2_domain)))
    ]
    perm = open_positions[collect(Int, (perm_dest_codomain..., perm_dest_domain...))]
    a12′ = issorted(perm) ? a12 : permutedims(a12, perm)
    return scaleadd!(a_dest, a12′, α, β)
end

end
