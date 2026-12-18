# Reverse-mode pullbacks of `contractpermconjadd!`, `bipermutedimsconjadd!` and `scale!`,
# independent of any AD package, written with TensorAlgebra's own operations so they apply to any
# array type that implements them. The formulas follow TensorOperations.jl's
# `tensorcontract_pullback!` and `tensoradd_pullback!`.
#
# Each operation has one pullback method per differentiable argument, selected by the argument's
# position `k` in the call: `pullback!(Val(k), Δx, Δa_dest, args...)` adds the cotangent of
# argument `k`, read off the cotangent `Δa_dest` of the output, to `Δx` and returns it. Array types
# overload the methods for the arguments whose cotangents they compute differently. The method for
# the destination's position overwrites `Δx`, which holds the output cotangent on entry, with the
# cotangent of the original destination. `pullback_args!` runs the methods for the arguments that
# have cotangents.

# Runs the pullback methods for the arguments `args` whose cotangents in `Δargs`, aligned with
# `args`, aren't `nothing`. The destination at position `d` holds the output cotangent, which the
# other methods read, so its method runs last. If another argument's cotangent shares memory with
# it, as in an in-place update such as `a = β * a + α * a`, the others read a copy and the
# destination's method runs first, so that they add to its result.
function pullback_args!(pullback!, Δargs::Tuple, ::Val{d}, args::Tuple) where {d}
    Δa_dest = Δargs[d]
    isnothing(Δa_dest) && return Δargs
    positions = ntuple(Val, Val(length(args)))
    isaliased =
        any(map((k, Δx) -> k !== Val(d) && mightalias(Δx, Δa_dest), positions, Δargs))
    Δa_dest_out = isaliased ? copy(Δa_dest) : Δa_dest
    isaliased && pullback!(Val(d), Δa_dest, Δa_dest_out, args...)
    Δargs′ = map(positions, Δargs) do k, Δx
        (k === Val(d) || isnothing(Δx)) && return Δx
        return pullback!(k, Δx, Δa_dest_out, args...)
    end
    isaliased || pullback!(Val(d), Δa_dest, Δa_dest_out, args...)
    return Δargs′
end

# The cotangent of the coefficient `x` of the term `f()` in a sum whose cotangent is `Δa`. `f`
# defers forming the term until it is known to be needed.
function scalar_cotangent(f, x::AbstractFloat, Δa)
    return oftype(x, real(LinearAlgebra.dot(f(), Δa)))
end
function scalar_cotangent(f, x::Complex{<:AbstractFloat}, Δa)
    return oftype(x, LinearAlgebra.dot(f(), Δa))
end

"""
    contractpermconjadd_pullback!(Δargs::Tuple, algorithm::ContractAlgorithm,
                                  a_dest, perm_dest_codomain, perm_dest_domain,
                                  isconj1::Bool, a1, perm1_codomain, perm1_domain,
                                  isconj2::Bool, a2, perm2_codomain, perm2_domain,
                                  α, β) -> Δargs
    contractpermconjadd_pullback!(Val(k), Δx, Δa_dest, algorithm, a_dest, ..., α, β) -> Δx

Reverse-mode pullback of [`contractpermconjadd!`](@ref) called with the same algorithm and
arguments, independent of any automatic differentiation package. `a_dest` is the value of the
destination before the call overwrote it. The cotangents of `a1` and `a2` are formed by
contractions that use `algorithm`.

`Δargs` holds a cotangent for each argument, in the same order, or `nothing` for an argument that
isn't differentiated. The cotangents of `a1`, `a2`, `α` and `β` (positions 6, 10, 13 and 14) are
added to the ones given, and the result is returned, with the arrays updated in place. On entry,
the cotangent of `a_dest` (position 2) holds the cotangent of the output, and it is overwritten
with the cotangent of the original `a_dest`.

The second form adds the cotangent of the argument at position `k` to `Δx`, given the cotangent
`Δa_dest` of the output, and returns it. Packages overload it for array types whose cotangents of
some arguments need more than the generic contractions, for example to apply fermionic signs.

See also [`bipermutedimsconjadd_pullback!`](@ref), [`contractpermconjadd_pushforward!`](@ref).
"""
function contractpermconjadd_pullback!(Δargs::NTuple{14, Any}, args::Vararg{Any, 14})
    return pullback_args!(contractpermconjadd_pullback!, Δargs, Val(2), args)
end

function contractpermconjadd_pullback!(
        ::Val{2}, Δa_dest, Δa_dest_out, algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    return scale!(Δa_dest, conj(β))
end
function contractpermconjadd_pullback!(
        ::Val{6}, Δa1, Δa_dest, algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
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
function contractpermconjadd_pullback!(
        ::Val{10}, Δa2, Δa_dest, algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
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
function contractpermconjadd_pullback!(
        ::Val{13}, Δα, Δa_dest, algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    return Δα + scalar_cotangent(α, Δa_dest) do
        return contractpermconjalign(
            perm_dest_codomain, perm_dest_domain,
            isconj1, a1, perm1_codomain, perm1_domain,
            isconj2, a2, perm2_codomain, perm2_domain
        )
    end
end
function contractpermconjadd_pullback!(
        ::Val{14}, Δβ, Δa_dest, algorithm::ContractAlgorithm,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    return Δβ + scalar_cotangent(Returns(a_dest), β, Δa_dest)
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
    Δa_full = similar_full_cotangent(Δa, T)
    contractpermconjadd!(
        algorithm, Δa_full, perm_codomain, perm_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain,
        α, false
    )
    return add_full_cotangent!(Δa, Δa_full)
end

# A cotangent shaped like `Δa`, including its codomain and domain split, with element type `T`
# and without the restriction of `Δa`'s type, such as a dense array for a `Diagonal`.
function similar_full_cotangent(Δa, ::Type{T}) where {T}
    axes_codomain, axes_domain = bipartition(axes(Δa), Val(ndims_codomain(Δa)))
    return similar_map(Δa, T, axes_codomain, conj.(axes_domain))
end
# `Δa += Δa_full`, taking the real part for a real `Δa` and projecting onto a restricted `Δa`.
function add_full_cotangent!(Δa, Δa_full)
    Δa_full′ = eltype(Δa) <: Real ? real(Δa_full) : Δa_full
    isrestrictedcotangent(Δa) || return add!(Δa, Δa_full′)
    return add!(Δa, projectto!(similar(Δa), Δa_full′))
end

"""
    bipermutedimsconjadd_pullback!(Δargs::Tuple, dest, isconj::Bool, src,
                                   perm_codomain, perm_domain, α, β) -> Δargs
    bipermutedimsconjadd_pullback!(Val(k), Δx, Δdest, dest, isconj, src, ..., α, β) -> Δx

Reverse-mode pullback of [`bipermutedimsconjadd!`](@ref) called with the same arguments,
independent of any automatic differentiation package. `dest` is the value of the destination
before the call overwrote it.

`Δargs` holds a cotangent for each argument, in the same order, or `nothing` for an argument that
isn't differentiated. The cotangents of `src`, `α` and `β` (positions 3, 6 and 7) are added to the
ones given, and the result is returned, with the arrays updated in place. On entry, the cotangent
of `dest` (position 1) holds the cotangent of the output, and it is overwritten with the cotangent
of the original `dest`. The cotangents of `dest` and `src` may be the same array, as in an
in-place update such as `a = β * a + α * a`.

The second form adds the cotangent of the argument at position `k` to `Δx`, given the cotangent
`Δdest` of the output, and returns it. Packages overload it for array types whose cotangents of
some arguments need more than the generic permutations.

See also [`contractpermconjadd_pullback!`](@ref), [`bipermutedimsconjadd_pushforward!`](@ref).
"""
function bipermutedimsconjadd_pullback!(Δargs::NTuple{7, Any}, args::Vararg{Any, 7})
    return pullback_args!(bipermutedimsconjadd_pullback!, Δargs, Val(1), args)
end

function bipermutedimsconjadd_pullback!(
        ::Val{1}, Δdest, Δdest_out, dest, isconj::Bool, src, perm_codomain, perm_domain,
        α::Number, β::Number
    )
    return scale!(Δdest, conj(β))
end
function bipermutedimsconjadd_pullback!(
        ::Val{3}, Δsrc, Δdest, dest, isconj::Bool, src, perm_codomain, perm_domain,
        α::Number, β::Number
    )
    invperm_codomain, invperm_domain = bipartition(
        TupleTools.invperm((perm_codomain..., perm_domain...)),
        Val(length(perm_codomain))
    )
    α′ = isconj ? α : conj(α)
    T = promote_type(typeof(α′), eltype(Δdest))
    if !(eltype(Δsrc) <: Real && T <: Complex || isrestrictedcotangent(Δsrc))
        return bipermutedimsconjadd!(
            Δsrc, isconj, Δdest, invperm_codomain, invperm_domain, α′, true
        )
    end
    Δsrc_full = similar_full_cotangent(Δsrc, T)
    bipermutedimsconjscale!(Δsrc_full, isconj, Δdest, invperm_codomain, invperm_domain, α′)
    return add_full_cotangent!(Δsrc, Δsrc_full)
end
function bipermutedimsconjadd_pullback!(
        ::Val{6}, Δα, Δdest, dest, isconj::Bool, src, perm_codomain, perm_domain,
        α::Number, β::Number
    )
    return Δα + scalar_cotangent(α, Δdest) do
        return bipermutedimsconj(isconj, src, perm_codomain, perm_domain)
    end
end
function bipermutedimsconjadd_pullback!(
        ::Val{7}, Δβ, Δdest, dest, isconj::Bool, src, perm_codomain, perm_domain,
        α::Number, β::Number
    )
    return Δβ + scalar_cotangent(Returns(dest), β, Δdest)
end

"""
    scale_pullback!(Δargs::Tuple, a, β) -> Δargs
    scale_pullback!(Val(k), Δx, Δa, a, β) -> Δx

Reverse-mode pullback of [`scale!(a, β)`](@ref scale!), independent of any automatic
differentiation package. `a` is the value of the array before the call overwrote it.

`Δargs` holds the cotangents of `a` and `β`, or `nothing` for one that isn't differentiated. The
cotangent of `β` is added to the one given, and the result is returned. On entry, the cotangent of
`a` holds the cotangent of the output, and it is overwritten with the cotangent of the original
`a`.

The second form adds the cotangent of the argument at position `k` to `Δx`, given the cotangent
`Δa` of the output, and returns it.

See also [`scale_pushforward!`](@ref).
"""
function scale_pullback!(Δargs::NTuple{2, Any}, a, β)
    return pullback_args!(scale_pullback!, Δargs, Val(1), (a, β))
end

scale_pullback!(::Val{1}, Δa, Δa_out, a, β::Number) = scale!(Δa, conj(β))
scale_pullback!(::Val{2}, Δβ, Δa, a, β::Number) = Δβ + scalar_cotangent(Returns(a), β, Δa)
