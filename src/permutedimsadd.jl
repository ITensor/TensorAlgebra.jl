using Strided: Strided
using StridedViews: StridedViews as SV

"""
    conjop(isconj::Bool)

The `op` matching `isconj`: `conj` if `isconj` is `true`, otherwise `identity`. The inverse of
[`isopconj`](@ref).
"""
conjop(isconj::Bool) = isconj ? conj : identity

"""
    isopconj(op) -> Bool

Whether `op` is `conj`, for converting an `op` argument to the `isconj` flag taken by the `conj`
forms such as `bipermutedimsconjadd!`. Throws an `ArgumentError` unless `op` is
`identity` or `conj`. The inverse of [`conjop`](@ref).
"""
function isopconj(op)
    op === conj && return true
    op === identity && return false
    return throw(ArgumentError("`op` must be `identity` or `conj`, got `$op`"))
end

"""
    permuteddims(a, perm)

Lazy `permutedims`. For an `AbstractArray` this is a `Base.PermutedDimsArray` view, and for any
other operand it is a [`PermutedDims`](@ref) wrapper.
"""
permuteddims(a::AbstractArray, perm) = PermutedDimsArray(a, perm)
permuteddims(a, perm) = PermutedDims(a, perm)

"""
    PermutedDims(parent, perm)

Lazy permuted-dims wrapper of `parent` by the permutation `perm`. Unlike
`Base.PermutedDimsArray`, `perm` is stored in a field rather than a type parameter, so it
constructs cheaply from a runtime permutation.
"""
struct PermutedDims{P, Perm}
    parent::P
    perm::Perm
end
Base.parent(a::PermutedDims) = a.parent

# `PermutedDims` is not an `AbstractArray`, so these make it a valid broadcast leaf.
Base.ndims(a::PermutedDims) = length(a.perm)
Base.axes(a::PermutedDims) = map(d -> axes(parent(a), d), a.perm)
Base.axes(a::PermutedDims, d::Int) = axes(a)[d]
Base.size(a::PermutedDims) = map(length, axes(a))
Base.eltype(a::PermutedDims) = eltype(parent(a))
Base.Broadcast.broadcastable(a::PermutedDims) = a
function Base.Broadcast.BroadcastStyle(::Type{<:PermutedDims{P}}) where {P}
    return Base.Broadcast.BroadcastStyle(P)
end

# ---------------------------------------------------------------------------- #
# bipermutedimsopadd!
# ---------------------------------------------------------------------------- #

function bipermutedimsopadd! end
function bipermutedimsconjadd! end

"""
    check_input(f, args...)

Throw an error if `args` are not valid arguments to `f`. Generally the innermost function, such
as an in-place one like [`contractpermopadd!`](@ref), calls it.
"""
function check_input end

function check_input(
        ::typeof(bipermutedimsconjadd!), dest, isconj::Bool, src,
        perm_codomain, perm_domain
    )
    check_biperm(src, perm_codomain, perm_domain)
    perm = (perm_codomain..., perm_domain...)
    ndims(dest) == length(perm) ||
        throw(DimensionMismatch("destination ndims does not match permutation length"))
    axes_src = map(p -> axes(src, p), perm)
    axes(dest) == map(conjop(isconj), axes_src) ||
        throw(DimensionMismatch("destination axes do not match permuted source axes"))
    return nothing
end
# Deprecated key, still called downstream.
function check_input(
        ::typeof(bipermutedimsopadd!), dest, op, src, perm_codomain, perm_domain
    )
    return check_input(
        bipermutedimsconjadd!, dest, isopconj(op), src, perm_codomain, perm_domain
    )
end

"""
    bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β) -> dest

`dest = β * dest + α * permutedims(op.(src), (perm_codomain..., perm_domain...))`, where `op`
is `identity` or `conj`. Overload this to customize permuting.
"""
function bipermutedimsopadd!(
        dest, op, src,
        perm_codomain, perm_domain,
        α::Number, β::Number
    )
    perm = (perm_codomain..., perm_domain...)
    check_input(bipermutedimsconjadd!, dest, isopconj(op), src, perm_codomain, perm_domain)

    src′ = permuteddims(src, perm)
    if SV.isstrided(dest) && SV.isstrided(src′)
        _conjadd!(SV.StridedView(dest), isopconj(op), SV.StridedView(src′), α, β)
    else
        _conjadd!(dest, isopconj(op), src′, α, β)
    end
    return dest
end

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
"""
    bipermutedimsconjadd!(dest, isconj::Bool, src, perm_codomain, perm_domain, α, β) -> dest

[`bipermutedimsopadd!`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsopadd!(dest, conjop(isconj), src, perm_codomain, perm_domain, α, β)
end

# `x -> α * conj(x)` or `x -> α * x`, chosen at run time so one compiled kernel serves both.
struct ConjScale{T}
    isconj::Bool
    α::T
end
(f::ConjScale)(x) = f.α * (f.isconj ? conj(x) : x)

function _conjadd!(dest::AbstractArray, isconj::Bool, src::AbstractArray, α, β)
    f = ConjScale(isconj, α)
    if iszero(β)
        dest .= f.(src)
    else
        dest .= β .* dest .+ f.(src)
    end
    return dest
end

_permuteddims_perm(::PermutedDimsArray{<:Any, <:Any, perm}) where {perm} = perm
_permuteddims_perm(a::PermutedDims) = a.perm

function bipermutedimsopadd!(
        dest, op, src::Union{PermutedDimsArray, PermutedDims},
        perm_codomain, perm_domain,
        α::Number, β::Number
    )
    w = _permuteddims_perm(src)
    return bipermutedimsconjadd!(
        dest, isopconj(op), parent(src),
        map(j -> w[j], perm_codomain), map(j -> w[j], perm_domain),
        α, β
    )
end

# ---------------------------------------------------------------------------- #
# permutedimsopadd! with a flat permutation
# ---------------------------------------------------------------------------- #

"""
    permutedimsopadd!(dest, op, src, perm, α, β) -> dest
    permutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β) -> dest

`dest = β * dest + α * permutedims(op.(src), perm)`, where `op` is `identity` or `conj`. The
permutation is either flat or split into `perm_codomain` and `perm_domain`, as in
[`bipermutedimsopadd!`](@ref).
"""
function permutedimsopadd!(dest, op, src, perm, α::Number, β::Number)
    return permutedimsconjadd!(dest, isopconj(op), src, perm, α, β)
end
function permutedimsopadd!(
        dest, op, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return permutedimsconjadd!(dest, isopconj(op), src, perm_codomain, perm_domain, α, β)
end

"""
    permutedimsconjadd!(dest, isconj::Bool, src, perm, α, β) -> dest
    permutedimsconjadd!(dest, isconj::Bool, src, perm_codomain, perm_domain, α, β) -> dest

[`permutedimsopadd!`](@ref) with `op = isconj ? conj : identity`.
"""
function permutedimsconjadd!(dest, isconj::Bool, src, perm, α::Number, β::Number)
    return bipermutedimsconjadd!(dest, isconj, src, perm, (), α, β)
end
function permutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsconjadd!(dest, isconj, src, perm_codomain, perm_domain, α, β)
end

# ---------------------------------------------------------------------------- #
# Convenience functions that lower to permutedimsopadd!
# ---------------------------------------------------------------------------- #

"""
    permutedimsadd!(dest, src, perm, α, β)
    permutedimsadd!(dest, src, perm_codomain, perm_domain, α, β)

`dest = β * dest + α * permutedims(src, perm)`, with the permutation either flat or split into
`perm_codomain` and `perm_domain`.
"""
function permutedimsadd!(
        dest, src, perm, α::Number, β::Number
    )
    return permutedimsconjadd!(dest, false, src, perm, α, β)
end
function permutedimsadd!(
        dest, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return permutedimsconjadd!(dest, false, src, perm_codomain, perm_domain, α, β)
end

"""
    permutedimsop!(dest, op, src, perm)
    permutedimsop!(dest, op, src, perm_codomain, perm_domain)

Overwrite `dest` with `permutedims(op.(src), perm)`, where `op` is `identity` or `conj`, with
the permutation either flat or split into `perm_codomain` and `perm_domain`.
"""
function permutedimsop!(dest, op, src, perm)
    return permutedimsconj!(dest, isopconj(op), src, perm)
end
function permutedimsop!(dest, op, src, perm_codomain, perm_domain)
    return permutedimsconj!(dest, isopconj(op), src, perm_codomain, perm_domain)
end

"""
    permutedimsconj!(dest, isconj::Bool, src, perm) -> dest
    permutedimsconj!(dest, isconj::Bool, src, perm_codomain, perm_domain) -> dest

[`permutedimsop!`](@ref) with `op = isconj ? conj : identity`.
"""
function permutedimsconj!(dest, isconj::Bool, src, perm)
    return bipermutedimsconjadd!(dest, isconj, src, perm, (), true, false)
end
function permutedimsconj!(dest, isconj::Bool, src, perm_codomain, perm_domain)
    return bipermutedimsconjadd!(dest, isconj, src, perm_codomain, perm_domain, true, false)
end

"""
    scaleadd!(dest, src, α, β)

`dest = β * dest + α * src`.
"""
function scaleadd!(dest, src, α::Number, β::Number)
    return permutedimsconjadd!(dest, false, src, ntuple(identity, ndims(src)), α, β)
end

"""
    add!(dest, src)

`dest .+= src`.
"""
add!(dest, src) = scaleadd!(dest, src, true, true)

# ---------------------------------------------------------------------------- #
# permutedims, out-of-place with an optional bipartition
# ---------------------------------------------------------------------------- #

"""
    TensorAlgebra.permutedims!(dest, a, perm)
    TensorAlgebra.permutedims!(dest, a, perm_codomain, perm_domain)

In-place counterpart of [`TensorAlgebra.permutedims`](@ref): write the permuted `a` into
`dest`. The permutation is either flat or split into `perm_codomain` and `perm_domain`.
"""
function permutedims!(dest, a, perm)
    return bipermutedimsconjadd!(dest, false, a, perm, (), true, false)
end
function permutedims!(dest, a, perm_codomain, perm_domain)
    return bipermutedimsconjadd!(dest, false, a, perm_codomain, perm_domain, true, false)
end

"""
    TensorAlgebra.permutedims(a, perm)
    TensorAlgebra.permutedims(a, perm_codomain, perm_domain)

Out-of-place permutation of `a`. A flat `perm` gives an all-codomain result, and a permutation
split into `perm_codomain` and `perm_domain` also splits the result. A dense operand ignores the
split and stores the result flat.
"""
function permutedims(a, perm)
    return bipermutedims(a, perm, ())
end
function permutedims(a, perm_codomain, perm_domain)
    return bipermutedims(a, perm_codomain, perm_domain)
end
