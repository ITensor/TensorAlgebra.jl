using Strided: Strided
using StridedViews: StridedViews as SV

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

"""
    check_input(f, args...)

Throw an error if `args` are not valid arguments to `f`. Methods of `f` call it to validate
their arguments.
"""
function check_input end

function check_input(
        ::typeof(bipermutedimsopadd!), dest, op, src,
        perm_codomain, perm_domain
    )
    op === identity || op === conj ||
        throw(ArgumentError("`op` must be `identity` or `conj`, got `$op`"))
    perm = (perm_codomain..., perm_domain...)
    ndims(dest) == length(perm) ||
        throw(DimensionMismatch("destination ndims does not match permutation length"))
    axes(dest) == map(p -> op(axes(src, p)), perm) ||
        throw(DimensionMismatch("destination axes do not match permuted source axes"))
    return nothing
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
    check_input(bipermutedimsopadd!, dest, op, src, perm_codomain, perm_domain)

    src′ = permuteddims(src, perm)
    if SV.isstrided(dest) && SV.isstrided(src′)
        _opadd!(SV.StridedView(dest), op, SV.StridedView(src′), α, β)
    else
        _opadd!(dest, op, src′, α, β)
    end
    return dest
end

function _opadd!(dest::AbstractArray, op, src::AbstractArray, α, β)
    if op === identity
        if iszero(β)
            dest .= α .* src
        else
            dest .= β .* dest .+ α .* src
        end
    else
        if iszero(β)
            dest .= α .* op.(src)
        else
            dest .= β .* dest .+ α .* op.(src)
        end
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
    return bipermutedimsopadd!(
        dest, op, parent(src),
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
function permutedimsopadd!(
        dest, op, src, perm, α::Number, β::Number
    )
    return bipermutedimsopadd!(dest, op, src, perm, (), α, β)
end
function permutedimsopadd!(
        dest, op, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, α, β)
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
    return permutedimsopadd!(dest, identity, src, perm, α, β)
end
function permutedimsadd!(
        dest, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return permutedimsopadd!(dest, identity, src, perm_codomain, perm_domain, α, β)
end

"""
    permutedimsop!(dest, op, src, perm)
    permutedimsop!(dest, op, src, perm_codomain, perm_domain)

Overwrite `dest` with `permutedims(op.(src), perm)`, where `op` is `identity` or `conj`, with
the permutation either flat or split into `perm_codomain` and `perm_domain`.
"""
function permutedimsop!(dest, op, src, perm)
    return bipermutedimsopadd!(dest, op, src, perm, (), true, false)
end
function permutedimsop!(dest, op, src, perm_codomain, perm_domain)
    return bipermutedimsopadd!(dest, op, src, perm_codomain, perm_domain, true, false)
end

"""
    scaleadd!(dest, src, α, β)

`dest = β * dest + α * src`.
"""
function scaleadd!(dest, src, α::Number, β::Number)
    return permutedimsopadd!(dest, identity, src, ntuple(identity, ndims(src)), α, β)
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
    return bipermutedimsopadd!(dest, identity, a, perm, (), true, false)
end
function permutedims!(dest, a, perm_codomain, perm_domain)
    return bipermutedimsopadd!(dest, identity, a, perm_codomain, perm_domain, true, false)
end

"""
    TensorAlgebra.permutedims(a, perm)
    TensorAlgebra.permutedims(a, perm_codomain, perm_domain)

Out-of-place permutation of `a`. A flat `perm` gives an all-codomain result, and a permutation
split into `perm_codomain` and `perm_domain` also splits the result. A dense operand ignores the
split and stores the result flat.
"""
function permutedims(a, perm)
    dest = similar_map(a, eltype(a), map(p -> axes(a, p), perm), ())
    return permutedims!(dest, a, perm)
end
function permutedims(a, perm_codomain, perm_domain)
    axes_codomain = map(p -> axes(a, p), perm_codomain)
    # `similar_map` takes the domain axes un-dualized.
    axes_domain = map(p -> conj(axes(a, p)), perm_domain)
    dest = similar_map(a, eltype(a), axes_codomain, axes_domain)
    return permutedims!(dest, a, perm_codomain, perm_domain)
end
