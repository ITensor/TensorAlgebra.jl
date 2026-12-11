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
other operand it is a [`PermutedDims`](@ref) wrapper. Permuting a
[`TensorAlgebra.PermutedDimsArray`](@ref) combines the two permutations into one wrapper.
"""
permuteddims(a::AbstractArray, perm) = Base.PermutedDimsArray(a, perm)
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

"""
    PermutedDimsArray(parent, perm)

Lazy view of `parent` with its dimensions permuted by `perm`. Unlike `Base.PermutedDimsArray`,
`perm` is stored in a field rather than a type parameter, so it constructs cheaply from a
run-time permutation and compiles once per parent type. `parent` can be any operand with
`TensorAlgebra.ndims`, `TensorAlgebra.axes` and `eltype`, not only an `AbstractArray` (for example
a `TensorMap`). Scalar indexing is disallowed, so copies, reductions and linear broadcasts go
through the parent.
"""
struct PermutedDimsArray{T, N, P} <: AbstractArray{T, N}
    parent::P
    perm::NTuple{N, Int}
    function PermutedDimsArray(parent, perm)
        N = ndims(parent)
        (length(perm) == N && isperm(perm)) || throw(
            ArgumentError("$perm is not a valid permutation of dimensions 1:$N")
        )
        return new{eltype(parent), N, typeof(parent)}(parent, NTuple{N, Int}(perm))
    end
end

Base.parent(a::PermutedDimsArray) = a.parent

function permuteddims(a::PermutedDimsArray, perm)
    return PermutedDimsArray(parent(a), map(i -> a.perm[i], Tuple(perm)))
end

Base.axes(a::PermutedDimsArray) = map(d -> axes(parent(a), d), a.perm)
Base.size(a::PermutedDimsArray) = map(length, axes(a))

function Base.getindex(a::PermutedDimsArray, I::Int...)
    return throw(
        ArgumentError(
            "scalar indexing of a lazy `PermutedDimsArray` is disallowed, materialize it with `copy` first"
        )
    )
end
function Base.setindex!(a::PermutedDimsArray, value, I::Int...)
    return throw(
        ArgumentError(
            "scalar indexing of a lazy `PermutedDimsArray` is disallowed, write the whole array with `copyto!`"
        )
    )
end

function Base.similar(a::PermutedDimsArray, ::Type{T}, dims::Dims) where {T}
    return similar(parent(a), T, dims)
end

Base.copy(a::PermutedDimsArray) = permutedims(parent(a), a.perm)
# Base's `conj` of an array broadcasts elementwise, which would index this wrapper.
function Base.conj(a::PermutedDimsArray{<:Any, <:Any, <:AbstractArray})
    return permutedimsop(conj, parent(a), a.perm)
end
Base.conj(a::PermutedDimsArray{<:Real, <:Any, <:AbstractArray}) = a
# Materialize first, so a GPU parent is permuted on the device before moving to the CPU.
function Base.Array{T, N}(a::PermutedDimsArray{<:Any, N}) where {T, N}
    return convert(Array{T, N}, copy(a))
end
# Base `collect` iterates elements, which scalar indexing disallows.
Base.collect(a::PermutedDimsArray) = Array(a)
function Base.copyto!(dest::AbstractArray, src::PermutedDimsArray)
    return permutedims!(dest, parent(src), src.perm)
end

# Broadcasting keeps this wrapper, so that linear broadcasts can absorb it into a permute.
# Operations that need elements (reductions, `==`) convert it to Base's `PermutedDimsArray`, which
# array packages (including GPU ones) broadcast and reduce with their own kernels. A lazy `conj` of
# the parent stays outside the permutation, so it is not indexed elementwise either, and a
# non-array parent (a `TensorMap`) keeps this wrapper.
to_base_permuteddimsarray(a) = a
function to_base_permuteddimsarray(a::PermutedDimsArray)
    parent′ = Base.Broadcast.broadcastable(to_base_permuteddimsarray(parent(a)))
    return to_base_permuteddimsarray(parent′, a.perm)
end
to_base_permuteddimsarray(a::AbstractArray, perm) = Base.PermutedDimsArray(a, perm)
function to_base_permuteddimsarray(bc::Base.Broadcast.Broadcasted, perm)
    args = map(arg -> to_base_permuteddimsarray(arg, perm), bc.args)
    return Base.Broadcast.broadcasted(bc.f, args...)
end
to_base_permuteddimsarray(a, perm) = PermutedDimsArray(a, perm)

# Base reduces a lazy broadcast along `dims` only for a few operations, so an elementwise
# expression of one argument is folded into `f` and the argument is reduced instead.
function mapreduce_broadcastable(
        f, op, bc::Base.Broadcast.Broadcasted{<:Any, <:Any, <:Any, <:Tuple{Any}}; kwargs...
    )
    return mapreduce_broadcastable(f ∘ bc.f, op, only(bc.args); kwargs...)
end
function mapreduce_broadcastable(f, op, a; kwargs...)
    return mapreduce(f, op, Base.Broadcast.instantiate(a); kwargs...)
end

# For a non-array parent `to_base_permuteddimsarray` gives back this wrapper, so this would call
# itself.
function Base.mapreduce(
        f, op, a::PermutedDimsArray{<:Any, <:Any, <:AbstractArray}; kwargs...
    )
    return mapreduce_broadcastable(f, op, to_base_permuteddimsarray(a); kwargs...)
end

# A non-array parent (a `TensorMap`) broadcasts in its own style, which absorbs this wrapper
# into a permute rather than indexing it.
function Base.Broadcast.BroadcastStyle(
        ::Type{<:PermutedDimsArray{<:Any, <:Any, P}}
    ) where {P}
    return Base.Broadcast.BroadcastStyle(P)
end

function Base.show(io::IO, a::PermutedDimsArray)
    return print(io, "TensorAlgebra.PermutedDimsArray(", parent(a), ", ", a.perm, ")")
end
function Base.show(io::IO, mime::MIME"text/plain", a::PermutedDimsArray)
    print(io, "lazily permuted by ", a.perm, " ")
    return show(io, mime, copy(a))
end

SV.isstrided(a::PermutedDimsArray) = SV.isstrided(parent(a))
function SV.StridedView(a::PermutedDimsArray)
    return Base.permutedims(SV.StridedView(parent(a)), a.perm)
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

"""
    PermuteAlgorithm

Supertype of permutation algorithms, passed as the `alg` keyword of [`bipermutedimsconjadd!`](@ref).
The permute, matricize and unmatricize functions built on it pass the keyword through. A new
algorithm implements `bipermutedimsconjadd!` with the algorithm as its first argument.
"""
abstract type PermuteAlgorithm <: AbstractAlgorithm end

"""
    DefaultPermuteAlgorithm()

Placeholder for the default permutation algorithm of the operands, which
[`TensorAlgebra.select_algorithm`](@ref) replaces with the algorithm that
[`TensorAlgebra.default_algorithm`](@ref) chooses before permuting.
"""
struct DefaultPermuteAlgorithm <: PermuteAlgorithm end

"""
    NativePermute()

Permute with TensorAlgebra's own implementation, which works for any `AbstractArray`. The default
algorithm unless an array type chooses another one.
"""
struct NativePermute <: PermuteAlgorithm end

"""
    TensorOperationsPermute(; backend = nothing)

Permute using TensorOperations' `tensoradd!`, with `backend` selecting its kernel. A `nothing`
backend uses TensorOperations' default. Only usable with TensorOperations loaded.
"""
Base.@kwdef struct TensorOperationsPermute{Backend} <: PermuteAlgorithm
    backend::Backend = nothing
end

function default_algorithm(::typeof(bipermutedimsconjadd!), ::Type{<:Tuple{Any, Any}})
    return NativePermute()
end
function select_algorithm(
        ::typeof(bipermutedimsconjadd!), ::DefaultPermuteAlgorithm, args::Tuple
    )
    return default_algorithm(bipermutedimsconjadd!, args)
end

"""
    bipermutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α, β; alg = nothing
    ) -> dest
    bipermutedimsconjadd!(
        alg::PermuteAlgorithm, dest, isconj::Bool, src, perm_codomain, perm_domain, α, β
    ) -> dest

[`bipermutedimsopadd!`](@ref) with `op = isconj ? conj : identity`, using the
[`PermuteAlgorithm`](@ref) `alg`, selected by [`TensorAlgebra.select_algorithm`](@ref). A new
algorithm overloads the second form.
"""
function bipermutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number;
        alg = nothing
    )
    algorithm = select_algorithm(bipermutedimsconjadd!, alg, (dest, src))
    return bipermutedimsconjadd!(
        algorithm, dest, isconj, src, perm_codomain, perm_domain, α, β
    )
end
# Forwards to the `op` form, which downstream packages overload. Move the implementation here in
# the next breaking release.
function bipermutedimsconjadd!(
        ::NativePermute,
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

# Absorbs the lazy permutation `perm` of `src` into the permutations of the call.
function bipermutedimsopadd_permuted!(
        dest, op, src, perm, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsconjadd!(
        dest, isopconj(op), src,
        map(j -> perm[j], perm_codomain), map(j -> perm[j], perm_domain),
        α, β
    )
end
function bipermutedimsopadd!(
        dest, op, src::PermutedDimsArray, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsopadd_permuted!(
        dest, op, parent(src), src.perm, perm_codomain, perm_domain, α, β
    )
end
function bipermutedimsopadd!(
        dest, op, src::PermutedDims, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsopadd_permuted!(
        dest, op, parent(src), src.perm, perm_codomain, perm_domain, α, β
    )
end
function bipermutedimsopadd!(
        dest, op, src::Base.PermutedDimsArray{<:Any, <:Any, perm},
        perm_codomain, perm_domain, α::Number, β::Number
    ) where {perm}
    return bipermutedimsopadd_permuted!(
        dest, op, parent(src), perm, perm_codomain, perm_domain, α, β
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
function permutedimsconjadd!(dest, isconj::Bool, src, perm, α::Number, β::Number; kwargs...)
    return bipermutedimsconjadd!(dest, isconj, src, perm, (), α, β; kwargs...)
end
function permutedimsconjadd!(
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number; kwargs...
    )
    return bipermutedimsconjadd!(
        dest, isconj, src, perm_codomain, perm_domain, α, β; kwargs...
    )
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
        dest, src, perm, α::Number, β::Number; kwargs...
    )
    return permutedimsconjadd!(dest, false, src, perm, α, β; kwargs...)
end
function permutedimsadd!(
        dest, src, perm_codomain, perm_domain, α::Number, β::Number; kwargs...
    )
    return permutedimsconjadd!(
        dest,
        false,
        src,
        perm_codomain,
        perm_domain,
        α,
        β;
        kwargs...
    )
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
function permutedimsconj!(dest, isconj::Bool, src, perm; kwargs...)
    return bipermutedimsconjadd!(dest, isconj, src, perm, (), true, false; kwargs...)
end
function permutedimsconj!(dest, isconj::Bool, src, perm_codomain, perm_domain; kwargs...)
    return bipermutedimsconjadd!(
        dest, isconj, src, perm_codomain, perm_domain, true, false; kwargs...
    )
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
function permutedims!(dest, a, perm; kwargs...)
    return bipermutedimsconjadd!(dest, false, a, perm, (), true, false; kwargs...)
end
function permutedims!(dest, a, perm_codomain, perm_domain; kwargs...)
    return bipermutedimsconjadd!(
        dest, false, a, perm_codomain, perm_domain, true, false; kwargs...
    )
end

"""
    TensorAlgebra.permutedims(a, perm)
    TensorAlgebra.permutedims(a, perm_codomain, perm_domain)

Out-of-place permutation of `a`. A flat `perm` gives an all-codomain result, and a permutation
split into `perm_codomain` and `perm_domain` also splits the result. A dense operand ignores the
split and stores the result flat.
"""
function permutedims(a, perm; kwargs...)
    return bipermutedims(a, perm, (); kwargs...)
end
function permutedims(a, perm_codomain, perm_domain; kwargs...)
    return bipermutedims(a, perm_codomain, perm_domain; kwargs...)
end
