"""
    ConjArray(a)

Lazy conjugate of `a`, constructed by [`conjed`](@ref). Its axes are the conjugated (dualized)
axes of `a` and its elements are the conjugated elements of `a`. Permuting, matricizing or
contracting it does not materialize the conjugate. Scalar indexing is disallowed. `a` need not
be an `AbstractArray`, so a `TensorMap` can be wrapped too.
"""
struct ConjArray{T, N, P} <: AbstractArray{T, N}
    parent::P
end
ConjArray(a) = ConjArray{eltype(a), ndims(a), typeof(a)}(a)

"""
    conjed(a)

Lazy conjugate of `a`, returning a [`ConjArray`](@ref). `conjed(conjed(a))` returns `a`. The
conjugate of a [`TensorAlgebra.PermutedDimsArray`](@ref) goes inside the permutation.
"""
conjed(a) = ConjArray(a)
conjed(a::ConjArray) = parent(a)
conjed(a::PermutedDimsArray) = PermutedDimsArray(conjed(parent(a)), a.perm)

Base.parent(a::ConjArray) = a.parent
Base.dataids(a::ConjArray{<:Any, <:Any, <:AbstractArray}) = Base.dataids(parent(a))

Base.axes(a::ConjArray) = map(conj, axes(parent(a)))
Base.size(a::ConjArray) = size(parent(a))
# Lets `_broadcasted_flat` flatten a `ConjArray` into a conjugate of the flattened parent.
Base.IndexStyle(::Type{<:ConjArray{<:Any, <:Any, P}}) where {P} = IndexStyle(P)
Base.vec(a::ConjArray) = conjed(vec(parent(a)))

function Base.getindex(a::ConjArray, I::Int...)
    return throw(
        ArgumentError(
            "scalar indexing of a lazy `ConjArray` is disallowed, materialize it with `copy` first"
        )
    )
end
function Base.setindex!(a::ConjArray, value, I::Int...)
    return throw(
        ArgumentError(
            "scalar indexing of a lazy `ConjArray` is disallowed, write the whole array with `copyto!`"
        )
    )
end

function Base.similar(a::ConjArray, ::Type{T}, dims::Dims) where {T}
    return similar(parent(a), T, dims)
end
function Base.similar(
        a::ConjArray, ::Type{T}, ax::Tuple{AbstractUnitRange, Vararg{AbstractUnitRange}}
    ) where {T}
    return similar(parent(a), T, ax)
end
# Resolve the ambiguities with Base's
# `similar(::AbstractArray, ::Type, ::Tuple{Union{Integer, R}, Vararg{Union{Integer, R}}})`, which
# Julia 1.13 and later define for both `R = OneTo` and `R = AbstractOneTo`.
function Base.similar(
        a::ConjArray, ::Type{T}, ax::Tuple{Base.OneTo, Vararg{Base.OneTo}}
    ) where {T}
    return similar(parent(a), T, ax)
end
@static if isdefined(Base, :AbstractOneTo)
    function Base.similar(
            a::ConjArray, ::Type{T}, ax::Tuple{Base.AbstractOneTo, Vararg{Base.AbstractOneTo}}
        ) where {T}
        return similar(parent(a), T, ax)
    end
end

# Materialize as the eager `conj.(a)`, so array types with their own `conj` (graded fermion signs)
# agree.
Base.copy(a::ConjArray) = copy(ConjBroadcasted(parent(a)))
Base.Array{T, N}(a::ConjArray{<:Any, N}) where {T, N} = convert(Array{T, N}, copy(a))
# Base `collect` iterates elements, which scalar indexing disallows.
Base.collect(a::ConjArray) = Array(a)
Base.conj(a::ConjArray) = parent(a)

function Base.copyto!(dest::AbstractArray, src::ConjArray)
    return permutedimsconjadd!(
        dest,
        true,
        parent(src),
        ntuple(identity, ndims(src)),
        true,
        false
    )
end
function Base.copyto!(dest::ConjArray, src::AbstractArray)
    permutedimsconjadd!(parent(dest), true, src, ntuple(identity, ndims(src)), true, false)
    return dest
end
function Base.copyto!(dest::ConjArray, src::ConjArray)
    copyto!(parent(dest), parent(src))
    return dest
end
# Assumes `conj` acts elementwise on the stored data. An array type whose `conj` carries signs
# (fermionic graded arrays) overloads this for a `ConjArray` of itself.
function Base.fill!(a::ConjArray, value)
    fill!(parent(a), conj(value))
    return a
end

# A lazy broadcast to reduce over, since Base's multi-array `mapreduce` allocates the mapped array.
# Flattened when possible, since Base reduces a multidimensional `Broadcasted` with Cartesian
# indexing, which is several times slower.
function _broadcasted_flat(f, a, b)
    if IndexStyle(a, b) isa IndexLinear
        a, b = vec(a), vec(b)
    end
    a′, b′ = to_base_permuteddimsarray(a), to_base_permuteddimsarray(b)
    return Broadcast.instantiate(Broadcast.broadcasted(f, a′, b′))
end

# `==` with a lazy wrapper compares through the wrappers' broadcasts, so it follows the same
# unwrapping rules and never indexes a wrapper. An array type whose `conj` carries signs (fermionic
# graded arrays) overloads `==` and `dot` for a `ConjArray` of itself.
function _equals(a, b)
    axes(a) == axes(b) || return false
    return reduce(&, _broadcasted_flat(==, a, b); init = true)
end
_equals(a::ConjArray, b::ConjArray) = parent(a) == parent(b)
for T in (:ConjArray, :PermutedDimsArray)
    @eval begin
        Base.:(==)(a::$T, b::AbstractArray) = _equals(a, b)
        # TODO: Change to `_equals(a, b)` in the next breaking release. The swap is kept for
        # backwards compatibility, since older downstream versions overload `==` only with the
        # wrapper first.
        Base.:(==)(a::AbstractArray, b::$T) = b == a
    end
    for S in (:ConjArray, :PermutedDimsArray)
        @eval Base.:(==)(a::$T, b::$S) = _equals(a, b)
    end
end
LinearAlgebra.norm(a::ConjArray, p::Real = 2) = LinearAlgebra.norm(parent(a), p)
Base.iszero(a::ConjArray) = iszero(parent(a))
# `dot(conj(a), conj(b)) == dot(b, a)`, note the swapped arguments.
function LinearAlgebra.dot(a::ConjArray, b::ConjArray)
    return LinearAlgebra.dot(parent(b), parent(a))
end
LinearAlgebra.dot(a::ConjArray, b::AbstractArray) = _dot_conj(parent(a), b)
# TODO: Change to `conj(_dot_conj(parent(b), a))` in the next breaking release. The swap is kept
# for backwards compatibility, since older downstream versions overload `dot` only with the
# wrapper first.
LinearAlgebra.dot(a::AbstractArray, b::ConjArray) = conj(LinearAlgebra.dot(b, a))
# Only needed to resolve the ambiguities between `dot(::ConjArray, ::AbstractArray)` and
# `dot(::AbstractArray, ::ConjArray)` above and LinearAlgebra's `dot(::AbstractMatrix, ::Diagonal)`
# and `dot(::Diagonal, ::AbstractMatrix)`.
function LinearAlgebra.dot(a::ConjArray{<:Any, 2}, b::LinearAlgebra.Diagonal)
    return _dot_conj(parent(a), b)
end
function LinearAlgebra.dot(a::LinearAlgebra.Diagonal, b::ConjArray{<:Any, 2})
    return conj(LinearAlgebra.dot(b, a))
end

# The unconjugated product `sum(a .* b)`, BLAS `dotu`.
function _dot_conj(a, b)
    size(a) == size(b) || throw(
        DimensionMismatch(lazy"dot product arguments have sizes $(size(a)) and $(size(b))")
    )
    # Reaches BLAS `dot`/`dotu` on CPU and CUBLAS on CUDA. For other element types `*` falls back
    # to a scalar loop, and for nested arrays `transpose` would also transpose the elements.
    if a isa DenseArray{<:LinearAlgebra.BlasFloat} && b isa DenseArray{eltype(a)}
        return transpose(vec(a)) * vec(b)
    end
    return sum(_broadcasted_flat(*, a, b))
end

# Assumes `conj` acts elementwise on the stored data. An array type whose `conj` carries signs
# (fermionic graded arrays) overloads this for a `ConjArray` of itself.
function Base.mapreduce(f, op, a::ConjArray; kwargs...)
    return mapreduce(f ∘ conj, op, parent(a); kwargs...)
end
Base.permutedims(a::ConjArray, perm) = TensorAlgebra.permutedims(a, perm)

Base.show(io::IO, a::ConjArray) = print(io, "conjed(", parent(a), ")")
function Base.show(io::IO, mime::MIME"text/plain", a::ConjArray)
    print(io, "conjed of ")
    return show(io, mime, copy(a))
end

Base.Broadcast.broadcastable(a::ConjArray) = Base.Broadcast.broadcasted(conj, parent(a))
function Base.Broadcast.BroadcastStyle(::Type{<:ConjArray{<:Any, <:Any, P}}) where {P}
    return Base.Broadcast.BroadcastStyle(P)
end

linearbroadcasted(::typeof(conj), a::ConjArray) = parent(a)

_unwrap_conj(isconj::Bool, a) = (isconj, a)
_unwrap_conj(isconj::Bool, a::ConjArray) = (!isconj, parent(a))

_unwrap_permconj(op, a, perm) = _unwrap_permconj(isopconj(op), a, perm)
_unwrap_permconj(isconj::Bool, a, perm) = (isconj, a, perm)
function _unwrap_permconj(isconj::Bool, a::ConjArray, perm)
    return _unwrap_permconj(!isconj, parent(a), perm)
end
for T in (:PermutedDimsArray, :PermutedDims)
    @eval function _unwrap_permconj(isconj::Bool, a::$T, perm)
        return _unwrap_permconj(isconj, parent(a), map(j -> a.perm[j], Tuple(perm)))
    end
end
function _unwrap_permconj(
        isconj::Bool, a::Base.PermutedDimsArray{<:Any, <:Any, aperm}, perm
    ) where {aperm}
    return _unwrap_permconj(isconj, parent(a), map(j -> aperm[j], Tuple(perm)))
end

_unwrap_permconjs() = ()
function _unwrap_permconjs(flag, a, perm, rest...)
    return (_unwrap_permconj(flag, a, perm), _unwrap_permconjs(rest...)...)
end
function _unwrap_permconjs(args...)
    return throw(
        ArgumentError("expected the inputs as triples, got $(length(args)) left over")
    )
end

# Each lazy conjugate is unwrapped on whichever of the `op` or `conj` names holds the generic
# implementation, so the other name reaches it through its forward.
function bipermutedimsopadd!(
        dest, op, src::ConjArray, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsconjadd!(
        dest, !isopconj(op), parent(src), perm_codomain, perm_domain, α, β
    )
end
function bipermutedimsconj(
        isconj::Bool, src::ConjArray, perm_codomain, perm_domain; kwargs...
    )
    return bipermutedimsconj(!isconj, parent(src), perm_codomain, perm_domain; kwargs...)
end
function bipermutedimsconjscale(
        isconj::Bool, src::ConjArray, perm_codomain, perm_domain, α::Number; kwargs...
    )
    return bipermutedimsconjscale(
        !isconj, parent(src), perm_codomain, perm_domain, α; kwargs...
    )
end
function bipermutedimsconjadd(
        b, isconj::Bool, src::ConjArray, perm_codomain, perm_domain, α::Number, β::Number;
        kwargs...
    )
    return bipermutedimsconjadd(
        b, !isconj, parent(src), perm_codomain, perm_domain, α, β; kwargs...
    )
end

function matricizeconj(isconj::Bool, a::ConjArray, perm_codomain, perm_domain; kwargs...)
    return matricizeconj(!isconj, parent(a), perm_codomain, perm_domain; kwargs...)
end
function matricizeopcopy(op, a::ConjArray, perm_codomain, perm_domain; kwargs...)
    return matricizeconjcopy(
        !isopconj(op), parent(a), perm_codomain, perm_domain; kwargs...
    )
end
