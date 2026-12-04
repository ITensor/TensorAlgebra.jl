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

Lazy conjugate of `a`, returning a [`ConjArray`](@ref). `conjed(conjed(a))` returns `a`.
"""
conjed(a) = ConjArray(a)
conjed(a::ConjArray) = parent(a)

# The non-allocating `==` and `dot` with one lazy operand assume `conj` acts elementwise on the
# stored data, so they are defined only for a dense parent. For a graded array, conjugation also
# dualizes the axes and can carry fermion signs, so the generic methods materialize the conjugate
# instead.
const ConjDenseArray{T, N, P <: DenseArray{T, N}} = ConjArray{T, N, P}

Base.parent(a::ConjArray) = a.parent

Base.axes(a::ConjArray) = map(conj, axes(parent(a)))
Base.size(a::ConjArray) = size(parent(a))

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
# Resolves the ambiguity with Base's
# `similar(::AbstractArray, ::Type, ::Tuple{Union{Integer, OneTo}, Vararg{Union{Integer, OneTo}}})`.
function Base.similar(
        a::ConjArray, ::Type{T}, ax::Tuple{Base.OneTo, Vararg{Base.OneTo}}
    ) where {T}
    return similar(parent(a), T, ax)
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

Base.:(==)(a::ConjArray, b::ConjArray) = parent(a) == parent(b)
Base.:(==)(a::ConjArray, b::AbstractArray) = copy(a) == b
Base.:(==)(a::AbstractArray, b::ConjArray) = a == copy(b)
function Base.:(==)(a::ConjDenseArray, b::DenseArray)
    axes(a) == axes(b) || return false
    return mapreduce((x, y) -> conj(x) == y, &, parent(a), b; init = true)
end
Base.:(==)(a::DenseArray, b::ConjDenseArray) = b == a
LinearAlgebra.norm(a::ConjArray, p::Real = 2) = LinearAlgebra.norm(parent(a), p)
Base.iszero(a::ConjArray) = iszero(parent(a))
function LinearAlgebra.dot(a::ConjArray, b::ConjArray)
    return conj(LinearAlgebra.dot(parent(a), parent(b)))
end
LinearAlgebra.dot(a::ConjArray, b::AbstractArray) = LinearAlgebra.dot(copy(a), b)
LinearAlgebra.dot(a::AbstractArray, b::ConjArray) = LinearAlgebra.dot(a, copy(b))
# Only needed to resolve the ambiguities between `dot(::ConjArray, ::AbstractArray)` and
# `dot(::AbstractArray, ::ConjArray)` above and LinearAlgebra's `dot(::AbstractMatrix, ::Diagonal)`
# and `dot(::Diagonal, ::AbstractMatrix)`.
function LinearAlgebra.dot(a::ConjArray{<:Any, 2}, b::LinearAlgebra.Diagonal)
    return LinearAlgebra.dot(copy(a), b)
end
function LinearAlgebra.dot(a::LinearAlgebra.Diagonal, b::ConjArray{<:Any, 2})
    return LinearAlgebra.dot(a, copy(b))
end
LinearAlgebra.dot(a::ConjDenseArray, b::DenseArray) = transpose(vec(parent(a))) * vec(b)
LinearAlgebra.dot(a::DenseArray, b::ConjDenseArray) = conj(LinearAlgebra.dot(b, a))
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

# Each lazy conjugate is unwrapped on whichever of the `op` or `conj` names holds the generic
# implementation, so the other name reaches it through its forward.
function bipermutedimsopadd!(
        dest, op, src::ConjArray, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsconjadd!(
        dest, !isopconj(op), parent(src), perm_codomain, perm_domain, α, β
    )
end
function bipermutedimsconj(isconj::Bool, src::ConjArray, perm_codomain, perm_domain)
    return bipermutedimsconj(!isconj, parent(src), perm_codomain, perm_domain)
end
function bipermutedimsconjscale(
        isconj::Bool, src::ConjArray, perm_codomain, perm_domain, α::Number
    )
    return bipermutedimsconjscale(!isconj, parent(src), perm_codomain, perm_domain, α)
end
function bipermutedimsconjadd(
        b, isconj::Bool, src::ConjArray, perm_codomain, perm_domain, α::Number, β::Number
    )
    return bipermutedimsconjadd(b, !isconj, parent(src), perm_codomain, perm_domain, α, β)
end

function matricizeconj(isconj::Bool, a::ConjArray, perm_codomain, perm_domain)
    return matricizeconj(!isconj, parent(a), perm_codomain, perm_domain)
end
function matricizeopcopy(op, a::ConjArray, perm_codomain, perm_domain)
    return matricizeconjcopy(!isopconj(op), parent(a), perm_codomain, perm_domain)
end
