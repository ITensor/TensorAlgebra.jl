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
    return Broadcast.instantiate(Broadcast.broadcasted(f, a, b))
end

# Whether BLAS can read `a` as one vector with a single stride. Restricted to CPU memory, since a
# GPU array is a `DenseArray` too.
_isblasvector(a::SV.StridedView) = false
function _isblasvector(
        a::SV.StridedView{
            <:LinearAlgebra.BlasFloat, <:Any,
            <:(@static isdefined(Core, :Memory) ? Union{Array, Memory} : Array),
            typeof(identity),
        }
    )
    next_stride = nothing
    for (n, s) in zip(size(a), strides(a))
        n == 1 && continue
        isnothing(next_stride) || s == next_stride || return false
        next_stride = n * s
    end
    return true
end

# `==` and `dot` with one lazy operand assume `conj` acts elementwise on the stored data. An array
# type whose `conj` carries signs (fermionic graded arrays) overloads them for a `ConjArray` of
# itself.
Base.:(==)(a::ConjArray, b::ConjArray) = parent(a) == parent(b)
function Base.:(==)(a::ConjArray, b::AbstractArray)
    axes(a) == axes(b) || return false
    return reduce(&, _broadcasted_flat((x, y) -> conj(x) == y, parent(a), b); init = true)
end
Base.:(==)(a::AbstractArray, b::ConjArray) = b == a
LinearAlgebra.norm(a::ConjArray, p::Real = 2) = LinearAlgebra.norm(parent(a), p)
Base.iszero(a::ConjArray) = iszero(parent(a))
# `dot(conj(a), conj(b)) == dot(b, a)`, note the swapped arguments.
function LinearAlgebra.dot(a::ConjArray, b::ConjArray)
    return LinearAlgebra.dot(parent(b), parent(a))
end
LinearAlgebra.dot(a::ConjArray, b::AbstractArray) = _dot_conj(parent(a), b)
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
    if SV.isstrided(a) && SV.isstrided(b)
        a′, b′ = SV.StridedView(a), SV.StridedView(b)
        if eltype(a′) == eltype(b′) && _isblasvector(a′) && _isblasvector(b′)
            return _dot_conj_strided(a′, b′)
        end
    end
    return _dot_conj_generic(a, b)
end
function _dot_conj_strided(
        a::SV.StridedView{T},
        b::SV.StridedView{T}
    ) where {T <: LinearAlgebra.BlasReal}
    return LinearAlgebra.BLAS.dot(a, b)
end
function _dot_conj_strided(
        a::SV.StridedView{T},
        b::SV.StridedView{T}
    ) where {T <: LinearAlgebra.BlasComplex}
    return LinearAlgebra.BLAS.dotu(a, b)
end
_dot_conj_generic(a, b) = sum(_broadcasted_flat(*, a, b))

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
