# Unlike `Base.cat`, the destination is chosen from all inputs. A backend customizes allocation by
# overloading `cat_similar` on `cat_style`, and placement by overloading `concatenatepermconj!`.

import Base.Broadcast as BC
using Base: promote_eltypeof

function cat_axis(
        a1::AbstractUnitRange, a2::AbstractUnitRange, a_rest::AbstractUnitRange...
    )
    return cat_axis(cat_axis(a1, a2), a_rest...)
end
function cat_axis(a1::AbstractUnitRange, a2::AbstractUnitRange)
    first(a1) == first(a2) == 1 || throw(ArgumentError("Concatenated axes must start at 1"))
    return Base.OneTo(length(a1) + length(a2))
end

cat_ndims(dims, as::AbstractArray...) = cat_ndims(Val(dims), as...)
function cat_ndims(dims::Val, as::AbstractArray...)
    return max(maximum(unval(dims)), maximum(ndims, as))
end

cat_axes(dims, as::AbstractArray...) = cat_axes(Val(dims), as...)
function cat_axes(dims::Val, a::AbstractArray, as::AbstractArray...)
    return ntuple(cat_ndims(dims, a, as...)) do dim
        return if dim in unval(dims)
            cat_axis(map(Base.Fix2(axes, dim), (a, as...))...)
        else
            axes(a, dim)
        end
    end
end

function cat_style(dims, as::AbstractArray...)
    N = cat_ndims(dims, as...)
    return typeof(BC.combine_styles(as...))(Val(N))
end

# Default destination: reuse broadcast's `similar` for the style by wrapping in a `Broadcasted`.
function cat_similar(style, ::Type{T}, ax, args...) where {T}
    return similar(BC.Broadcasted(style, identity, args, ax), T)
end

concatenate(dims, args...) = concatenate(Val(dims), args...)
function concatenate(dims::Val, args...)
    permconj_args = map(a -> _unwrap_permconj(false, a, ntuple(identity, ndims(a))), args)
    dest = allocate_output(concatenatepermconj, dims, TupleTools.vcat(permconj_args...)...)
    return concatenate!(dest, dims, args...)
end

dims2cat(dims) = dims2cat(Val(dims))
function dims2cat(dims::Val)
    d = unval(dims)
    if any(≤(0), d)
        throw(ArgumentError("All cat dimensions must be positive integers, but got $d"))
    end
    return ntuple(in(d), maximum(d))
end

# Lazy conjugates and permutations of the inputs become their conjugation flags and
# permutations, so an overload of `concatenatepermconj!` sees the unwrapped arrays.
function concatenate!(dest, dims, args...)
    permconj_args = map(a -> _unwrap_permconj(false, a, ntuple(identity, ndims(a))), args)
    return concatenatepermconj!(dest, dims, TupleTools.vcat(permconj_args...)...)
end

"""
    concatenatepermconj!(dest, dims, isconj₁, a₁, perm₁, isconj₂, a₂, perm₂, ...) -> dest

Concatenate `a₁, a₂, …` into `dest` along the dimensions `dims`, after permuting each `aᵢ` by
`permᵢ` and conjugating it if `isconjᵢ`. `dims` are dimensions of `dest`, so of the permuted
inputs. Along several dimensions the inputs are placed block-diagonally and the rest of `dest` is
zeroed.

Overload this, dispatching on `dest`, to customize concatenation. `concatenate!` and
[`concatenatepermop!`](@ref) call it.
"""
function concatenatepermconj!(dest, dims, args...)
    check_triples(args)
    catdims = dims2cat(dims)
    count(!iszero, catdims)::Int > 1 && zero!(dest)
    return _concatenatepermconj!(dest, catdims, ntuple(zero, ndims(dest)), args...)
end
_concatenatepermconj!(dest, catdims, offsets) = dest
function _concatenatepermconj!(dest, catdims, offsets, isconj::Bool, a, perm, rest...)
    ndims(a) == length(perm) == ndims(dest) || throw(
        DimensionMismatch(
            "each input and its permutation need the destination's $(ndims(dest)) " *
                "dimensions, got an input with $(ndims(a)) and a permutation of length " *
                "$(length(perm))"
        )
    )
    iscat(d) = d ≤ length(catdims) && catdims[d]
    inds = ntuple(ndims(dest)) do d
        return iscat(d) ? offsets[d] .+ axes(a, perm[d]) : axes(dest, d)
    end
    permutedimsconjadd!(view(dest, inds...), isconj, a, perm, true, false)
    newoffsets = ntuple(ndims(dest)) do d
        return iscat(d) ? offsets[d] + size(a, perm[d]) : offsets[d]
    end
    return _concatenatepermconj!(dest, catdims, newoffsets, rest...)
end

"""
    concatenatepermop!(dest, dims, op₁, a₁, perm₁, op₂, a₂, perm₂, ...) -> dest

Like [`concatenatepermconj!`](@ref), with each conjugation given as an `op` that is `identity`
or `conj`.
"""
function concatenatepermop!(dest, dims, args...)
    check_triples(args)
    permconj_args = map(_group_permconj(args...)) do (op, a, perm)
        return _unwrap_permconj(isopconj(op), a, perm)
    end
    return concatenatepermconj!(dest, dims, TupleTools.vcat(permconj_args...)...)
end

function check_triples(args)
    iszero(length(args) % 3) && return nothing
    return throw(
        ArgumentError("expected the inputs as triples, got $(length(args)) arguments")
    )
end

_group_permconj() = ()
_group_permconj(x, y, z, rest...) = ((x, y, z), _group_permconj(rest...)...)

"""
    concatenatepermconj(dims, isconj₁, a₁, perm₁, isconj₂, a₂, perm₂, ...)
    concatenatepermop(dims, op₁, a₁, perm₁, op₂, a₂, perm₂, ...)

Allocating forms of [`concatenatepermconj!`](@ref) and [`concatenatepermop!`](@ref). The
destination is chosen from all inputs, as for `concatenate`.
"""
concatenatepermconj(dims, args...) = concatenatepermconj(Val(dims), args...)
function concatenatepermconj(dims::Val, args...)
    check_triples(args)
    permconj_args =
        TupleTools.vcat(map(t -> _unwrap_permconj(t...), _group_permconj(args...))...)
    dest = allocate_output(concatenatepermconj, dims, permconj_args...)
    return concatenatepermconj!(dest, dims, permconj_args...)
end
function allocate_output(::typeof(concatenatepermconj), dims::Val, args...)
    as = map(t -> t[2], _group_permconj(args...))
    # The lazily permuted and conjugated inputs give the axes of the result.
    as_permconj = map(_group_permconj(args...)) do (isconj, a, perm)
        a_perm = permuteddims(a, perm)
        return isconj ? conjed(a_perm) : a_perm
    end
    style = cat_style(dims, as...)
    return cat_similar(
        style, promote_eltypeof(as...), cat_axes(dims, as_permconj...), as...
    )
end
function concatenatepermop(dims, args...)
    check_triples(args)
    permconj_args =
        map(((op, a, perm),) -> (isopconj(op), a, perm), _group_permconj(args...))
    return concatenatepermconj(dims, TupleTools.vcat(permconj_args...)...)
end
