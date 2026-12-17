using LinearAlgebra: Diagonal

# =======================================  misc  ========================================

"""
    TensorAlgebra.trivialrange(R::Type{<:AbstractUnitRange}[, n::Integer])
    TensorAlgebra.trivialrange(r::AbstractUnitRange[, n::Integer])

Return the identity range for fusing ranges of type `R`: a one-dimensional range
`t` for which fusing `t` with any other range of the same family leaves that range
unchanged. Defaults to `Base.OneTo(1)`, and for a graded range it is a charge-0
one-dimensional sector.

With a length `n`, return the `n`-dimensional analogue: `n` copies of the identity
range stacked into one range (for a graded range, a charge-0 sector of dimension `n`).
"""
trivialrange(r::AbstractUnitRange) = trivialrange(typeof(r))
trivialrange(::Type{<:AbstractUnitRange}) = Base.OneTo(1)
trivialrange(r::AbstractUnitRange, n::Integer) = trivialrange(typeof(r), n)
trivialrange(::Type{<:AbstractUnitRange}, n::Integer) = Base.OneTo(n)

"""
    permutedimsop(op, src, perm) -> dest
    permutedimsop(op, src, perm_codomain, perm_domain) -> dest

Return `op.(permutedims(src, perm))` in new storage, where `op` is `identity` or `conj`. A flat
`perm` gives an all-codomain result, and with `perm_codomain` and `perm_domain` the dimensions
`perm_codomain` are in the codomain and `perm_domain` in the domain.
"""
permutedimsop(op, src, perm) = permutedimsconj(isopconj(op), src, perm)
function permutedimsop(op, src, perm_codomain, perm_domain)
    return permutedimsconj(isopconj(op), src, perm_codomain, perm_domain)
end

"""
    permutedimsconj(isconj::Bool, src, perm) -> dest
    permutedimsconj(isconj::Bool, src, perm_codomain, perm_domain) -> dest

[`permutedimsop`](@ref) with `op = isconj ? conj : identity`.
"""
function permutedimsconj(isconj::Bool, src, perm; kwargs...)
    return bipermutedimsconj(isconj, src, perm, (); kwargs...)
end
function permutedimsconj(isconj::Bool, src, perm_codomain, perm_domain; kwargs...)
    return bipermutedimsconj(isconj, src, perm_codomain, perm_domain; kwargs...)
end

"""
    allocate_output(f, args...; allocator = TensorAlgebra.DefaultAllocator())

Allocate the destination that `f` writes its result into when called with `args`, with its
storage from `allocator` through [`similar_map`](@ref).
"""
function allocate_output end

"""
    bipermutedims(a, perm_codomain, perm_domain)

Return `permutedims(a, (perm_codomain..., perm_domain...))` in new storage, with the
dimensions `perm_codomain` in the codomain and `perm_domain` in the domain.
"""
function bipermutedims(a, perm1, perm2; kwargs...)
    return bipermutedimsconj(false, a, perm1, perm2; kwargs...)
end

"""
    bipermutedims!(dest, a, perm_codomain, perm_domain)

In-place counterpart of [`bipermutedims`](@ref): write the permuted `a` into `dest`.
"""
function bipermutedims!(a_dest, a_src, perm1, perm2; kwargs...)
    return bipermutedimsconjadd!(a_dest, false, a_src, perm1, perm2, true, false; kwargs...)
end

"""
    bipermutedimsadd!(dest, src, perm_codomain, perm_domain, α, β) -> dest

`dest = β * dest + α * permutedims(src, (perm_codomain..., perm_domain...))`.
"""
function bipermutedimsadd!(
        dest, src, perm_codomain, perm_domain, α::Number, β::Number; kwargs...
    )
    return bipermutedimsconjadd!(
        dest, false, src, perm_codomain, perm_domain, α, β; kwargs...
    )
end

"""
    bipermutedimsop(op, a, perm_codomain, perm_domain)

Return `op.(permutedims(a, (perm_codomain..., perm_domain...)))` in new storage, where `op` is
`identity` or `conj`, with the dimensions `perm_codomain` in the codomain and `perm_domain` in
the domain.
"""
function bipermutedimsop(op, a, perm_codomain, perm_domain)
    return bipermutedimsconj(isopconj(op), a, perm_codomain, perm_domain)
end

"""
    bipermutedimsconj(isconj::Bool, a, perm_codomain, perm_domain) -> dest

[`bipermutedimsop`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconj(
        isconj::Bool, a, perm_codomain, perm_domain;
        allocator = DefaultAllocator(), kwargs...
    )
    # Allocates through the `permutedimsop` key, since registered downstream releases overload it.
    # Forward to `bipermutedimsconjscale` with `α = true` once they overload its key instead.
    dest = allocate_output(
        permutedimsop, conjop(isconj), a, perm_codomain, perm_domain;
        allocator_kwargs(output_allocator(allocator))...
    )
    return bipermutedimsconjadd!(
        dest, isconj, a, perm_codomain, perm_domain, true, false;
        allocator_kwargs(allocator)..., kwargs...
    )
end

"""
    bipermutedimsopscale(op, a, perm_codomain, perm_domain, α) -> dest

Return `α * op.(permutedims(a, (perm_codomain..., perm_domain...)))` in new storage, as in
[`bipermutedimsop`](@ref), with the element type promoted over `α`.
"""
function bipermutedimsopscale(op, a, perm_codomain, perm_domain, α::Number)
    return bipermutedimsconjscale(isopconj(op), a, perm_codomain, perm_domain, α)
end

"""
    bipermutedimsconjscale(isconj::Bool, a, perm_codomain, perm_domain, α) -> dest

[`bipermutedimsopscale`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjscale(
        isconj::Bool, a, perm_codomain, perm_domain, α::Number;
        allocator = DefaultAllocator(), kwargs...
    )
    dest = allocate_output(
        bipermutedimsconjscale, isconj, a, perm_codomain, perm_domain, α;
        allocator_kwargs(output_allocator(allocator))...
    )
    return bipermutedimsconjscale!(
        dest, isconj, a, perm_codomain, perm_domain, α;
        allocator_kwargs(allocator)..., kwargs...
    )
end

"""
    bipermutedimsopscale!(dest, op, a, perm_codomain, perm_domain, α) -> dest

In-place counterpart of [`bipermutedimsopscale`](@ref): write `α * op.(a)` permuted into `dest`.
"""
function bipermutedimsopscale!(dest, op, a, perm_codomain, perm_domain, α::Number)
    return bipermutedimsconjscale!(dest, isopconj(op), a, perm_codomain, perm_domain, α)
end

"""
    bipermutedimsconjscale!(dest, isconj::Bool, a, perm_codomain, perm_domain, α) -> dest

[`bipermutedimsopscale!`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjscale!(
        dest, isconj::Bool, a, perm_codomain, perm_domain, α::Number; kwargs...
    )
    return bipermutedimsconjadd!(
        dest, isconj, a, perm_codomain, perm_domain, α, false; kwargs...
    )
end

function allocate_output(
        ::typeof(bipermutedimsconjscale), isconj::Bool, src, perm_co, perm_do, α;
        allocator = DefaultAllocator()
    )
    T = Base.promote_op(*, typeof(α), eltype(src))
    axes_co = map(i -> conjop(isconj)(axes(src, i)), perm_co)
    axes_do = map(i -> conjop(isconj)(axes(src, i)), perm_do)
    # `similar_map` takes the domain axes un-dualized.
    return similar_map(allocator, src, T, axes_co, conj.(axes_do))
end
# Deprecated keys. `permutedimsop` is still overloaded downstream.
function allocate_output(
        ::typeof(bipermutedimsopscale), op, src, perm_co, perm_do, α; kwargs...
    )
    return allocate_output(
        bipermutedimsconjscale, isopconj(op), src, perm_co, perm_do, α; kwargs...
    )
end
function allocate_output(::typeof(permutedimsop), op, src, perm_co, perm_do; kwargs...)
    return allocate_output(
        bipermutedimsconjscale, isopconj(op), src, perm_co, perm_do, true; kwargs...
    )
end

"""
    bipermutedimsopadd(b, op, a, perm_codomain, perm_domain, α, β) -> dest

Return `β * b + α * op.(permutedims(a, (perm_codomain..., perm_domain...)))` in new storage,
the out-of-place counterpart of [`bipermutedimsopadd!`](@ref), with the element type promoted
over all arguments.
"""
function bipermutedimsopadd(b, op, a, perm_codomain, perm_domain, α::Number, β::Number)
    return bipermutedimsconjadd(b, isopconj(op), a, perm_codomain, perm_domain, α, β)
end

"""
    bipermutedimsconjadd(b, isconj::Bool, a, perm_codomain, perm_domain, α, β) -> dest

[`bipermutedimsopadd`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconjadd(
        b, isconj::Bool, a, perm_codomain, perm_domain, α::Number, β::Number;
        allocator = DefaultAllocator(), kwargs...
    )
    dest = allocate_output(
        bipermutedimsconjadd, b, isconj, a, perm_codomain, perm_domain, α, β;
        allocator_kwargs(output_allocator(allocator))...
    )
    scaleadd!(dest, b, β, false)
    return bipermutedimsconjadd!(
        dest, isconj, a, perm_codomain, perm_domain, α, true;
        allocator_kwargs(allocator)..., kwargs...
    )
end

function allocate_output(
        ::typeof(bipermutedimsconjadd), b, isconj::Bool, a, perm_co, perm_do, α, β;
        allocator = DefaultAllocator()
    )
    T = Base.promote_op(
        +,
        Base.promote_op(*, typeof(β), eltype(b)),
        Base.promote_op(*, typeof(α), eltype(a))
    )
    allocator === DefaultAllocator() && return similar(b, T)
    return similar_map(allocator, b, T, axes(b), ())
end
# Deprecated key.
function allocate_output(
        ::typeof(bipermutedimsopadd), b, op, a, perm_co, perm_do, α, β; kwargs...
    )
    return allocate_output(
        bipermutedimsconjadd, b, isopconj(op), a, perm_co, perm_do, α, β; kwargs...
    )
end

"""
    bipermutedimsop!(dest, op, a, perm_codomain, perm_domain)

In-place counterpart of [`bipermutedimsop`](@ref): write `op.(a)` permuted into `dest`.
"""
function bipermutedimsop!(dest, op, a, perm_codomain, perm_domain)
    return bipermutedimsconj!(dest, isopconj(op), a, perm_codomain, perm_domain)
end

"""
    bipermutedimsconj!(dest, isconj::Bool, a, perm_codomain, perm_domain) -> dest

[`bipermutedimsop!`](@ref) with `op = isconj ? conj : identity`.
"""
function bipermutedimsconj!(dest, isconj::Bool, a, perm_codomain, perm_domain; kwargs...)
    return bipermutedimsconjadd!(
        dest, isconj, a, perm_codomain, perm_domain, true, false; kwargs...
    )
end
function bipermutedims(a, biperm::BiTuple; kwargs...)
    return bipermutedims(a, biperm.t1, biperm.t2; kwargs...)
end
function bipermutedims!(
        a_dest, a_src, biperm::BiTuple; kwargs...
    )
    return bipermutedims!(a_dest, a_src, biperm.t1, biperm.t2; kwargs...)
end

# =====================================  matricize  ========================================

"""
    matricizeop(op, a, perm_codomain, perm_domain) -> m
    matricizeop(op, a, ndims_codomain::Val) -> m

Matricize `op.(a)`, fusing the codomain dimensions `perm_codomain` into rows and the domain
dimensions `perm_domain` into columns. `op` is `identity` or `conj`. The result may share
`a`'s memory.

See also [`matricizeopcopy`](@ref), [`matricizeopview`](@ref) and [`unmatricize`](@ref).
"""
function matricizeop(op, a, perm_codomain, perm_domain)
    return matricizeconj(isopconj(op), a, perm_codomain, perm_domain)
end

"""
    matricizeconj(isconj::Bool, a, perm_codomain, perm_domain) -> m
    matricizeconj(isconj::Bool, a, ndims_codomain::Val) -> m

[`matricizeop`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconj(isconj::Bool, a, perm_codomain, perm_domain; kwargs...)
    check_biperm(a, perm_codomain, perm_domain)
    isoutputview(matricizeconj, isconj, a, perm_codomain, perm_domain) &&
        return matricizeconjview(isconj, a, perm_codomain, perm_domain)
    return matricizeconjcopy(isconj, a, perm_codomain, perm_domain; kwargs...)
end

"""
    matricize(a, perm_codomain, perm_domain) -> m
    matricize(a, ndims_codomain::Val) -> m

[`matricizeop`](@ref) with `op = identity`.
"""
function matricize(a, perm_codomain, perm_domain; kwargs...)
    return matricizeconj(false, a, perm_codomain, perm_domain; kwargs...)
end

function matricize(a, ndims_codomain::Val; kwargs...)
    return matricize(a, identitybiperm(ndims_codomain, Val(ndims(a)))...; kwargs...)
end
function matricizeop(op, a, ndims_codomain::Val)
    return matricizeconj(isopconj(op), a, ndims_codomain)
end
function matricizeconj(isconj::Bool, a, ndims_codomain::Val; kwargs...)
    return matricizeconj(
        isconj, a, identitybiperm(ndims_codomain, Val(ndims(a)))...; kwargs...
    )
end

"""
    matricizeopcopy(op, a, perm_codomain, perm_domain) -> m

Matricize `op.(a)` into new storage that the caller owns. `op` is `identity` or `conj`.
"""
function matricizeopcopy(
        op, a, perm_codomain, perm_domain; allocator = DefaultAllocator(), kwargs...
    )
    check_biperm(a, perm_codomain, perm_domain)
    dest = allocate_output(
        matricizeconj, isopconj(op), a, perm_codomain, perm_domain;
        allocator_kwargs(output_allocator(allocator))...
    )
    return matricizeconj!(
        dest, isopconj(op), a, perm_codomain, perm_domain;
        allocator_kwargs(allocator)..., kwargs...
    )
end

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
"""
    matricizeconjcopy(isconj::Bool, a, perm_codomain, perm_domain) -> m

[`matricizeopcopy`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconjcopy(isconj::Bool, a, perm_codomain, perm_domain; kwargs...)
    return matricizeopcopy(conjop(isconj), a, perm_codomain, perm_domain; kwargs...)
end

"""
    matricizeopview(op, a, perm_codomain, perm_domain) -> m

Matricize `op.(a)` as a matrix sharing `a`'s memory. `op` is `identity` or `conj`. Overload
this for the arguments where [`isoutputview`](@ref) returns `true`.
"""
function matricizeopview(op, a, perm_codomain, perm_domain)
    return throw(MethodError(matricizeopview, (op, a, perm_codomain, perm_domain)))
end

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
"""
    matricizeconjview(isconj::Bool, a, perm_codomain, perm_domain) -> m

[`matricizeopview`](@ref) with `op = isconj ? conj : identity`.
"""
function matricizeconjview(isconj::Bool, a, perm_codomain, perm_domain)
    return matricizeopview(conjop(isconj), a, perm_codomain, perm_domain)
end

"""
    matricizeop!(dest, op, a, perm_codomain, perm_domain) -> dest

Write the matricization of `op.(a)` into the matrix `dest`. `op` is `identity` or `conj`.
"""
function matricizeop!(dest, op, a, perm_codomain, perm_domain)
    return matricizeconj!(dest, isopconj(op), a, perm_codomain, perm_domain)
end

"""
    matricizeconj!(dest, isconj::Bool, a, perm_codomain, perm_domain) -> dest

[`matricizeop!`](@ref) with `op = isconj ? conj : identity`. Overload this together with
[`allocate_output`](@ref), which allocates `dest`.
"""
function matricizeconj!(dest, isconj::Bool, a, perm_codomain, perm_domain; kwargs...)
    return throw(MethodError(matricizeconj!, (dest, isconj, a, perm_codomain, perm_domain)))
end

function allocate_output(
        ::typeof(matricizeconj), isconj::Bool, a, perm_codomain, perm_domain; kwargs...
    )
    return throw(
        MethodError(
            allocate_output,
            (matricizeconj, isconj, a, perm_codomain, perm_domain)
        )
    )
end
# Deprecated key.
function allocate_output(
        ::typeof(matricizeop), op, a, perm_codomain, perm_domain; kwargs...
    )
    return allocate_output(
        matricizeconj, isopconj(op), a, perm_codomain, perm_domain; kwargs...
    )
end

"""
    isoutputview(matricizeop, op, a, perm_codomain, perm_domain) -> Bool

Whether `matricizeop(op, a, perm_codomain, perm_domain)` returns a result sharing memory with
`a`. Defaults to `false`. Overload it together with [`matricizeopview`](@ref), which builds the
view.
"""
function isoutputview(::typeof(matricizeop), op, a, perm_codomain, perm_domain)
    return false
end
# Deprecated alias. Remove in the next breaking release.
const is_output_view = isoutputview

# Forwards to the `op` form, which downstream packages overload. Flip in the next breaking
# release.
function isoutputview(
        ::typeof(matricizeconj), isconj::Bool, a, perm_codomain, perm_domain
    )
    return isoutputview(matricizeop, conjop(isconj), a, perm_codomain, perm_domain)
end

"""
    unmatricize(m, axes_codomain, axes_domain) -> a

Unfold the matrix `m` into an array with axes `(axes_codomain..., conj.(axes_domain)...)`,
undoing [`matricize`](@ref) with the dimensions in order.

See also [`unmatricizeview`](@ref) and [`unmatricizecopy`](@ref).
"""
function unmatricize end

"""
    unmatricizeview(m, axes_codomain, axes_domain) -> a

Unfold the matrix `m` like [`unmatricize`](@ref), as an array sharing `m`'s memory. Overload this
for the arguments where `isoutputview(unmatricize, m, axes_codomain, axes_domain)` returns `true`.
"""
function unmatricizeview(m, axes_codomain, axes_domain)
    return throw(MethodError(unmatricizeview, (m, axes_codomain, axes_domain)))
end

"""
    unmatricizecopy(m, axes_codomain, axes_domain;
                    allocator = TensorAlgebra.DefaultAllocator()) -> a

Unfold the matrix `m` like [`unmatricize`](@ref), into new storage that the caller owns, allocated
from [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator). Customize
it through `allocate_output(unmatricize, m, axes_codomain, axes_domain)`, which allocates the
result, and [`unmatricizeadd!`](@ref), which fills it.
"""
function unmatricizecopy(m, axes_codomain, axes_domain; allocator = DefaultAllocator())
    a = allocate_output(
        unmatricize, m, axes_codomain, axes_domain;
        allocator_kwargs(output_allocator(allocator))...
    )
    return unmatricize!(a, m, Val(length(axes_codomain)); allocator_kwargs(allocator)...)
end

"""
    isoutputview(unmatricize, m, axes_codomain, axes_domain) -> Bool

Whether `m` can be unfolded as a view sharing its memory, built by [`unmatricizeview`](@ref).
Defaults to `false`.
"""
function isoutputview(::typeof(unmatricize), m, axes_codomain, axes_domain)
    return false
end

function allocate_output(
        ::typeof(unmatricize), m::AbstractMatrix, axes_codomain, axes_domain;
        allocator = DefaultAllocator()
    )
    allocator === DefaultAllocator() &&
        return similar(m, eltype(m), (axes_codomain..., conj.(axes_domain)...))
    return similar_map(allocator, m, eltype(m), axes_codomain, axes_domain)
end

"""
    unmatricizeadd!(a_dest, m, perm_codomain, perm_domain, α, β) -> a_dest

`a_dest = β * a_dest + α * a`, where `a` is the array whose matricization with
`(perm_codomain, perm_domain)` is `m`.
"""
function unmatricizeadd!(
        a_dest, m,
        perm_codomain, perm_domain,
        α::Number, β::Number;
        kwargs...
    )
    biperm_src = BiTuple(perm_codomain, perm_domain)
    ndims(a_dest) == length(biperm_src) ||
        throw(ArgumentError("destination does not match permutation"))
    axes_codomain, axes_domain = bipartition(axes(a_dest), biperm_src)
    a_perm = unmatricize(m, axes_codomain, conj.(axes_domain))
    biperm_dest = BiTuple(Tuple(invperm(biperm_src)), Val(length_codomain(biperm_src)))
    return bipermutedimsconjadd!(
        a_dest,
        false,
        a_perm,
        biperm_dest.t1,
        biperm_dest.t2,
        α,
        β;
        kwargs...
    )
end

"""
    unmatricize!(a_dest, m, perm_codomain, perm_domain) -> a_dest
    unmatricize!(a_dest, m, ndims_codomain::Val) -> a_dest

Overwrite `a_dest` with the array whose matricization with `(perm_codomain, perm_domain)` is
`m`.

See also [`unmatricizeadd!`](@ref).
"""
function unmatricize!(a_dest, m, perm_codomain, perm_domain; kwargs...)
    return unmatricizeadd!(a_dest, m, perm_codomain, perm_domain, true, false; kwargs...)
end

function unmatricize!(a_dest, m, ndims_codomain::Val; kwargs...)
    return unmatricize!(
        a_dest, m, identitybiperm(ndims_codomain, Val(ndims(a_dest)))...; kwargs...
    )
end

# ================================  dense (reshape) hooks  ===================================
# A `DenseArray` is matricized as a view: its reshape when the dimensions are already in order and
# there is no `conj`, and the `transpose` of a reshape, or `adjoint` with `conj`, at the swapped
# split. Other arrays are copied by default, since their reshape is a wrapper that `mul!` doesn't
# send to BLAS.
function isoutputview(
        ::typeof(matricizeop), op, a::DenseArray, perm_codomain, perm_domain
    )
    return op === identity && isidentitybiperm(perm_codomain, perm_domain) ||
        isidentitybiperm(perm_domain, perm_codomain)
end
function matricizeopview(op, a::DenseArray, perm_codomain, perm_domain)
    length_codomain = prod(i -> size(a, i), perm_codomain; init = 1)
    length_domain = prod(i -> size(a, i), perm_domain; init = 1)
    op === identity && isidentitybiperm(perm_codomain, perm_domain) &&
        return reshape(a, (length_codomain, length_domain))
    m = reshape(a, (length_domain, length_codomain))
    return isopconj(op) ? adjoint(m) : transpose(m)
end
function allocate_output(
        ::typeof(matricizeconj), isconj::Bool, a::AbstractArray, perm_codomain, perm_domain;
        allocator = DefaultAllocator()
    )
    length_codomain = prod(i -> size(a, i), perm_codomain; init = 1)
    length_domain = prod(i -> size(a, i), perm_domain; init = 1)
    allocator === DefaultAllocator() &&
        return similar(a, eltype(a), (length_codomain, length_domain))
    return similar_map(
        allocator, a, eltype(a), (Base.OneTo(length_codomain),),
        (Base.OneTo(length_domain),)
    )
end
function matricizeconj!(
        dest, isconj::Bool, a::AbstractArray, perm_codomain, perm_domain; kwargs...
    )
    perm = (perm_codomain..., perm_domain...)
    dest_tensor = reshape(dest, map(i -> size(a, i), perm))
    bipermutedimsconjadd!(
        dest_tensor, isconj, a, perm_codomain, perm_domain, true, false; kwargs...
    )
    return dest
end
# `reshape` alone only checks the total length, so it would accept a wrong split.
function check_input(::typeof(unmatricize), m, axes_codomain, axes_domain)
    (
        ndims(m) == 2 &&
            size(m, 1) == prod(length, axes_codomain; init = 1) &&
            size(m, 2) == prod(length, axes_domain; init = 1)
    ) || throw(DimensionMismatch("`unmatricize` axes do not match the matrix size"))
    return nothing
end
function unmatricize(m::AbstractMatrix, axes_codomain, axes_domain)
    check_input(unmatricize, m, axes_codomain, axes_domain)
    return reshape(m, (axes_codomain..., conj.(axes_domain)...))
end
isoutputview(::typeof(unmatricize), m::DenseMatrix, axes_codomain, axes_domain) = true
function unmatricizeview(m::DenseMatrix, axes_codomain, axes_domain)
    return unmatricize(m, axes_codomain, axes_domain)
end
