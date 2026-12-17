"""
    TensorAlgebra.DefaultAllocator()

Allocate with `similar`, with memory managed by Julia's garbage collector. The default of every
`allocator` keyword.
"""
struct DefaultAllocator end

"""
    TensorAlgebra.output_allocator(allocator)

The allocator for the result of an out-of-place operation called with `allocator`, which
itself only provides the operation's temporaries. [`TensorAlgebra.DefaultAllocator`](@ref)
unless `allocator` overloads it, since a result outlives the call and must not use memory that
[`TensorAlgebra.allocator_reset!`](@ref) reuses. Pass
[`TensorAlgebra.temporary_allocator(allocator)`](@ref TensorAlgebra.temporary_allocator) to
get the result from `allocator` too.
"""
output_allocator(allocator) = DefaultAllocator()

struct TemporaryAllocator{Allocator}
    allocator::Allocator
end

"""
    TensorAlgebra.temporary_allocator(allocator)

An allocator for a call whose result is itself a temporary: the result comes from `allocator`,
like the call's temporaries, so it is only valid until `allocator` is reset.
"""
temporary_allocator(allocator) = TemporaryAllocator(allocator)
temporary_allocator(allocator::TemporaryAllocator) = allocator
temporary_allocator(allocator::DefaultAllocator) = allocator

output_allocator(allocator::TemporaryAllocator) = allocator.allocator
function allocator_checkpoint!(allocator::TemporaryAllocator)
    return allocator_checkpoint!(allocator.allocator)
end
function allocator_reset!(allocator::TemporaryAllocator, checkpoint)
    allocator_reset!(allocator.allocator, checkpoint)
    return allocator
end
# Dense storage is what an allocator provides, so an allocator that doesn't provide it for this
# prototype would otherwise be ignored silently.
function similar_map(
        allocator, prototype::DenseArray, ::Type{T},
        axes_codomain::Tuple{Vararg{Base.OneTo}}, axes_domain::Tuple{Vararg{Base.OneTo}}
    ) where {T}
    return throw(
        ArgumentError(
            "`$(typeof(allocator))` is not supported as an allocator for `$(typeof(prototype))`."
        )
    )
end
function similar_map(
        ::DefaultAllocator, prototype::DenseArray, ::Type{T},
        axes_codomain::Tuple{Vararg{Base.OneTo}}, axes_domain::Tuple{Vararg{Base.OneTo}}
    ) where {T}
    return similar_map(prototype, T, axes_codomain, axes_domain)
end

# Restricted to dense storage, a dense prototype with `Base.OneTo` axes, like the methods of
# other allocators, so that it does not compete with array types that take any allocator, such as
# a `TensorMap` built from a dense prototype and space axes.
function similar_map(
        allocator::TemporaryAllocator, prototype::DenseArray, ::Type{T},
        axes_codomain::Tuple{Vararg{Base.OneTo}}, axes_domain::Tuple{Vararg{Base.OneTo}}
    ) where {T}
    return similar_map(allocator.allocator, prototype, T, axes_codomain, axes_domain)
end

"""
    TensorAlgebra.allocator_checkpoint!(allocator) -> checkpoint
    TensorAlgebra.allocator_reset!(allocator, checkpoint)

Record the state of `allocator`, and release the memory it handed out since `checkpoint` was
recorded. Calls nest, and do nothing for an allocator that does not reuse memory.

See also [`TensorAlgebra.checkpoint`](@ref).
"""
allocator_checkpoint!(allocator) = nothing
allocator_reset!(allocator, checkpoint) = allocator
@doc (@doc allocator_checkpoint!) allocator_reset!

"""
    TensorAlgebra.checkpoint(f, allocator)

Call `f()` and release the memory `allocator` handed out during the call, returning the result of
`f()`. Nothing `f` returns may use that memory. Typically used with a `do` block:

```julia
checkpoint(allocator) do
    # allocate temporaries from `allocator`
end
```

The memory is not released if `f` throws, it is released by the next enclosing `checkpoint` or
reset.
"""
function checkpoint(f, allocator)
    cp = allocator_checkpoint!(allocator)
    result = f()
    allocator_reset!(allocator, cp)
    return result
end

# The keyword arguments passing `allocator` on. Empty for the default allocator, so that methods
# without an `allocator` keyword, such as those of registered downstream releases, are still
# reached when no allocator was chosen.
allocator_kwargs(allocator) = (; allocator)
allocator_kwargs(::DefaultAllocator) = (;)

# The allocator passed to TensorOperations for an `allocator` keyword. Defined in the
# TensorOperations extension, and also used by the TensorKit extension.
function to_tensoroperations_allocator end
