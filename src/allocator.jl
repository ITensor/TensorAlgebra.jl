"""
    TensorAlgebra.DefaultAllocator()

Allocate with `similar`, with memory managed by Julia's garbage collector. The allocator of an
algorithm that carries none.
"""
struct DefaultAllocator end

"""
    TensorAlgebra.allocator(alg)

The allocator `alg` allocates its temporaries with, [`TensorAlgebra.DefaultAllocator`](@ref)
unless `alg` carries one.
"""
allocator(alg) = DefaultAllocator()

"""
    TensorAlgebra.output_allocator(allocator)

The allocator for the result of an out-of-place operation called with `allocator`, which
itself only provides the operation's temporaries. [`TensorAlgebra.DefaultAllocator`](@ref)
unless `allocator` overloads it, since a result outlives the call and must not use memory that
[`TensorAlgebra.allocator_reset!`](@ref) reuses. Pass
[`TensorAlgebra.temporary(allocator)`](@ref TensorAlgebra.temporary) to get the result from
`allocator` too.
"""
output_allocator(allocator) = DefaultAllocator()

struct TemporaryAllocator{Allocator}
    allocator::Allocator
end

"""
    TensorAlgebra.temporary(allocator)

An allocator for a call whose result is itself a temporary: the result comes from `allocator`,
like the call's temporaries, so it is only valid until `allocator` is reset.
"""
temporary(allocator) = TemporaryAllocator(allocator)
temporary(allocator::TemporaryAllocator) = allocator

output_allocator(allocator::TemporaryAllocator) = allocator.allocator
function allocator_checkpoint!(allocator::TemporaryAllocator)
    return allocator_checkpoint!(allocator.allocator)
end
function allocator_reset!(allocator::TemporaryAllocator, checkpoint)
    allocator_reset!(allocator.allocator, checkpoint)
    return allocator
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
"""
allocator_checkpoint!(allocator) = nothing
allocator_reset!(allocator, checkpoint) = allocator
@doc (@doc allocator_checkpoint!) allocator_reset!
