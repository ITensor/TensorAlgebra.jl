module TensorAlgebraBumperExt

using Bumper: Bumper
using TensorAlgebra: TensorAlgebra as TA

for Buffer in (:SlabBuffer, :AllocBuffer, :ResizeBuffer)
    isdefined(Bumper, Buffer) || continue
    @eval begin
        # A buffer holds raw bytes, so only `Array`s of bits types are served from it. They are
        # wrapped as `Array`s rather than Bumper's own array type so that they take the same
        # code paths as other dense arrays.
        function TA.similar_map(
                allocator::Bumper.$Buffer, prototype::Array, ::Type{T},
                axes_codomain::Tuple{Vararg{Base.OneTo}},
                axes_domain::Tuple{Vararg{Base.OneTo}}
            ) where {T}
            isbitstype(T) || return TA.similar_map(prototype, T, axes_codomain, axes_domain)
            dims = (map(length, axes_codomain)..., map(length, axes_domain)...)
            data = Bumper.alloc!(allocator, T, prod(dims))
            return unsafe_wrap(Array, pointer(data), dims)
        end
        function TA.allocator_checkpoint!(allocator::Bumper.$Buffer)
            return Bumper.checkpoint_save(allocator)
        end
        function TA.allocator_reset!(allocator::Bumper.$Buffer, checkpoint)
            Bumper.checkpoint_restore!(checkpoint)
            return allocator
        end
        # TensorOperations serves Bumper buffers itself, through its Bumper extension.
        TA.to_tensoroperations_allocator(allocator::Bumper.$Buffer) = allocator
    end
end

end
