module TensorAlgebraTensorOperationsBumperExt

using Bumper: Bumper, AllocBuffer, SlabBuffer
using TensorAlgebra: TensorAlgebra as TA

# Bumper buffers are served by TensorOperations' Bumper extension.
for Buffer in (:SlabBuffer, :AllocBuffer, :ResizeBuffer)
    isdefined(Bumper, Buffer) || continue
    @eval TA.to_tensoroperations_allocator(allocator::Bumper.$Buffer) = allocator
end

end
