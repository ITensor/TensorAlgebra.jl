module TensorAlgebraGPUArraysCoreExt

using GPUArraysCore: @allowscalar, AnyGPUArray
using TensorAlgebra: TensorAlgebra

# `a[]` on a GPU array is a scalar index, which GPU array packages disallow by default.
TensorAlgebra.scalar(a::AnyGPUArray{<:Any, 0}) = @allowscalar a[]

# GPU array packages implement reductions and `==` for their own arrays and for Base's wrappers
# of them, but not for this wrapper, which would otherwise be reduced and compared by scalar
# indexing. Going through a broadcast, which takes its style from the parent, runs them as
# kernels, as those packages do.
const GPUPermutedDimsArray = TensorAlgebra.PermutedDimsArray{<:Any, <:Any, <:AnyGPUArray}

function Base.mapreduce(f, op, a::GPUPermutedDimsArray; kwargs...)
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(identity, a))
    return mapreduce(f, op, bc; kwargs...)
end

Base.:(==)(a::GPUPermutedDimsArray, b::GPUPermutedDimsArray) = isequal_broadcast(a, b)
Base.:(==)(a::GPUPermutedDimsArray, b::AnyGPUArray) = isequal_broadcast(a, b)
Base.:(==)(a::AnyGPUArray, b::GPUPermutedDimsArray) = isequal_broadcast(a, b)
function isequal_broadcast(a, b)
    axes(a) == axes(b) || return false
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(==, a, b))
    return mapreduce(identity, &, bc; init = true)
end

end
