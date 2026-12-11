"""
    ContractAlgorithm

Alias of [`TensorAlgebra.AbstractAlgorithm`](@ref), kept for compatibility. A contraction
algorithm implements [`contractpermopadd!`](@ref) with the algorithm as its first argument.
"""
const ContractAlgorithm = AbstractAlgorithm
ContractAlgorithm(algorithm::ContractAlgorithm) = algorithm

const DefaultContractAlgorithm = DefaultAlgorithm

"""
    MatricizeContract(; backend = DefaultBackend(), permute_alg = DefaultAlgorithm())

Contract by permuting both operands into matrices, multiplying them, and permuting the product
into the destination. The default algorithm for `AbstractArray` operands. With
[`NativeBackend`](@ref) TensorAlgebra does these steps itself, using `permute_alg` for the
permutations. Other backends contract with a single call, so they don't accept a `permute_alg`.
"""
struct MatricizeContract{Backend, PermuteAlg} <: AbstractAlgorithm
    backend::Backend
    permute_alg::PermuteAlg
end
function MatricizeContract(;
        backend = DefaultBackend(), permute_alg = DefaultAlgorithm()
    )
    return MatricizeContract(backend, permute_alg)
end

"""
    DirectContract(; backend = DefaultBackend())

Contract without permuting the operands into matrices, with `backend` running the whole
contraction. TensorAlgebra itself has no direct contraction, so `backend` must be a library
that provides one.
"""
struct DirectContract{Backend} <: AbstractAlgorithm
    backend::Backend
end
DirectContract(; backend = DefaultBackend()) = DirectContract(backend)

"""
    TensorOperationsContract(; backend = nothing, allocator = nothing)

Contract using TensorOperations, with `backend` selecting the contraction kernel and
`allocator` the allocator for temporary tensors (e.g. `TensorOperations.ManualAllocator()`).
A `nothing` field uses TensorOperations' default. Only usable with TensorOperations loaded.
Prefer [`MatricizeContract`](@ref) or [`DirectContract`](@ref) with a TensorOperations backend.
"""
Base.@kwdef struct TensorOperationsContract{Backend, Allocator} <: AbstractAlgorithm
    backend::Backend = nothing
    allocator::Allocator = nothing
end
