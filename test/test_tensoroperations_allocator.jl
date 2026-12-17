using Adapt: adapt
using TensorAlgebra: ContractAlgorithm, TensorOperationsContract, contract, contract!
using TensorOperations: DefaultAllocator, DefaultBackend, ManualAllocator
using Test: @test, @testset

include("setup.jl")

# The allocator is threaded through independently of the element type, and compiling the
# `ManualAllocator` path is expensive, so a single element type is tested.
@testset "TensorOperationsContract allocator (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a1 = dev(randn(4, 5, 3))
    a2 = dev(randn(3, 6))
    labels1 = (:i, :j, :k)
    labels2 = (:k, :l)
    ref, ref_labels = contract(a1, labels1, a2, labels2)

    @test TensorOperationsContract() isa ContractAlgorithm

    @testset "allocator = $(nameof(typeof(alloc)))" for alloc in
        (
            DefaultAllocator(),
            ManualAllocator(),
        )
        alg = TensorOperationsContract(; allocator = alloc)
        c, labels = contract(a1, labels1, a2, labels2; alg)
        @test labels == ref_labels
        @test c ≈ ref

        c_dest = similar(ref)
        contract!(c_dest, ref_labels, a1, labels1, a2, labels2; alg)
        @test c_dest ≈ ref
    end

    # The `ContractAlgorithm(backend, allocator)` constructor seam.
    seam = ContractAlgorithm(DefaultBackend(), ManualAllocator())
    @test contract(a1, labels1, a2, labels2; alg = seam)[1] ≈ ref

    # `nothing` fields fall back to the TensorOperations defaults.
    @test contract(a1, labels1, a2, labels2; alg = TensorOperationsContract())[1] ≈ ref
end
