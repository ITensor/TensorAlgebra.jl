using TensorAlgebra: contract, contract_labels, labels_to_biperms, tuple_indexin
using Test: @test, @test_throws, @testset

@testset "contract_labels" begin
    # The uncontracted labels of each operand in order, as a `Vector`.
    @test contract_labels((:i, :j, :k), (:k, :l, :i)) == [:j, :l]
    @test contract_labels([:i, :j, :k], [:k, :i]) == [:j]
    @test contract_labels((:i, :j), ()) == [:i, :j]
    @test contract_labels((:i, :j), (:j, :i)) == Symbol[]
    @test contract_labels((1, 2), (2.0, 3.0)) == [1.0, 3.0]
    @test contract_labels((1, 2), (2.0, 3.0)) isa Vector{Float64}
end

@testset "tuple_indexin" begin
    # Position of each element of the first tuple in the second collection.
    @test tuple_indexin((:c, :b), (:a, :b, :c, :d)) == (3, 2)
    @test tuple_indexin((:c, :b), [:a, :b, :c, :d]) == (3, 2)
    @test tuple_indexin((), (:a, :b)) == ()
end

@testset "labels_to_biperms rejects an inconsistent destination" begin
    # The destination must carry exactly the uncontracted labels.
    @test_throws ArgumentError labels_to_biperms(contract, (:i, :j, :k), (:i, :j), (:j, :k))
    @test_throws ArgumentError labels_to_biperms(contract, (:i,), (:i, :j), (:j, :k))
end

@testset "labels_to_biperms with tuple and vector labels agree" begin
    # A representative multi-index contraction: C_il = A_ijk B_kjl.
    bp = labels_to_biperms(contract, (:i, :l), (:i, :j, :k), (:k, :j, :l))
    @test labels_to_biperms(contract, [:i, :l], (:i, :j, :k), (:k, :j, :l)) == bp
    @test labels_to_biperms(contract, (:i, :l), [:i, :j, :k], [:k, :j, :l]) == bp
end
