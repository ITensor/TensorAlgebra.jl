using OffsetArrays: OffsetVector
using TensorAlgebra:
    BiTuple, bipartition, biperm, isidentitybiperm, isidentityperm, tuple_indexin
using Test: @test, @test_throws, @testset
using TestExtras: @constinferred

@testset "BiTuple" begin
    bt = @constinferred BiTuple((true, 'a'), (2.0,))
    @test bt isa BiTuple{2, 1}
    @test bt.t1 == (true, 'a')
    @test bt.t2 == (2.0,)
    @test (@constinferred Tuple(bt)) == (true, 'a', 2.0)
    @test length(bt) == 3
    # Acts like the flat tuple for indexing and iteration.
    @test bt[1] == true
    @test bt[3] == 2.0
    @test collect(bt) == [true, 'a', 2.0]

    @test eltype(BiTuple((1,), (2, 3))) === Int

    # Empty blocks are allowed.
    bt0 = @constinferred BiTuple((1,), ())
    @test bt0.t1 == (1,)
    @test bt0.t2 == ()
    @test Tuple(bt0) == (1,)

    # Split constructor: split a flat tuple at the given codomain length.
    @test (@constinferred BiTuple((3, 4, 5, 2, 1), Val(3))) == BiTuple((3, 4, 5), (2, 1))

    # Equality ignores the split, comparing the flattened contents: same flat entries compare equal
    # even under a different codomain/domain split, the way array equality ignores block partitioning.
    @test BiTuple((1, 2), (3,)) == BiTuple((1, 2), (3,))
    @test BiTuple((1, 2), (3,)) == BiTuple((1,), (2, 3))
    @test BiTuple((1, 2), (3,)) != BiTuple((1, 3), (2,))

    # A `BiTuple` also equals the plain tuple it flattens to.
    @test BiTuple((1, 2), (3,)) == (1, 2, 3)
    @test (1, 2, 3) == BiTuple((1, 2), (3,))
    @test BiTuple((1, 2), (3,)) != (1, 2)
    # `hash` matches equality (hashes the flat form).
    @test hash(BiTuple((1, 2), (3,))) == hash(BiTuple((1,), (2, 3))) == hash((1, 2, 3))

    # Single-argument `map` preserves the split (no ambiguity with one operand). Checked with `===`
    # since `==` ignores the split and so would not catch a collapse to the flat form.
    @test (@constinferred map(x -> x + 1, BiTuple((1, 2), (3,)))) === BiTuple((2, 3), (4,))
end

@testset "biperm" begin
    p = BiTuple((3, 4, 5), (2, 1))
    @test Tuple(p) === (3, 4, 5, 2, 1)
    @test isperm(Tuple(p))
    @test (@constinferred invperm(p)) isa BiTuple{3, 2}
    @test Tuple(invperm(p)) == invperm(Tuple(p))

    # `bipartition` splits a flat tuple in place (no permutation).
    @test (@constinferred bipartition((3, 4, 5, 2, 1), Val(3))) == ((3, 4, 5), (2, 1))
    @test bipartition((10, 20), Val(0)) == ((), (10, 20))

    # `tuple_indexin` locates labels within a collection.
    @test tuple_indexin(("c", "a"), ("a", "b", "c", "d")) == (3, 1)

    # `biperm` locates two partitioning groups within a collection.
    @test biperm(("a", "b", "c", "d"), ("c", "b"), ("d", "a")) == ((3, 2), (4, 1))
    # The groups must partition the collection.
    @test_throws ArgumentError biperm(("a", "b", "c", "d"), ("c", "b"), ("a",))

    # `bipartition` splits a collection by a biperm or by two index groups.
    @test bipartition((10, 20, 30, 40), BiTuple((1,), (2, 3, 4))) == ((10,), (20, 30, 40))
    @test bipartition((10, 20, 30, 40), (1,), (2, 3, 4)) == ((10,), (20, 30, 40))

    # `isidentityperm` accepts tuples and vectors.
    @test @constinferred isidentityperm((1, 2, 3))
    @test !isidentityperm((2, 1))
    @test isidentityperm(())
    @test isidentityperm([1, 2])
    @test !isidentityperm([1, 3, 2])
    @test isidentitybiperm((1,), (2, 3))
    @test !isidentitybiperm((2,), (1,))
    @test isidentitybiperm([1, 2], [3])
    @test !isidentitybiperm([1], [3, 2])
    @test isidentitybiperm((), (1, 2))
    @test @constinferred isidentitybiperm((1, 2), (3,))
    # Positions count from 1, whatever the indices of `perm`.
    @test isidentityperm(OffsetVector([1, 2], 0:1))
    @test !isidentityperm(OffsetVector([0, 1], 0:1))
    @test isidentitybiperm(OffsetVector([1], 5:5), OffsetVector([2, 3], -1:0))
end
