using Adapt: adapt
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, MatricizeContract, contractop, contractop!,
    contractopalign, contractperm, contractperm!, contractpermadd!, contractpermalign,
    contractpermop, contractpermop!, contractpermopadd!, contractpermopalign,
    contractpermopscalealign
using Test: @test, @test_throws, @testset

include("setup.jl")

# The bipermutation rungs of the contract ladder, called directly. The labels entry points only
# ever hand down the canonical `(1:k), (k+1:n)` destination split, so an unevenly split or
# permuted destination is reachable only through these signatures.
@testset "contract bipermutation ladder (eltype=$elt)" for elt in (Float64, ComplexF64)
    rng = StableRNG(1234)
    a1 = randn(rng, elt, 2, 3, 4)
    a2 = randn(rng, elt, 4, 5)
    p1 = ((1, 2), (3,))
    p2 = ((1,), (2,))
    # The free legs in their natural order: `a1`'s codomain, then `a2`'s domain.
    ref = reshape(reshape(a1, 6, 4) * a2, 2, 3, 5)
    # Destination bipermutations, starting with the canonical split the labels forms produce and
    # then the ones they cannot: every free leg on one side, and permuted leg orders.
    dests = (
        ((1, 2), (3,)),
        ((1, 2, 3), ()),
        ((), (1, 2, 3)),
        ((3, 1), (2,)),
        ((2,), (3, 1)),
        ((1,), (2, 3)),
    )
    destsize(perm) = map(i -> size(ref, i), perm)

    @testset "contractperm takes the canonical destination split" begin
        @test contractperm(a1, p1..., a2, p2...) ≈ ref
    end

    @testset "contractpermalign honors an arbitrary destination bipermutation" begin
        for (dest_codomain, dest_domain) in dests
            perm = (dest_codomain..., dest_domain...)
            got = contractpermalign(dest_codomain, dest_domain, a1, p1..., a2, p2...)
            @test size(got) == destsize(perm)
            @test got ≈ permutedims(ref, perm)
        end
        @test a1 == randn(StableRNG(1234), elt, 2, 3, 4) # operands untouched
    end

    @testset "contractperm! writes into the destination" begin
        for (dest_codomain, dest_domain) in dests
            perm = (dest_codomain..., dest_domain...)
            dest = fill(elt(7), destsize(perm))
            @test contractperm!(
                dest, dest_codomain, dest_domain, a1, p1..., a2, p2...
            ) === dest
            @test dest ≈ permutedims(ref, perm)
        end
    end

    @testset "contractpermadd! scales the contraction and the destination" begin
        dest_codomain, dest_domain = (3, 1), (2,)
        perm = (dest_codomain..., dest_domain...)
        dest = randn(rng, elt, destsize(perm))
        dest_before = copy(dest)
        α, β = elt(2), elt(3)
        @test contractpermadd!(
            dest, dest_codomain, dest_domain, a1, p1..., a2, p2..., α, β
        ) === dest
        @test dest ≈ α * permutedims(ref, perm) + β * dest_before
    end

    @testset "contractpermopadd! applies each operand's op" begin
        conj_ref = reshape(reshape(conj(a1), 6, 4) * conj(a2), 2, 3, 5)
        dest = fill(elt(7), 2, 3, 5)
        @test contractpermopadd!(
            dest, (1, 2), (3,), conj, a1, p1..., conj, a2, p2..., true, false
        ) === dest
        @test dest ≈ conj_ref
        # Only the first operand conjugated, on a permuted destination.
        half_ref = permutedims(reshape(reshape(conj(a1), 6, 4) * a2, 2, 3, 5), (3, 1, 2))
        dest_half = fill(elt(7), destsize((3, 1, 2)))
        contractpermopadd!(
            dest_half, (3, 1), (2,), conj, a1, p1..., identity, a2, p2..., true, false
        )
        @test dest_half ≈ half_ref
    end

    @testset "contractpermopalign applies each operand's op" begin
        for (op1, op2) in ((identity, identity), (conj, identity), (conj, conj))
            ref_op = reshape(reshape(op1.(a1), 6, 4) * op2.(a2), 2, 3, 5)
            @test contractpermopalign((3, 1), (2,), op1, a1, p1..., op2, a2, p2...) ≈
                permutedims(ref_op, (3, 1, 2))
        end
    end

    @testset "contractpermopscalealign scales and promotes" begin
        for (op1, op2) in ((identity, identity), (conj, identity))
            ref_op = reshape(reshape(op1.(a1), 6, 4) * op2.(a2), 2, 3, 5)
            c = contractpermopscalealign((3, 1), (2,), op1, a1, p1..., op2, a2, p2..., im)
            @test eltype(c) === complex(elt)
            @test c ≈ im * permutedims(ref_op, (3, 1, 2))
            c! = zero(c)
            TensorAlgebra.contractpermopscale!(
                c!, (3, 1), (2,), op1, a1, p1..., op2, a2, p2..., im
            )
            @test c! ≈ c
        end
    end

    @testset "op wrappers" begin
        for (op1, op2) in ((identity, identity), (conj, identity), (conj, conj))
            ref_op = reshape(reshape(op1.(a1), 6, 4) * op2.(a2), 2, 3, 5)
            @test contractpermop(op1, a1, p1..., op2, a2, p2...) ≈ ref_op
            dest = fill(elt(7), destsize((3, 1, 2)))
            @test contractpermop!(
                dest, (3, 1), (2,), op1, a1, p1..., op2, a2, p2...
            ) === dest
            @test dest ≈ permutedims(ref_op, (3, 1, 2))
            c, labels = contractop(op1, a1, (:i, :j, :k), op2, a2, (:k, :l))
            @test c ≈ ref_op
            @test collect(labels) == [:i, :j, :l]
            @test contractopalign((:l, :i, :j), op1, a1, (:i, :j, :k), op2, a2, (:k, :l)) ≈
                permutedims(ref_op, (3, 1, 2))
            dest = fill(elt(7), destsize((3, 1, 2)))
            @test contractop!(
                dest, (:l, :i, :j), op1, a1, (:i, :j, :k), op2, a2, (:k, :l)
            ) === dest
            @test dest ≈ permutedims(ref_op, (3, 1, 2))
        end
    end

    @testset "in-place destinations are checked" begin
        # Right number of dimensions but permuted axes.
        @test_throws DimensionMismatch contractpermopadd!(
            zeros(elt, 5, 3, 2), (1, 2), (3,), identity, a1, p1..., identity, a2, p2...,
            true, false
        )
        @test_throws ArgumentError contractpermopadd!(
            zeros(elt, 2, 3, 5), (1, 2), (3,), abs, a1, p1..., identity, a2, p2...,
            true, false
        )
    end

    @testset "deprecated check and allocation keys forward" begin
        @test isnothing(
            TensorAlgebra.check_input(TensorAlgebra.contract, a1, p1..., a2, p2...)
        )
        @test_throws ArgumentError TensorAlgebra.check_input(
            TensorAlgebra.contract, a1, p1..., randn(rng, elt, 3, 5), p2...
        )
        # Downstream callers pass the inverse destination permutation, so only its validity is
        # checked.
        @test isnothing(
            TensorAlgebra.check_input(
                TensorAlgebra.contract!, zeros(elt, 5, 2, 3), (2, 3), (1,),
                a1, p1..., a2, p2...
            )
        )
        @test TensorAlgebra.output_axes(
            TensorAlgebra.contract,
            (1, 2),
            (3,),
            a1,
            p1...,
            a2,
            p2...
        ) ==
            TensorAlgebra.output_axes(
            TensorAlgebra.contractpermalign,
            (1, 2),
            (3,),
            a1,
            p1...,
            a2,
            p2...
        )
        @test size(
            TensorAlgebra.allocate_output(
                TensorAlgebra.contract,
                (1, 2),
                (3,),
                a1,
                p1...,
                a2,
                p2...
            )
        ) == (2, 3, 5)
    end

    @testset "malformed destinations and algorithms are rejected" begin
        @test_throws ArgumentError contractpermalign(
            (1, 1), (3,), a1, p1..., a2, p2...
        )
        @test_throws DimensionMismatch contractperm!(
            zeros(elt, 2, 3, 6), (1, 2), (3,), a1, p1..., a2, p2...
        )
        @test_throws ArgumentError contractpermalign(
            (1, 2), (3,), a1, p1..., randn(rng, elt, 3, 5), p2...
        )
        @test_throws ArgumentError contractpermalign(
            (1, 2), (3,), a1, p1..., a2, p2...; alg = :not_an_algorithm
        )
    end

    @testset "a named algorithm reaches the same result" begin
        dest_codomain, dest_domain = (3, 1), (2,)
        expected = permutedims(ref, (dest_codomain..., dest_domain...))
        for alg in (TensorAlgebra.DefaultContractAlgorithm(), MatricizeContract())
            @test contractpermalign(
                dest_codomain, dest_domain, a1, p1..., a2, p2...; alg
            ) ≈ expected
        end
    end
end

# The matricized kernel lays the contraction out with the contracted legs in either operand's
# storage order and as `a1 * a2` or `a2 * a1`, so every storage order of the operands and the
# destination, with and without a conjugate, has to give the same result.
@testset "matricized contraction in every storage layout (arraytype=$arrayt, eltype=$elt)" for arrayt in
        arraytypes,
        elt in (Float64, ComplexF64)

    dev = adapt(arrayt)
    rng = StableRNG(1234)
    # `a[i, j, k] b[k, j, l] -> c[i, l]`, with each array stored in a permuted order.
    a = dev(randn(rng, elt, 2, 3, 4))
    b = dev(randn(rng, elt, 4, 3, 5))
    for pa in ((1, 2, 3), (3, 2, 1), (2, 3, 1)), pb in ((1, 2, 3), (3, 2, 1), (2, 1, 3)),
            pc in ((1, 2), (2, 1)),
            (op1, op2) in ((identity, identity), (conj, identity), (conj, conj))

        ap, bp = permutedims(a, pa), permutedims(b, pb)
        # Positions of `a`'s and `b`'s logical legs in the stored arrays.
        ia, ib = invperm(pa), invperm(pb)
        dest = dev(randn(rng, elt, (2, 5)[collect(pc)]...))
        dest_init = copy(dest)
        contractpermopadd!(
            MatricizeContract(),
            dest, (pc[1],), (pc[2],),
            op1, ap, (ia[1],), (ia[2], ia[3]),
            op2, bp, (ib[2], ib[1]), (ib[3],),
            2, 3
        )
        expected = reshape(op1.(a), 2, 12) * reshape(permutedims(op2.(b), (2, 1, 3)), 12, 5)
        @test dest ≈ 2 * permutedims(expected, pc) + 3 * dest_init
    end
end

@testset "contraction output must not alias an input (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    rng = StableRNG(1234)
    a = dev(randn(rng, 4, 4))
    b = dev(randn(rng, 4, 4))
    @test_throws ArgumentError TensorAlgebra.contract!(
        a,
        (:i, :k),
        a,
        (:i, :j),
        b,
        (:j, :k)
    )
    @test_throws ArgumentError TensorAlgebra.contract!(
        b,
        (:i, :k),
        a,
        (:i, :j),
        b,
        (:j, :k)
    )
    @test_throws ArgumentError TensorAlgebra.contract!(
        a, (:i, :k), view(a, :, :), (:i, :j), b, (:j, :k)
    )
    @test_throws ArgumentError TensorAlgebra.contract!(
        a, (:i, :k), TensorAlgebra.PermutedDimsArray(a, (2, 1)), (:i, :j), b, (:j, :k)
    )
    @test_throws ArgumentError TensorAlgebra.contract!(
        a, (:i, :k), TensorAlgebra.conjed(a), (:i, :j), b, (:j, :k)
    )
    @test_throws ArgumentError contractpermopadd!(
        MatricizeContract(), a, (1,), (2,), identity, a, (1,), (2,), identity, b, (1,),
        (2,),
        1, 0
    )
    dest = dev(zeros(4, 4))
    TensorAlgebra.contract!(dest, (:i, :k), a, (:i, :j), b, (:j, :k))
    @test dest ≈ a * b
end

@testset "matricized contraction of strided arrays without copies does not allocate" begin
    # Allocation counts are only meaningful for CPU arrays, so this doesn't loop over
    # `arraytypes`. Julia 1.10 heap-allocates the `StridedView`s of an `Array`.
    f!(dest, a, b, pc, pd) = contractpermopadd!(
        MatricizeContract(), dest, pc, pd,
        identity, a, (1, 2), (3,), identity, b, (1,), (2, 3), 2.0, 3.0
    )
    a = randn(2, 3, 4)
    b = randn(4, 5, 6)
    dest = randn(2, 3, 5, 6)
    dest_transposed = randn(5, 6, 2, 3)
    for (d, pc, pd) in ((dest, (1, 2), (3, 4)), (dest_transposed, (3, 4), (1, 2)))
        f!(d, a, b, pc, pd)
        @test (@allocated f!(d, a, b, pc, pd)) == 0 broken = VERSION < v"1.11"
    end
end
