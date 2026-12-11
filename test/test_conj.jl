using Adapt: adapt
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra as TA
using Test: @test, @testset

include("setup.jl")

@testset "conj forms match the op forms (arraytype=$arrayt, eltype=$elt)" for arrayt in
        arraytypes,
        elt in (Float64, ComplexF64)

    dev = adapt(arrayt)
    rng = StableRNG(1234)
    a = dev(randn(rng, elt, 2, 3, 4))
    b = dev(randn(rng, elt, 4, 3, 2))
    pc, pd = (3, 2), (1,)
    @testset "isconj=$isconj" for isconj in (false, true)
        op = isconj ? conj : identity
        α, β = elt(2), elt(3)

        @test TA.permutedimsconj(isconj, a, (3, 2, 1)) ≈ TA.permutedimsop(op, a, (3, 2, 1))
        @test TA.permutedimsconj(isconj, a, pc, pd) ≈ TA.permutedimsop(op, a, pc, pd)
        @test TA.bipermutedimsconj(isconj, a, pc, pd) ≈ TA.bipermutedimsop(op, a, pc, pd)
        @test TA.bipermutedimsconjscale(isconj, a, pc, pd, im) ≈
            TA.bipermutedimsopscale(op, a, pc, pd, im)
        @test TA.bipermutedimsconjadd(b, isconj, a, pc, pd, α, β) ≈
            TA.bipermutedimsopadd(b, op, a, pc, pd, α, β)
        for (f!, g!) in (
                (TA.permutedimsconj!, TA.permutedimsop!),
                (TA.bipermutedimsconj!, TA.bipermutedimsop!),
            )
            @test f!(similar(b), isconj, a, pc, pd) ≈ g!(similar(b), op, a, pc, pd)
        end
        @test TA.bipermutedimsconjscale!(similar(b), isconj, a, pc, pd, α) ≈
            TA.bipermutedimsopscale!(similar(b), op, a, pc, pd, α)
        for (f!, g!) in (
                (TA.permutedimsconjadd!, TA.permutedimsopadd!),
                (TA.bipermutedimsconjadd!, TA.bipermutedimsopadd!),
            )
            @test f!(copy(b), isconj, a, pc, pd, α, β) ≈ g!(copy(b), op, a, pc, pd, α, β)
        end

        m = TA.matricizeop(op, a, pc, pd)
        @test TA.matricizeconj(isconj, a, pc, pd) ≈ m
        @test TA.matricizeconj(isconj, a, Val(2)) ≈ TA.matricizeop(op, a, Val(2))
        @test TA.matricizeconjcopy(isconj, a, pc, pd) ≈ m
        @test TA.matricizeconj!(similar(m), isconj, a, pc, pd) ≈ m
        @test TA.isoutputview(TA.matricizeconj, isconj, a, (1, 2), (3,)) ==
            TA.isoutputview(TA.matricizeop, op, a, (1, 2), (3,))
        if !isconj
            @test TA.matricizeconjview(isconj, a, (1, 2), (3,)) ==
                TA.matricizeopview(op, a, (1, 2), (3,))
        end

        a2 = dev(randn(rng, elt, 4, 5))
        ref, labels_ref = TA.contractop(op, a, (:i, :j, :k), conj, a2, (:k, :l))
        c, labels = TA.contractconj(isconj, a, (:i, :j, :k), true, a2, (:k, :l))
        @test c ≈ ref
        @test labels == labels_ref
        @test TA.contractconjalign(
            (:l, :i, :j),
            isconj,
            a,
            (:i, :j, :k),
            true,
            a2,
            (:k, :l)
        ) ≈
            permutedims(ref, (3, 1, 2))
        dest = TA.contractconj!(
            dev(zeros(elt, 5, 2, 3)), (:l, :i, :j), isconj, a, (:i, :j, :k), true, a2,
            (:k, :l)
        )
        @test dest ≈ permutedims(ref, (3, 1, 2))
        dest = TA.contractconjadd!(
            copy(dest), (:l, :i, :j), isconj, a, (:i, :j, :k), true, a2, (:k, :l), α, β
        )
        @test dest ≈ (α + β) * permutedims(ref, (3, 1, 2))

        p1, p2 = ((1, 2), (3,)), ((1,), (2,))
        @test TA.contractpermconj(isconj, a, p1..., true, a2, p2...) ≈ ref
        @test TA.contractpermconjalign((3, 1), (2,), isconj, a, p1..., true, a2, p2...) ≈
            permutedims(ref, (3, 1, 2))
        @test TA.contractpermconjscalealign(
            (3, 1), (2,), isconj, a, p1..., true, a2, p2..., im
        ) ≈ im * permutedims(ref, (3, 1, 2))
        dest = dev(zeros(complex(elt), 5, 2, 3))
        TA.contractpermconjscale!(dest, (3, 1), (2,), isconj, a, p1..., true, a2, p2..., im)
        @test dest ≈ im * permutedims(ref, (3, 1, 2))
        dest = TA.contractpermconj!(
            dev(zeros(elt, 5, 2, 3)), (3, 1), (2,), isconj, a, p1..., true, a2, p2...
        )
        @test dest ≈ permutedims(ref, (3, 1, 2))
        dest = TA.contractpermconjadd!(
            copy(dest), (3, 1), (2,), isconj, a, p1..., true, a2, p2..., α, β
        )
        @test dest ≈ (α + β) * permutedims(ref, (3, 1, 2))
    end
end
