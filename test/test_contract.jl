import TensorAlgebra
using Adapt: adapt
using StableRNGs: StableRNG
using TensorAlgebra: ContractAlgorithm, contract, contract!, contractadd!, contractalign
using TensorOperations: TensorOperations
using Test: @test, @test_throws, @testset

include("setup.jl")

default_rtol(elt::Type) = 10^(0.75 * log10(eps(real(elt))))

# Each eltype pair compiles every contraction afresh, so rather than all pairs this covers
# real and complex, both precisions, and mixed real/complex promotion in either order.
const elt_pairs = (
    (Float32, Float32), (ComplexF64, ComplexF64), (Float64, ComplexF32),
    (ComplexF32, Float64),
)

# A label type that opts into integer relabeling, to exercise the contraction path that matches
# labels to integers before deriving the contraction.
struct OptInLabel
    id::Int
end
TensorAlgebra.label_type(::Type{OptInLabel}) = Int

@testset "contraction algorithm selection rejects unusable keywords (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a1 = dev(randn(2, 3))
    a2 = dev(randn(3, 4))
    # Nothing in the algorithm-selection layer accepts keywords, so a keyword no
    # algorithm can consume fails as a `MethodError`.
    @test_throws MethodError contractalign(
        (1, 3), a1, (1, 2), a2, (2, 3); nonsense = 1
    )
    @test_throws MethodError contractalign(
        (1, 3), a1, (1, 2), a2, (2, 3); alg = TensorAlgebra.MatricizeContract(),
        nonsense = 1
    )
    # A non-algorithm passed as `alg` says so rather than erroring with "Not implemented".
    @test_throws ArgumentError TensorAlgebra.select_algorithm(
        TensorAlgebra.contract!, :nope, (a1 * a2, a1, a2)
    )
    # The supported spellings still work.
    @test contractalign((1, 3), a1, (1, 2), a2, (2, 3)) ≈ a1 * a2
    @test contractalign(
        (1, 3), a1, (1, 2), a2, (2, 3); alg = TensorAlgebra.MatricizeContract()
    ) ≈ a1 * a2
end

@testset "contract eltype widens like a matrix product (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a1 = dev(ones(Bool, (2, 2)))
    a2 = dev(ones(Bool, (2, 2)))
    a_dest, = contract(a1, ("i", "k"), a2, ("k", "j"))
    @test eltype(a_dest) === Int
    @test a_dest == dev(fill(2, (2, 2)))
end

alg_tensoroperations = ContractAlgorithm(TensorOperations.StridedBLAS())
# The TensorOperations references run on host copies, since its `StridedBLAS` backend is
# CPU-only.
@testset "contract (arraytype=$arrayt, eltype1=$elt1, eltype2=$elt2)" for arrayt in
        arraytypes,
        (elt1, elt2) in elt_pairs

    dev = adapt(arrayt)
    elt_dest = promote_type(elt1, elt2)
    a1 = dev(ones(elt1, (1, 1)))
    a2 = dev(ones(elt2, (1, 1)))
    a_dest = dev(ones(elt_dest, (1, 1)))
    @test_throws ArgumentError contract(a1, (1, 2, 4), a2, (2, 3))
    @test_throws ArgumentError contract(a1, (1, 2), a2, (2, 3, 4))
    @test_throws ArgumentError contractalign((1, 3, 4), a1, (1, 2), a2, (2, 3))
    @test_throws ArgumentError contractalign((1, 3), a1, (1, 2), a2, (2, 4))
    @test_throws ArgumentError contract!(a_dest, (1, 3, 4), a1, (1, 2), a2, (2, 3))

    dims = (2, 3, 4, 5, 6, 7, 8, 9, 10)
    labels = (:a, :b, :c, :d, :e, :f, :g, :h, :i)
    for (d1s, d2s, d_dests) in (
            ((1, 2), (1, 2), ()),
            ((1, 2), (2, 1), ()),
            ((1, 2), (2, 1, 3), (3,)),
            ((1, 2, 3), (2, 1), (3,)),
            ((1, 2), (2, 3), (1, 3)),
            ((1, 2), (2, 3), (3, 1)),
            ((2, 1), (2, 3), (3, 1)),
            ((1, 2, 3), (2, 3, 4), (1, 4)),
            ((1, 2, 3), (2, 3, 4), (4, 1)),
            ((3, 2, 1), (4, 2, 3), (4, 1)),
            ((1, 2, 3), (3, 4), (1, 2, 4)),
            ((1, 2, 3), (3, 4), (4, 1, 2)),
            ((1, 2, 3), (3, 4), (2, 4, 1)),
            ((3, 1, 2), (3, 4), (2, 4, 1)),
            ((3, 2, 1), (4, 3), (2, 4, 1)),
            ((1, 2, 3, 4, 5, 6), (4, 5, 6, 7, 8, 9), (1, 2, 3, 7, 8, 9)),
            ((2, 4, 5, 1, 6, 3), (6, 4, 9, 8, 5, 7), (1, 7, 2, 8, 3, 9)),
        )
        a1_cpu = randn(elt1, map(i -> dims[i], d1s))
        a1 = dev(a1_cpu)
        labels1 = map(i -> labels[i], d1s)
        a2_cpu = randn(elt2, map(i -> dims[i], d2s))
        a2 = dev(a2_cpu)
        labels2 = map(i -> labels[i], d2s)
        labels_dest = map(i -> labels[i], d_dests)

        # Don't specify destination labels
        a_dest, labels_dest′ = contract(a1, labels1, a2, labels2)
        @test issetequal(labels_dest′, symdiff(labels1, labels2))
        a_dest_tensoroperations, = contract(
            a1_cpu, labels1, a2_cpu, labels2; alg = alg_tensoroperations
        )
        @test a_dest ≈ dev(a_dest_tensoroperations)

        # Specify destination labels
        a_dest = contractalign(labels_dest, a1, labels1, a2, labels2)
        a_dest_tensoroperations = contractalign(
            labels_dest, a1_cpu, labels1, a2_cpu, labels2;
            alg = alg_tensoroperations
        )
        @test a_dest ≈ dev(a_dest_tensoroperations)

        a_dest = contractalign(labels_dest′, a1, labels1, a2, labels2)
        a_dest_tensoroperations = contractalign(
            labels_dest′, a1_cpu, labels1, a2_cpu, labels2;
            alg = alg_tensoroperations
        )
        @test a_dest ≈ dev(a_dest_tensoroperations)

        # Specify α and β
        # TODO: Using random `α`, `β` causing
        # random test failures, investigate why.
        α = elt_dest(1.2) # randn(elt_dest)
        β = elt_dest(2.4) # randn(elt_dest)
        a_dest_init = randn(elt_dest, map(i -> dims[i], d_dests))
        a_dest = dev(copy(a_dest_init))
        contractadd!(a_dest, labels_dest, a1, labels1, a2, labels2, α, β)
        a_dest_tensoroperations = copy(a_dest_init)
        contractadd!(
            a_dest_tensoroperations, labels_dest, a1_cpu, labels1, a2_cpu, labels2, α,
            β;
            alg = alg_tensoroperations
        )
        ## Here we loosened the tolerance because of some floating point roundoff issue.
        ## with Float32 numbers
        @test a_dest ≈ dev(a_dest_tensoroperations) rtol = 50 * default_rtol(elt_dest)
    end
end
@testset "integer relabeling (label_type) (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    @test TensorAlgebra.label_type(Int) === Int
    @test TensorAlgebra.label_type(Symbol) === Symbol
    @test TensorAlgebra.label_type(OptInLabel) === Int

    L = OptInLabel
    a1 = dev(randn(2, 3, 4))
    a2 = dev(randn(3, 4, 5))
    # Shared labels 2 and 3 are contracted; 1 and 4 are the uncontracted, destination labels.
    a_dest, labels_dest = contract(a1, (L(1), L(2), L(3)), a2, (L(2), L(3), L(4)))
    a_ref, = contract(a1, (1, 2, 3), a2, (2, 3, 4))
    @test a_dest ≈ a_ref
    @test labels_dest == [L(1), L(4)]

    # Specifying the destination labels still works for opted-in types.
    a_dest = contractalign([L(1), L(4)], a1, (L(1), L(2), L(3)), a2, (L(2), L(3), L(4)))
    @test a_dest ≈ a_ref

    # Empty labels (e.g. a scalar operand) are handled.
    sc = dev(fill(2.0))
    a_scaled, scaled_dest = contract(a1, (L(1), L(2), L(3)), sc, ())
    @test a_scaled ≈ 2 .* a1
    @test scaled_dest == [L(1), L(2), L(3)]
end
@testset "outer product contraction (arraytype=$arrayt, eltype1=$elt1, eltype2=$elt2)" for arrayt in
        arraytypes,
        (elt1, elt2) in elt_pairs

    dev = adapt(arrayt)
    elt_dest = promote_type(elt1, elt2)

    rng = StableRNG(123)
    a1 = dev(randn(rng, elt1, 2, 3))
    a2 = dev(randn(rng, elt2, 4, 5))

    a_dest, labels = contract(a1, ("i", "j"), a2, ("k", "l"))
    @test labels == ["i", "j", "k", "l"]
    @test eltype(a_dest) === elt_dest
    @test a_dest ≈ reshape(vec(a1) * transpose(vec(a2)), (size(a1)..., size(a2)...))

    a_dest = contractalign(("i", "k", "j", "l"), a1, ("i", "j"), a2, ("k", "l"))
    @test eltype(a_dest) === elt_dest
    @test a_dest ≈ permutedims(
        reshape(vec(a1) * transpose(vec(a2)), (size(a1)..., size(a2)...)), (1, 3, 2, 4)
    )

    a_dest = dev(zeros(elt_dest, 2, 5, 3, 4))
    contract!(a_dest, ("i", "l", "j", "k"), a1, ("i", "j"), a2, ("k", "l"))
    @test a_dest ≈ permutedims(
        reshape(vec(a1) * transpose(vec(a2)), (size(a1)..., size(a2)...)), (1, 4, 2, 3)
    )
end
@testset "contractopadd! (arraytype=$arrayt, eltype1=$elt1, eltype2=$elt2)" for arrayt in
        arraytypes,
        (elt1, elt2) in elt_pairs

    dev = adapt(arrayt)
    elt_dest = promote_type(elt1, elt2)
    dims = (2, 3, 4, 5, 6, 7, 8, 9, 10)
    labels = (:a, :b, :c, :d, :e, :f, :g, :h, :i)
    rng = StableRNG(123)
    for (d1s, d2s, d_dests) in (
            ((1, 2), (2, 3), (1, 3)),
            ((1, 2), (2, 3), (3, 1)),
            ((1, 2, 3), (2, 3, 4), (1, 4)),
            ((3, 2, 1), (4, 2, 3), (4, 1)),
            ((1, 2, 3), (3, 4), (2, 4, 1)),
        )
        a1_cpu = randn(rng, elt1, map(i -> dims[i], d1s))
        a1 = dev(a1_cpu)
        labels1 = map(i -> labels[i], d1s)
        a2_cpu = randn(rng, elt2, map(i -> dims[i], d2s))
        a2 = dev(a2_cpu)
        labels2 = map(i -> labels[i], d2s)
        labels_dest = map(i -> labels[i], d_dests)

        α = elt_dest(1.2)
        β = elt_dest(2.4)
        a_dest_init_cpu = randn(rng, elt_dest, map(i -> dims[i], d_dests))
        a_dest_init = dev(a_dest_init_cpu)

        # identity ops should match contractadd!
        a_dest = copy(a_dest_init)
        TensorAlgebra.contractopadd!(
            a_dest, labels_dest,
            identity, a1, labels1,
            identity, a2, labels2,
            α, β
        )
        a_dest_ref = copy(a_dest_init)
        contractadd!(a_dest_ref, labels_dest, a1, labels1, a2, labels2, α, β)
        @test a_dest ≈ a_dest_ref

        # conj on first input
        a_dest = copy(a_dest_init)
        TensorAlgebra.contractopadd!(
            a_dest, labels_dest,
            conj, a1, labels1,
            identity, a2, labels2,
            α, β
        )
        a_dest_ref = copy(a_dest_init)
        contractadd!(a_dest_ref, labels_dest, conj.(a1), labels1, a2, labels2, α, β)
        @test a_dest ≈ a_dest_ref

        # compare against TensorOperations backend
        a_dest_to = copy(a_dest_init_cpu)
        TensorAlgebra.contractopadd!(
            a_dest_to, labels_dest,
            conj, a1_cpu, labels1,
            identity, a2_cpu, labels2,
            α, β; alg = alg_tensoroperations
        )
        @test a_dest ≈ dev(a_dest_to)

        # conj on second input
        a_dest = copy(a_dest_init)
        TensorAlgebra.contractopadd!(
            a_dest, labels_dest,
            identity, a1, labels1,
            conj, a2, labels2,
            α, β
        )
        a_dest_ref = copy(a_dest_init)
        contractadd!(a_dest_ref, labels_dest, a1, labels1, conj.(a2), labels2, α, β)
        @test a_dest ≈ a_dest_ref

        # compare against TensorOperations backend
        a_dest_to = copy(a_dest_init_cpu)
        TensorAlgebra.contractopadd!(
            a_dest_to, labels_dest,
            identity, a1_cpu, labels1,
            conj, a2_cpu, labels2,
            α, β; alg = alg_tensoroperations
        )
        @test a_dest ≈ dev(a_dest_to)

        # conj on both inputs
        a_dest = copy(a_dest_init)
        TensorAlgebra.contractopadd!(
            a_dest, labels_dest,
            conj, a1, labels1,
            conj, a2, labels2,
            α, β
        )
        a_dest_ref = copy(a_dest_init)
        contractadd!(
            a_dest_ref, labels_dest, conj.(a1), labels1, conj.(a2), labels2, α, β
        )
        @test a_dest ≈ a_dest_ref

        # compare against TensorOperations backend
        a_dest_to = copy(a_dest_init_cpu)
        TensorAlgebra.contractopadd!(
            a_dest_to, labels_dest,
            conj, a1_cpu, labels1,
            conj, a2_cpu, labels2,
            α, β; alg = alg_tensoroperations
        )
        @test a_dest ≈ dev(a_dest_to)
    end
end
@testset "scalar contraction (arraytype=$arrayt, eltype1=$elt1, eltype2=$elt2)" for arrayt in
        arraytypes,
        (elt1, elt2) in elt_pairs

    dev = adapt(arrayt)
    elt_dest = promote_type(elt1, elt2)

    rng = StableRNG(123)
    a = dev(randn(rng, elt1, (2, 3, 4, 5)))
    s_cpu = randn(rng, elt2, ())
    t_cpu = randn(rng, elt2, ())
    s = dev(s_cpu)
    t = dev(t_cpu)

    labels_a = ("i", "j", "k", "l")

    # Array-scalar contraction.
    a_dest, labels_dest = contract(a, labels_a, s, ())
    @test labels_dest == collect(labels_a)
    @test a_dest ≈ a * s_cpu[]

    # Scalar-array contraction.
    a_dest, labels_dest = contract(s, (), a, labels_a)
    @test labels_dest == collect(labels_a)
    @test a_dest ≈ a * s_cpu[]

    # Scalar-scalar contraction.
    a_dest, labels_dest = contract(s, (), t, ())
    @test isempty(labels_dest)
    @test Array(a_dest)[] ≈ s_cpu[] * t_cpu[]

    # Specify output labels.
    labels_dest_example = ("j", "l", "i", "k")
    size_dest_example = (3, 5, 2, 4)

    # Array-scalar contraction.
    a_dest = contractalign(labels_dest_example, a, labels_a, s, ())
    @test size(a_dest) == size_dest_example
    @test a_dest ≈ permutedims(a, (2, 4, 1, 3)) * s_cpu[]

    # Scalar-array contraction.
    a_dest = contractalign(labels_dest_example, s, (), a, labels_a)
    @test size(a_dest) == size_dest_example
    @test a_dest ≈ permutedims(a, (2, 4, 1, 3)) * s_cpu[]

    # Scalar-scalar contraction.
    a_dest = contractalign((), s, (), t, ())
    @test size(a_dest) == ()
    @test Array(a_dest)[] ≈ s_cpu[] * t_cpu[]

    # Array-scalar contraction.
    a_dest = dev(zeros(elt_dest, size_dest_example))
    contract!(a_dest, labels_dest_example, a, labels_a, s, ())
    @test a_dest ≈ permutedims(a, (2, 4, 1, 3)) * s_cpu[]

    # Scalar-array contraction.
    a_dest = dev(zeros(elt_dest, size_dest_example))
    contract!(a_dest, labels_dest_example, s, (), a, labels_a)
    @test a_dest ≈ permutedims(a, (2, 4, 1, 3)) * s_cpu[]

    # Scalar-scalar contraction.
    a_dest = dev(zeros(elt_dest, ()))
    contract!(a_dest, (), s, (), t, ())
    @test Array(a_dest)[] ≈ s_cpu[] * t_cpu[]
end
