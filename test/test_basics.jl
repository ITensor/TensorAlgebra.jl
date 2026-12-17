import TensorAlgebra
using Adapt: adapt
using StableRNGs: StableRNG
using TensorAlgebra: BiTuple, bipermutedims, bipermutedims!, length_codomain, length_domain,
    matricize, unmatricize, unmatricize!, unmatricizeadd!
using Test: @test, @test_throws, @testset

include("setup.jl")

# Permuting and reshaping don't branch on the element type, so one real and one complex type
# suffice.
const elts = (Float32, ComplexF64)

@testset "TensorAlgebra" begin
    @testset "misc" begin
        t = (1, 2, 3)
        bt = BiTuple((1, 2), (3,))
        @test length_codomain(t) == 3
        @test length_codomain(bt) == 2
        @test length_domain(t) == 0
        @test length_domain(bt) == 1
    end

    @testset "trivialrange" begin
        @test TensorAlgebra.trivialrange(Base.OneTo{Int}) === Base.OneTo(1)
        @test TensorAlgebra.trivialrange(Base.OneTo(5)) === Base.OneTo(1)
    end

    @testset "bipermutedims (arraytype=$arrayt, eltype=$elt)" for arrayt in arraytypes,
            elt in elts

        dev = adapt(arrayt)
        a = dev(randn(elt, 2, 3, 4, 5))
        a_perm = bipermutedims(a, BiTuple((3, 1), (2, 4)))
        @test a_perm == permutedims(a, (3, 1, 2, 4))

        a = dev(randn(elt, 2, 3, 4, 5))
        a_perm = bipermutedims(a, (3, 1), (2, 4))
        @test a_perm == permutedims(a, (3, 1, 2, 4))

        a = dev(randn(elt, 2, 3, 4, 5))
        a_perm = similar(a, (4, 2, 3, 5))
        bipermutedims!(a_perm, a, BiTuple((3, 1), (2, 4)))
        @test a_perm == permutedims(a, (3, 1, 2, 4))

        a = dev(randn(elt, 2, 3, 4, 5))
        a_perm = similar(a, (4, 2, 3, 5))
        bipermutedims!(a_perm, a, (3, 1), (2, 4))
        @test a_perm == permutedims(a, (3, 1, 2, 4))
    end
    @testset "matricize (arraytype=$arrayt, eltype=$elt)" for arrayt in arraytypes,
            elt in elts

        dev = adapt(arrayt)
        a = dev(randn(elt, 2, 3, 4, 5))

        a_fused = matricize(a, (1, 2), (3, 4))
        @test eltype(a_fused) === elt
        @test a_fused ≈ reshape(a, 6, 20)
        a_fused = matricize(a, (3, 1), (2, 4))
        @test eltype(a_fused) === elt
        @test a_fused ≈ reshape(permutedims(a, (3, 1, 2, 4)), (8, 15))
        a_fused = matricize(a, (3, 1, 2), (4,))
        @test eltype(a_fused) === elt
        @test a_fused ≈ reshape(permutedims(a, (3, 1, 2, 4)), (24, 5))
        a_fused = matricize(a, (2, 4), (3, 1))
        @test eltype(a_fused) === elt
        @test a_fused ≈ reshape(permutedims(a, (2, 4, 3, 1)), (15, 8))

        # Degenerate splits: everything in the domain, then everything in the codomain.
        a_fused = matricize(a, (), (1, 2, 3, 4))
        @test eltype(a_fused) === elt
        @test a_fused ≈ reshape(a, (1, 120))
        a_fused = matricize(a, (1, 2, 3, 4), ())
        @test eltype(a_fused) === elt
        @test a_fused ≈ reshape(a, (120, 1))

        @test_throws MethodError matricize(a, (1, 2), (3,), (4,))
        @test_throws MethodError matricize(a, (1, 2, 3, 4))
        @test_throws ArgumentError matricize(a, (1, 2), (3,))

        v = dev(ones(elt, 2))
        a_fused = matricize(v, (1,), ())
        @test eltype(a_fused) === elt
        @test a_fused ≈ dev(ones(elt, 2, 1))
        a_fused = matricize(v, (), (1,))
        @test eltype(a_fused) === elt
        @test a_fused ≈ dev(ones(elt, 1, 2))

        a_fused = matricize(dev(ones(elt)), (), ())
        @test eltype(a_fused) === elt
        @test a_fused ≈ dev(ones(elt, 1, 1))
    end

    @testset "matricizeop (arraytype=$arrayt, eltype=$elt)" for arrayt in arraytypes,
            elt in elts

        dev = adapt(arrayt)
        rng = StableRNG(123)
        a = dev(randn(rng, elt, 2, 3, 4))

        # identity op: should match matricize exactly
        m = TensorAlgebra.matricizeop(identity, a, (1,), (2, 3))
        m_ref = matricize(a, (1,), (2, 3))
        @test m ≈ m_ref

        m = TensorAlgebra.matricizeop(identity, a, (3, 1), (2,))
        m_ref = matricize(a, (3, 1), (2,))
        @test m ≈ m_ref

        m = TensorAlgebra.matricizeop(identity, a, (2, 3), (1,))
        m_ref = matricize(a, (2, 3), (1,))
        @test m ≈ m_ref

        # conj op
        m = TensorAlgebra.matricizeop(conj, a, (1,), (2, 3))
        m_ref = conj.(matricize(a, (1,), (2, 3)))
        @test m ≈ m_ref

        m = TensorAlgebra.matricizeop(conj, a, (3, 1), (2,))
        m_ref = conj.(matricize(a, (3, 1), (2,)))
        @test m ≈ m_ref
    end

    @testset "unmatricize (arraytype=$arrayt, eltype=$elt)" for arrayt in arraytypes,
            elt in elts

        dev = adapt(arrayt)
        a0 = dev(randn(elt, 2, 3, 4, 5))
        axes0 = axes(a0)
        m = reshape(a0, 6, 20)

        a = unmatricize(m, axes0[1:2], axes0[3:4])
        @test eltype(a) === elt
        @test a ≈ a0

        perm_codomain = (4, 2)
        perm_domain = (1, 3)
        invperm_codomain = (3, 2)
        invperm_domain = (4, 1)
        perm = (4, 2, 1, 3)
        a = similar(a0)
        unmatricize!(a, m, (1, 2), (3, 4))
        @test a ≈ a0

        m1 = matricize(a0, perm_codomain, perm_domain)
        a = similar(a0)
        unmatricize!(a, m1, perm_codomain, perm_domain)
        @test a ≈ a0

        a1 = permutedims(a0, perm)
        a = similar(a1)
        unmatricize!(a, m, invperm_codomain, invperm_domain)
        @test a ≈ a1

        # `unmatricizeadd!` accumulates during the scatter; `unmatricize!` is its `(1, 0)` case.
        α, β = elt(2), elt(-3)
        a = dev(randn(elt, size(a1)))
        a_expected = α * a1 + β * a
        unmatricizeadd!(a, m, invperm_codomain, invperm_domain, α, β)
        @test a ≈ a_expected
        a = dev(fill(elt(NaN), size(a1)))
        unmatricizeadd!(a, m, invperm_codomain, invperm_domain, α, false)
        @test a ≈ α * a1

        a = unmatricize(reshape(a0, 1, 120), (), axes0)
        @test eltype(a) === elt
        @test a ≈ a0

        a = unmatricize(reshape(a0, 120, 1), axes0, ())
        @test eltype(a) === elt
        @test a ≈ a0

        # The rows must be the fused codomain and the columns the fused domain, so a
        # matrix with the right element count but the wrong split is rejected.
        @test_throws DimensionMismatch unmatricize(m, (), axes0)
        @test_throws DimensionMismatch unmatricize(m, axes0, ())

        m = dev(randn(elt, 1, 1))
        a = unmatricize(m, (), ())
        @test a isa arrayt{elt, 0}
        @test Array(a)[] == Array(m)[1, 1]

        @test_throws ArgumentError unmatricize!(m, m, (1, 2), (3,))
    end
end
