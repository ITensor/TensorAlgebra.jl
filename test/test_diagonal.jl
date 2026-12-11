using Adapt: adapt
using LinearAlgebra: Diagonal, diag
using TensorAlgebra: TensorAlgebra
using Test: @test, @test_broken, @test_throws, @testset

include("setup.jl")

@testset "Diagonal TensorAlgebra interface (arraytype=$arrayt, eltype=$elt)" for arrayt in
        arraytypes,
        elt in (Float64, ComplexF64)

    dev = adapt(arrayt)
    d = Diagonal(dev(elt[2, 3, 4]))

    @testset "bipermutedims preserves Diagonal" begin
        b1 = TensorAlgebra.bipermutedims(d, (1,), (2,))
        @test b1 isa Diagonal
        @test b1 !== d
        @test b1 == d
        # A 2D transpose of a Diagonal is the same Diagonal.
        b2 = TensorAlgebra.bipermutedims(d, (2,), (1,))
        @test b2 isa Diagonal
        @test b2 == d
    end

    @testset "permutedimsop applies the op to the data" begin
        dz = Diagonal(dev(elt <: Complex ? elt[1 + 2im, 3 - im, 2im] : elt[1, 3, 2]))
        p = TensorAlgebra.permutedimsop(conj, dz, (1,), (2,))
        @test p isa Diagonal
        @test p == conj(dz)
    end

    @testset "allocate_output returns a Diagonal of the same size" begin
        out = TensorAlgebra.allocate_output(
            TensorAlgebra.permutedimsop, identity, d, (1,), (2,)
        )
        @test out isa Diagonal
        @test size(out) == size(d)
        @test eltype(out) === elt
    end

    @testset "scaleadd! accumulates onto a Diagonal" begin
        dest = Diagonal(dev(elt[1, 1, 1]))
        # `scaleadd!(dest, src, α, β)` computes `α * src + β * dest`.
        TensorAlgebra.scaleadd!(dest, d, elt(2), elt(1))
        @test dest isa Diagonal
        @test dest == Diagonal(dev(elt[5, 7, 9]))
    end

    @testset "matricize(1, 1) is the identity reshape" begin
        m = TensorAlgebra.matricize(d, (1,), (2,))
        @test m === d
    end

    @testset "unmatricize round-trips a Diagonal on its own {1,1} axes" begin
        ax = axes(d, 1)
        back = TensorAlgebra.unmatricize(d, (ax,), (ax,))
        @test back === d
    end

    @testset "unmatricize densifies a genuine bond-split" begin
        d4_cpu = Diagonal(elt[1, 2, 3, 4])
        d4 = Diagonal(dev(d4_cpu.diag))
        axes_codomain = (Base.OneTo(2), Base.OneTo(2))
        axes_domain = (Base.OneTo(4),)
        t = TensorAlgebra.unmatricize(d4, axes_codomain, axes_domain)
        @test !(t isa Diagonal)
        @test t == dev(reshape(Array(d4_cpu), 2, 2, 4))
    end

    @testset "unmatricize errors on a mismatched {1,1} split" begin
        wrong = Base.OneTo(length(diag(d)) + 1)
        @test_throws DimensionMismatch TensorAlgebra.unmatricize(d, (wrong,), (wrong,))
    end

    @testset "matrix functions preserve Diagonal" begin
        dp = Diagonal(dev(elt[4, 9, 16]))
        s = TensorAlgebra.sqrt(dp, ("i", "j"), ("i",), ("j",))
        @test s isa Diagonal
        @test s ≈ sqrt(dp)
        e = TensorAlgebra.exp(dp, ("i", "j"), ("i",), ("j",))
        @test e isa Diagonal
        @test e ≈ exp(dp)
    end

    @testset "the matricize hooks cohere on the aliasing split" begin
        dz = Diagonal(dev(elt <: Complex ? elt[1 + 2im, 3 - im, 2im] : elt[1, 3, 2]))
        for op in (identity, conj), (pc, pd) in (((1,), (2,)), ((2,), (1,)))
            ref = TensorAlgebra.matricizeop(op, dz, pc, pd)
            if TensorAlgebra.isoutputview(TensorAlgebra.matricizeop, op, dz, pc, pd)
                m = TensorAlgebra.matricizeopview(op, dz, pc, pd)
                @test Base.mightalias(m, dz)
                @test m == ref
            end
            m_copy = TensorAlgebra.matricizeopcopy(op, dz, pc, pd)
            @test !Base.mightalias(m_copy, dz)
            @test m_copy == ref
        end
        # Only the identity op on the untransposed split aliases. `matricizeopview` hands back
        # `dz` itself, so a declared share under `conj` would silently skip the conjugation.
        @test TensorAlgebra.isoutputview(
            TensorAlgebra.matricizeop,
            identity,
            dz,
            (1,),
            (2,)
        )
        @test !TensorAlgebra.isoutputview(TensorAlgebra.matricizeop, conj, dz, (1,), (2,))

        dest = Diagonal(dev(zeros(elt, 3)))
        src = Diagonal(dev(elt[7, 8, 9]))
        @test TensorAlgebra.unmatricize!(dest, src, Val(1)) === dest
        @test dest == src
    end

    @testset "one and one! preserve Diagonal" begin
        Id = Diagonal(dev(ones(elt, 3)))
        for got in (
                TensorAlgebra.one(d, ("i", "j"), ("i",), ("j",)),
                TensorAlgebra.one(d, Val(1)),
                TensorAlgebra.one(d, (1,), (2,)),
                TensorAlgebra.one(d, (2,), (1,)),
            )
            @test got isa Diagonal
            @test got == Id
        end
        # The allocating forms treat `d` as a shape prototype and leave it alone.
        @test d == Diagonal(dev(elt[2, 3, 4]))

        dfill = Diagonal(dev(elt[5, 6, 7]))
        @test TensorAlgebra.one!(dfill, Val(1)) === dfill
        @test dfill == Id
    end

    @testset "contract stays Diagonal on the matmul pattern, densifies otherwise" begin
        d2 = Diagonal(dev(elt[10, 20, 30]))
        # One contracted leg: the matmul/endomorphism pattern stays Diagonal.
        c2, = TensorAlgebra.contract(d, ("i", "k"), d2, ("k", "j"))
        @test c2 isa Diagonal
        @test c2 ≈ d * d2
        # All transpose variants of the single-contracted-leg pattern stay Diagonal.
        for (l1, l2) in (
                (("i", "k"), ("j", "k")),
                (("k", "i"), ("k", "j")),
                (("k", "i"), ("j", "k")),
            )
            # With exactly one operand transposed, the JLArray path reaches LinearAlgebra's
            # `mul!` into a `Diagonal` destination with a dense operand, which scalar-indexes.
            if nameof(arrayt) === :JLArray && (l1[1] == "k") != (l2[2] == "k")
                @test_broken (TensorAlgebra.contract(d, l1, d2, l2); true)
                continue
            end
            ct, = TensorAlgebra.contract(d, l1, d2, l2)
            @test ct isa Diagonal
            @test ct ≈ d * d2
        end
        # Both legs contracted: a scalar.
        c0, = TensorAlgebra.contract(d, ("i", "j"), d2, ("i", "j"))
        @test ndims(c0) == 0
        @test Array(c0)[] ≈ sum(diag(d) .* diag(d2))
        # A destination bipermutation that groups both free legs on one side is a `{2,0}` map,
        # not representable as a `Diagonal`, so it densifies rather than erroring.
        cc = TensorAlgebra.contractpermopalign(
            (1,), (2,), conj, d, (1,), (2,), conj, d2, (1,), (2,)
        )
        @test cc isa Diagonal
        @test cc ≈ conj(d) * conj(d2)
        cs = TensorAlgebra.contractpermopscalealign(
            (1,), (2,), identity, d, (1,), (2,), identity, d2, (1,), (2,), im
        )
        @test cs isa Diagonal{<:Complex}
        @test cs ≈ im * d * d2
        ps = TensorAlgebra.bipermutedimsopscale(identity, d, (2,), (1,), im)
        @test ps isa Diagonal{<:Complex}
        @test ps ≈ im * d
        cg = TensorAlgebra.contractpermalign((1, 2), (), d, (1,), (2,), d2, (1,), (2,))
        @test !(cg isa Diagonal)
        @test cg ≈ d * d2
        # No contracted legs: a rank-4 outer product, densified.
        c4, = TensorAlgebra.contract(d, ("i", "j"), d2, ("k", "l"))
        @test !(c4 isa Diagonal)
        @test ndims(c4) == 4
        # Diagonal times dense: densifies.
        a = dev(reshape(elt[1:9;], 3, 3))
        cda, = TensorAlgebra.contract(d, ("i", "k"), a, ("k", "j"))
        @test !(cda isa Diagonal)
        @test cda ≈ d * a
        # Mixed element types promote through the product.
        dc = Diagonal(dev(ComplexF64[1 + im, 2, 3im]))
        cmix, = TensorAlgebra.contract(d, ("i", "k"), dc, ("k", "j"))
        @test cmix isa Diagonal
        @test eltype(cmix) === ComplexF64
        @test cmix ≈ d * dc
    end
end

@testset "similar_map of a Diagonal keeps its storage type (arraytype=$arrayt)" for arrayt in
    arraytypes

    d = Diagonal(adapt(arrayt)(randn(3)))
    m = TensorAlgebra.similar_map(
        d,
        Float32,
        (Base.OneTo(3), Base.OneTo(2)),
        (Base.OneTo(2),)
    )
    @test m isa arrayt{Float32, 3}
    @test size(m) == (3, 2, 2)
    m = TensorAlgebra.similar_map(d, (Base.OneTo(3),), (Base.OneTo(4),))
    @test m isa arrayt{Float64, 2}
    @test size(m) == (3, 4)
end

@testset "contracting a Diagonal to rank 3 keeps its storage type (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    d_cpu = Diagonal(randn(3))
    a_cpu = randn(3, 2, 2)
    d = Diagonal(dev(d_cpu.diag))
    a = dev(a_cpu)
    ref = reshape(d_cpu * reshape(a_cpu, 3, 4), 3, 2, 2)
    r, labels_r = TensorAlgebra.contract(d, (:i, :j), a, (:j, :k, :l))
    @test r isa arrayt{Float64, 3}
    @test labels_r == [:i, :k, :l]
    @test Array(r) ≈ ref
    r, labels_r = TensorAlgebra.contract(a, (:j, :k, :l), d, (:j, :i))
    @test r isa arrayt{Float64, 3}
    @test Array(r) ≈ permutedims(ref, (2, 3, 1))
end

@testset "zero! and scale! of a Diagonal (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    v = randn(3)
    d = Diagonal(dev(copy(v)))
    @test TensorAlgebra.scale!(d, 2) === d
    @test d.diag isa arrayt{Float64, 1}
    @test Array(d.diag) ≈ 2 * v
    @test TensorAlgebra.zero!(d) === d
    @test d.diag isa arrayt{Float64, 1}
    @test iszero(Array(d.diag))
end
