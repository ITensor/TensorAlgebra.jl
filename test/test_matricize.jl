using Adapt: adapt
using LinearAlgebra: Adjoint, Diagonal, Transpose
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, isoutputview, matricize, matricizeop, matricizeop!,
    matricizeopcopy, matricizeopview, unmatricize, unmatricizecopy, unmatricizeview
using Test: @test, @test_throws, @testset

include("setup.jl")

# Not an `AbstractArray`, so none of the dense hooks apply: checks the always-safe fallbacks.
struct DummyArray end

# Ground-truth matricization: permute into `(codomain..., domain...)` order, then reshape.
function matricize_ref(a, perm_codomain, perm_domain)
    a_perm = permutedims(a, (perm_codomain..., perm_domain...))
    nrow = prod(i -> size(a, i), perm_codomain; init = 1)
    ncol = prod(i -> size(a, i), perm_domain; init = 1)
    return reshape(a_perm, (nrow, ncol))
end

@testset "maybe-view matricize (arraytype=$arrayt, eltype=$elt)" for arrayt in arraytypes,
        elt in (Float64, ComplexF64)

    dev = adapt(arrayt)
    a = dev(randn(StableRNG(123), elt, 2, 3, 4))

    # Identity bipermutation: correct values and a view aliasing `a`.
    m = matricize(a, (1,), (2, 3))
    @test m ≈ matricize_ref(a, (1,), (2, 3))
    @test Base.mightalias(m, a)

    # The codomain/domain swap is the `transpose` of a reshape, or its `adjoint` with `conj`.
    m = matricize(a, (2, 3), (1,))
    @test m ≈ matricize_ref(a, (2, 3), (1,))
    @test m isa Transpose
    @test Base.mightalias(m, a)
    m = matricizeop(conj, a, (2, 3), (1,))
    @test m ≈ conj.(matricize_ref(a, (2, 3), (1,)))
    @test m isa Adjoint
    @test Base.mightalias(m, a)

    # Every other bipermutation is a fresh permuted copy in matricized layout.
    m = matricize(a, (3, 1), (2,))
    @test m ≈ matricize_ref(a, (3, 1), (2,))
    @test m isa arrayt{elt, 2}
    @test !Base.mightalias(m, a)
    @test_throws ArgumentError matricize(a, (1,), (2,))

    # `conj` copies on the identity bipermutation, where the view would be a plain reshape.
    m = matricizeop(conj, a, (1,), (2, 3))
    @test m ≈ conj.(matricize_ref(a, (1,), (2, 3)))
    @test !Base.mightalias(m, a)
end

@testset "isoutputview (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(StableRNG(321), 2, 3, 4))

    # A dense reshape shares memory at the identity bipermutation.
    @test isoutputview(matricizeop, identity, a, (1,), (2, 3))
    @test isoutputview(matricizeop, identity, a, (), (1, 2, 3))
    @test isoutputview(matricizeop, identity, a, (1, 2, 3), ())

    # At the codomain/domain swap it is a `transpose` or `adjoint` of a reshape, with or without
    # `conj`.
    @test isoutputview(matricizeop, identity, a, (2, 3), (1,))
    @test isoutputview(matricizeop, conj, a, (2, 3), (1,))

    # Not at an interleaving, which routes through the gather branch instead.
    @test !isoutputview(matricizeop, identity, a, (3, 1), (2,))

    # And not with `conj` at the identity split, since a plain reshape cannot carry it.
    @test !isoutputview(matricizeop, conj, a, (1,), (2, 3))

    # A type without hooks declares nothing (fail-safe default) and has no aliasing form.
    @test !isoutputview(matricizeop, identity, DummyArray(), (1,), (2,))
    @test_throws MethodError matricizeopview(identity, DummyArray(), (1,), (2,))
    # Only a `DenseArray` declares the reshape a view; a strided view of one does not, even in
    # codomain-then-domain order, and still matricizes correctly through the copy path.
    a_view = view(a, :, (1:2), :)
    @test !isoutputview(matricizeop, identity, a_view, (1,), (2, 3))
    @test matricize(a_view, (1,), (2, 3)) == matricize(copy(a_view), (1,), (2, 3))

    # Writes to the shared matricization are writes to `a`.
    m = matricizeopview(identity, a, (1,), (2, 3))
    @test m == matricize_ref(a, (1,), (2, 3))
    fill!(m, 42)
    @test all(==(42), a)
end

@testset "isoutputview coherence (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    rng = StableRNG(11)
    a = dev(randn(rng, 2, 3, 4))

    # A declared share means `matricizeopview` (and so `matricize`) aliases `a`, while
    # `matricizeopcopy` never does.
    for K in 0:3
        pc = ntuple(identity, K)
        pd = ntuple(i -> K + i, 3 - K)
        if isoutputview(matricizeop, identity, a, pc, pd)
            m = matricizeopview(identity, a, pc, pd)
            @test Base.mightalias(m, a)
            @test matricize(a, pc, pd) == m
        end
        m_copy = matricizeopcopy(identity, a, pc, pd)
        @test !Base.mightalias(m_copy, a)
        @test m_copy == matricize_ref(a, pc, pd)
    end
    # The swapped split's view and copy agree.
    for op in (identity, conj)
        @test matricizeopview(op, a, (2, 3), (1,)) == matricizeopcopy(op, a, (2, 3), (1,))
    end
    for (pc, pd) in (((2, 3), (1,)), ((3, 1), (2,)))
        m = matricizeopcopy(identity, a, pc, pd)
        @test m ≈ matricize_ref(a, pc, pd)
        @test !Base.mightalias(m, a)
    end
    @test_throws ArgumentError matricizeopcopy(identity, a, (1,), (2,))

    # The allocation and write hooks compose into the copy form.
    for (pc, pd) in (((1,), (2, 3)), ((3, 1), (2,)))
        for op in (identity, conj)
            dest = TensorAlgebra.allocate_output(matricizeop, op, a, pc, pd)
            @test size(dest) == size(matricize_ref(a, pc, pd))
            matricizeop!(dest, op, a, pc, pd)
            @test dest ≈ op.(matricize_ref(a, pc, pd))
            @test dest ≈ matricizeopcopy(op, a, pc, pd)
        end
    end

    # Both destination branches of a consumer (`contractadd!`) behave: the shared-view route
    # for the identity destination bipermutation and the gather/scatter route otherwise.
    a1 = dev(randn(rng, 2, 3, 5))
    a2 = dev(randn(rng, 5, 3, 2))
    ref = TensorAlgebra.contractalign((:i, :j, :k, :l), a1, (:i, :j, :m), a2, (:m, :k, :l))
    for labels in ((:i, :j, :k, :l), (:k, :l, :i, :j), (:k, :i, :l, :j))
        perm = map(l -> findfirst(==(l), (:i, :j, :k, :l)), labels)
        dest = dev(randn(rng, map(d -> size(ref, d), perm)...))
        expected = permutedims(ref, perm) .+ 2.0 .* dest
        TensorAlgebra.contractadd!(
            dest,
            labels,
            a1,
            (:i, :j, :m),
            a2,
            (:m, :k, :l),
            1.0,
            2.0
        )
        @test dest ≈ expected
    end
end

@testset "view branch tracks source mutations, copy branch does not (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    rng = StableRNG(7)

    # Views at the identity and swapped bipermutations track an in-place update of `a`.
    for (pc, pd) in (((1,), (2, 3)), ((2, 3), (1,)))
        a = dev(randn(rng, 2, 3, 4))
        m = matricize(a, pc, pd)
        a .= dev(randn(rng, 2, 3, 4))
        @test m ≈ matricize_ref(a, pc, pd)
    end

    # A permuted copy is independent of later updates to `a`.
    a = dev(randn(rng, 2, 3, 4))
    m = matricize(a, (3, 1), (2,))
    snapshot = copy(m)
    a .= a .+ 1
    @test m == snapshot
end

@testset "unmatricize view and copy (arraytype=$arrayt, eltype=$elt)" for arrayt in
        arraytypes,
        elt in (Float64, ComplexF64)

    dev = adapt(arrayt)
    rng = StableRNG(5)
    axes_codomain = (Base.OneTo(2), Base.OneTo(3))
    axes_domain = (Base.OneTo(4),)

    # A dense matrix unfolds as a reshape that shares its memory.
    m = dev(randn(rng, elt, 6, 4))
    ref = reshape(m, 2, 3, 4)
    @test isoutputview(unmatricize, m, axes_codomain, axes_domain)
    a = unmatricizeview(m, axes_codomain, axes_domain)
    @test a == ref
    @test Base.mightalias(a, m)
    @test unmatricize(m, axes_codomain, axes_domain) == a

    # The copy is the same array in new storage of the same kind.
    a = unmatricizecopy(m, axes_codomain, axes_domain)
    @test a == ref
    @test a isa arrayt{elt, 3}
    @test !Base.mightalias(a, m)

    # A lazy wrapper is not a view by default, and its copy is still correct.
    @test !isoutputview(unmatricize, transpose(m), (Base.OneTo(4),), (Base.OneTo(6),))
    @test unmatricizecopy(transpose(m), (Base.OneTo(4),), (Base.OneTo(6),)) ==
        copy(transpose(m))

    # A `Diagonal` is its own view at a `{1,1}` split, and densifies on its storage otherwise.
    d_host = Diagonal(randn(rng, elt, 4))
    d = Diagonal(dev(d_host.diag))
    ax = (Base.OneTo(4),)
    @test isoutputview(unmatricize, d, ax, ax)
    @test unmatricizeview(d, ax, ax) === d
    @test !isoutputview(unmatricize, d, (Base.OneTo(2), Base.OneTo(2)), ax)
    a = unmatricizecopy(d, (Base.OneTo(2), Base.OneTo(2)), ax)
    @test a isa arrayt{elt, 3}
    @test a == dev(reshape(Matrix(d_host), 2, 2, 4))

    @test_throws MethodError unmatricizeview(DummyArray(), (), ())
end
