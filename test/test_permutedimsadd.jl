using Adapt: adapt
using StridedViews: StridedView, isstrided
using TensorAlgebra: TensorAlgebra, ConjBroadcasted, DefaultAlgorithm, DirectContract,
    DirectPermute, MatricizeContract, NativeBackend, PermutedDims, add!, bipermutedimsadd!,
    bipermutedimsop, bipermutedimsop!, bipermutedimsopadd!, permuteddims, permutedimsadd!,
    permutedimsop, permutedimsop!, permutedimsopadd!, scaleadd!
using Test: @test, @test_throws, @testset

include("setup.jl")

# A non-`AbstractArray` operand, to check that `permuteddims` falls back to `PermutedDims`.
struct NotAnArray{P}
    parent::P
end
Base.ndims(a::NotAnArray) = ndims(a.parent)
Base.eltype(a::NotAnArray) = eltype(a.parent)
Base.axes(a::NotAnArray, d::Int) = axes(a.parent, d)

@testset "[permutedims]add!" begin
    @testset "scaleadd!(b, a, α, β) (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a = dev(randn(2, 2, 2))
        α = 2
        for β in (0, 3)
            b = dev(randn(2, 2, 2))
            b′ = copy(b)
            scaleadd!(b′, a, α, β)
            @test b′ ≈ β * b + α * a
        end
    end
    @testset "scaleadd!(b, a::PermutedDimsArray, α, β) (arraytype=$arrayt)" for arrayt in
        arraytypes

        dev = adapt(arrayt)
        a = dev(randn(2, 2, 2))
        α = 2
        for β in (0, 3)
            b = dev(randn(2, 2, 2))
            b′ = copy(b)
            scaleadd!(b′, PermutedDimsArray(a, (3, 1, 2)), α, β)
            @test b′ ≈ β * b + α * permutedims(a, (3, 1, 2))
        end
    end
    @testset "add!(b, a) (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a = dev(randn(2, 2, 2))
        b = dev(randn(2, 2, 2))
        b′ = copy(b)
        add!(b′, a)
        @test b′ ≈ b + a
    end
    @testset "permutedimsadd! (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a = dev(randn(2, 2, 2))
        perm = (3, 1, 2)
        α = 2
        for β in (0, 3)
            b = dev(randn(2, 2, 2))
            b′ = copy(b)
            permutedimsadd!(b′, a, perm, α, β)
            @test b′ ≈ β * b + α * permutedims(a, perm)
        end
    end
    @testset "bipermutedimsopadd! unwraps PermutedDimsArray src (arraytype=$arrayt)" for arrayt in
        arraytypes

        dev = adapt(arrayt)
        parent = dev(randn(2, 3, 4, 5))
        w = (3, 1, 4, 2)
        src = PermutedDimsArray(parent, w)
        for (pc, pd) in (((1, 2, 3, 4), ()), ((2, 4), (1, 3)), ((3, 1), (2, 4)))
            perm = (pc..., pd...)
            ref = permutedims(permutedims(parent, w), perm)
            for β in (0, 3)
                dest = dev(randn(size(ref)...))
                dest′ = copy(dest)
                bipermutedimsopadd!(dest′, identity, src, pc, pd, 2, β)
                @test dest′ ≈ β * dest + 2 * ref
            end
        end
    end
    @testset "permuteddims dispatch (arraytype=$arrayt)" for arrayt in arraytypes
        a = adapt(arrayt)(randn(2, 3, 4))
        # An `AbstractArray` gets a `Base.PermutedDimsArray` view.
        @test permuteddims(a, (3, 1, 2)) isa PermutedDimsArray
        @test permuteddims(a, (3, 1, 2)) == permutedims(a, (3, 1, 2))
        # Any other operand gets a generic `PermutedDims` node wrapping it unchanged.
        x = NotAnArray(a)
        p = permuteddims(x, (3, 1, 2))
        @test p isa PermutedDims
        @test parent(p) === x
    end
    @testset "TensorAlgebra.PermutedDimsArray (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a = dev(randn(2, 3, 4))
        perm = (3, 1, 2)
        p = TensorAlgebra.PermutedDimsArray(a, perm)
        @test p isa AbstractArray{Float64, 3}
        @test parent(p) === a
        @test size(p) == (4, 2, 3)
        @test axes(p) == map(Base.OneTo, (4, 2, 3))
        @test similar(p) isa arrayt{Float64, 3}
        @test size(similar(p)) == size(p)
        @test copy(p) isa arrayt{Float64, 3}
        @test copy(p) == permutedims(a, perm)
        dest = dev(zeros(4, 2, 3))
        @test copyto!(dest, p) === dest
        @test dest == permutedims(a, perm)
        @test_throws ArgumentError TensorAlgebra.PermutedDimsArray(a, (1, 1, 2))
        @test_throws ArgumentError TensorAlgebra.PermutedDimsArray(a, (2, 1))
        # Permuting again combines the permutations rather than nesting wrappers.
        pp = permuteddims(p, (2, 3, 1))
        @test pp isa TensorAlgebra.PermutedDimsArray{Float64, 3, typeof(a)}
        @test parent(pp) === a
        @test pp == permutedims(permutedims(a, perm), (2, 3, 1))
        @test permuteddims(p, invperm(perm)) == a
        @test parent(TensorAlgebra.PermutedDimsArray(p, (2, 3, 1))) === p
        # Comparisons and reductions go through the parent, as kernels on a GPU parent.
        @test p == permutedims(a, perm)
        @test permutedims(a, perm) == p
        @test p == TensorAlgebra.PermutedDimsArray(permutedims(a, (2, 1, 3)), (3, 2, 1))
        @test p != 2 .* permutedims(a, perm)
        @test p != a
        @test sum(p) ≈ sum(Array(a))
        @test maximum(p) == maximum(Array(a))
        @test mapreduce(abs2, +, p) ≈ sum(abs2, Array(a))
        @test Array(sum(p; dims = 2)) ≈ sum(permutedims(Array(a), perm); dims = 2)
        @test adapt(Array, p) isa
            TensorAlgebra.PermutedDimsArray{Float64, 3, Array{Float64, 3}}
        @test adapt(Array, p) == permutedims(Array(a), perm)
        @test TensorAlgebra.conjed(conj(permutedims(a, perm))) == p
        @test p == TensorAlgebra.conjed(conj(permutedims(a, perm)))
        # `conj` is eager, as for any array, and `conjed` is the lazy form.
        ac = dev(randn(ComplexF64, 2, 3, 4))
        pc = TensorAlgebra.PermutedDimsArray(ac, perm)
        @test conj(pc) isa arrayt{ComplexF64, 3}
        @test conj(pc) == conj(permutedims(ac, perm))
        @test conj(p) === p
        # The lazy conjugate goes inside the permutation.
        cpc = TensorAlgebra.conjed(pc)
        @test cpc isa TensorAlgebra.PermutedDimsArray{ComplexF64, 3}
        @test parent(cpc) isa TensorAlgebra.ConjArray
        @test TensorAlgebra.conjed(cpc) === pc
        @test copy(cpc) isa arrayt{ComplexF64, 3}
        @test copy(cpc) == conj(permutedims(ac, perm))
        destc = dev(zeros(ComplexF64, 4, 2, 3))
        @test copyto!(destc, cpc) == conj(permutedims(ac, perm))
        @test cpc == conj(permutedims(ac, perm))
        @test conj(permutedims(ac, perm)) == cpc
        @test cpc != permutedims(ac, perm)
        @test cpc == TensorAlgebra.conjed(TensorAlgebra.conjed(cpc))
        @test sum(cpc) ≈ conj(sum(Array(ac)))
        @test Array(sum(cpc; dims = 2)) ≈ sum(conj(permutedims(Array(ac), perm)); dims = 2)
        @test_throws ArgumentError p[4, 1, 2]
        @test_throws ArgumentError p[4, 1, 2] = 7
        @test collect(p) == permutedims(Array(a), perm)
        @test Array(p) isa Array{Float64, 3}
        @test Array(p) == permutedims(Array(a), perm)
        @test startswith(
            sprint(show, MIME"text/plain"(), p),
            "lazily permuted by (3, 1, 2) "
        )
        if arrayt === Array
            # A reduction visits the elements in the view's order, so it is correct for an
            # operation that is not commutative.
            @test mapreduce(x -> [x], vcat, p) == vec(permutedims(a, perm))
            # Broadcasting keeps the wrapper, so a nonlinear broadcast would index it.
            @test_throws ArgumentError exp.(p)
            @test isstrided(p)
            @test StridedView(p) == permutedims(a, perm)
            @test sprint(show, p) ==
                "TensorAlgebra.PermutedDimsArray($(sprint(show, a)), (3, 1, 2))"
        end
        # Any operand with `ndims`, `eltype` and `axes` can be wrapped.
        x = NotAnArray(Array(a))
        px = TensorAlgebra.PermutedDimsArray(x, perm)
        @test px isa TensorAlgebra.PermutedDimsArray{Float64, 3}
        @test parent(px) === x
        @test axes(px) == map(Base.OneTo, (4, 2, 3))
    end
    @testset "bipermutedimsopadd! unwraps $wrap_permuted src (arraytype=$arrayt)" for arrayt in
            arraytypes,
            wrap_permuted in (PermutedDims, TensorAlgebra.PermutedDimsArray)

        dev = adapt(arrayt)
        parent = dev(randn(2, 3, 4, 5))
        w = (3, 1, 4, 2)
        src = wrap_permuted(parent, w)
        for (pc, pd) in (((1, 2, 3, 4), ()), ((2, 4), (1, 3)), ((3, 1), (2, 4)))
            perm = (pc..., pd...)
            ref = permutedims(permutedims(parent, w), perm)
            for β in (0, 3)
                dest = dev(randn(size(ref)...))
                dest′ = copy(dest)
                bipermutedimsopadd!(dest′, identity, src, pc, pd, 2, β)
                @test dest′ ≈ β * dest + 2 * ref
            end
        end
    end
    @testset "bipermutedimsopadd! unwraps ConjBroadcasted src (arraytype=$arrayt)" for arrayt in
        arraytypes

        dev = adapt(arrayt)
        parent = dev(randn(ComplexF64, 2, 3, 4, 5))
        src = ConjBroadcasted(parent)
        for (pc, pd) in (((1, 2, 3, 4), ()), ((2, 4), (1, 3)), ((3, 1), (2, 4)))
            perm = (pc..., pd...)
            # `op = identity` composes with the wrapper's `conj`: result is the conjugated,
            # permuted parent.
            ref_conj = permutedims(conj(parent), perm)
            # `op = conj` cancels the wrapper's `conj`: result is the bare permuted parent.
            ref_id = permutedims(parent, perm)
            for β in (0, 3)
                dest = dev(randn(ComplexF64, size(ref_conj)...))
                dest′ = copy(dest)
                bipermutedimsopadd!(dest′, identity, src, pc, pd, 2, β)
                @test dest′ ≈ β * dest + 2 * ref_conj

                dest′ = copy(dest)
                bipermutedimsopadd!(dest′, conj, src, pc, pd, 2, β)
                @test dest′ ≈ β * dest + 2 * ref_id
            end
        end
    end
    @testset "scaleadd!(b, ConjBroadcasted(a)) matches eager conj (arraytype=$arrayt)" for arrayt in
        arraytypes

        dev = adapt(arrayt)
        a = dev(randn(ComplexF64, 2, 3, 4))
        α = 2
        for β in (0, 3)
            b = dev(randn(ComplexF64, 2, 3, 4))
            b_lazy = copy(b)
            b_eager = copy(b)
            scaleadd!(b_lazy, ConjBroadcasted(a), α, β)
            scaleadd!(b_eager, conj(a), α, β)
            @test b_lazy ≈ b_eager
        end
    end
    @testset "bipermutedimsopadd! 0-dim with β=0 must not read dest (arraytype=$arrayt, eltype=$T)" for arrayt in
            arraytypes,
            T in (Float64, BigFloat)

        # Device arrays need an isbits element type.
        isbitstype(T) || arrayt === Array || continue
        dev = adapt(arrayt)
        # With β=0, `dest` is write-only by BLAS convention; its contents need not be
        # defined. For element types whose `undef` storage is unreadable (e.g. mutable
        # `BigFloat`), reading the slot would throw `UndefRefError`.
        src = dev(fill(T(7)))
        for op in (identity, conj)
            dest = similar(src)
            bipermutedimsopadd!(dest, op, src, (), (), true, false)
            @test Array(dest)[] == op(T(7))
        end
        # With β nonzero, both reads and writes go through with the accumulating
        # semantics `dest = β * dest + α * op(src)`.
        dest = dev(fill(T(2)))
        bipermutedimsopadd!(dest, identity, src, (), (), T(3), T(5))
        @test Array(dest)[] == 3 * 7 + 5 * 2
    end
    @testset "permutedims / permutedims! (out-of-place, arraytype=$arrayt)" for arrayt in
        arraytypes

        dev = adapt(arrayt)
        a = dev(randn(2, 3, 4))
        ref = permutedims(a, (3, 1, 2))
        # Flat form reorders all dimensions; on a dense array the bipartition form
        # ignores the split and stores the result flat in the concatenated order.
        @test TensorAlgebra.permutedims(a, (3, 1, 2)) == ref
        @test TensorAlgebra.permutedims(a, (3, 1), (2,)) == ref
        @test TensorAlgebra.permutedims(a, (), (3, 1, 2)) == ref
        dest = dev(zeros(4, 2, 3))
        @test TensorAlgebra.permutedims!(dest, a, (3, 1, 2)) === dest
        @test dest == ref
        dest = dev(zeros(4, 2, 3))
        TensorAlgebra.permutedims!(dest, a, (3, 1), (2,))
        @test dest == ref
        dest = dev(zeros(4, 2, 3))
        TensorAlgebra.permutedims!(dest, a, (), (3, 1, 2))
        @test dest == ref
    end
    @testset "permutedimsopadd! (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a = dev(randn(ComplexF64, 2, 2, 2))
        perm = (3, 1, 2)
        α = 2
        for β in (0, 3)
            b = dev(randn(ComplexF64, 2, 2, 2))
            b′ = copy(b)
            permutedimsopadd!(b′, conj, a, perm, α, β)
            @test b′ ≈ β * b + α * permutedims(conj(a), perm)
        end
        # identity op should match permutedimsadd!
        for β in (0, 3)
            b = dev(randn(ComplexF64, 2, 2, 2))
            b′ = copy(b)
            b″ = copy(b)
            permutedimsopadd!(b′, identity, a, perm, α, β)
            permutedimsadd!(b″, a, perm, α, β)
            @test b′ ≈ b″
        end
    end
end

@testset "permute variants (arraytype=$arrayt, eltype=$elt)" for arrayt in arraytypes,
        elt in (Float64, ComplexF64)

    dev = adapt(arrayt)
    a = dev(randn(elt, 2, 3, 4))
    pc, pd = (3, 1), (2,)
    perm = (pc..., pd...)
    α, β = elt(2), elt(3)
    for op in (identity, conj)
        ref = op.(permutedims(a, perm))
        @test permutedimsop(op, a, perm) ≈ ref
        @test permutedimsop(op, a, pc, pd) ≈ ref
        @test bipermutedimsop(op, a, pc, pd) ≈ ref
        dest = TensorAlgebra.allocate_output(permutedimsop, op, a, pc, pd)
        @test dest isa arrayt{elt, 3}
        @test axes(dest) == axes(ref)
        @test TensorAlgebra.bipermutedimsopscale(op, a, pc, pd, 2) ≈ 2 * ref
        b = TensorAlgebra.bipermutedimsopscale(op, a, pc, pd, im)
        @test eltype(b) === complex(elt)
        @test b ≈ im * ref
        b! = zero(b)
        TensorAlgebra.bipermutedimsopscale!(b!, op, a, pc, pd, im)
        @test b! ≈ b
        c = dev(randn(elt, size(ref)))
        s = TensorAlgebra.bipermutedimsopadd(c, op, a, pc, pd, 2, im)
        @test eltype(s) === complex(elt)
        @test s ≈ im * c + 2 * ref
        for f! in (
                dest -> permutedimsop!(dest, op, a, perm),
                dest -> permutedimsop!(dest, op, a, pc, pd),
                dest -> bipermutedimsop!(dest, op, a, pc, pd),
            )
            dest = dev(zeros(elt, size(ref)))
            @test f!(dest) === dest
            @test dest ≈ ref
        end
        dest = dev(randn(elt, size(ref)))
        expected = α * ref + β * dest
        @test permutedimsopadd!(dest, op, a, pc, pd, α, β) ≈ expected
    end
    ref = permutedims(a, perm)
    for f! in (
            dest -> permutedimsadd!(dest, a, pc, pd, α, β),
            dest -> bipermutedimsadd!(dest, a, pc, pd, α, β),
        )
        dest = dev(randn(elt, size(ref)))
        expected = α * ref + β * dest
        @test f!(dest) ≈ expected
    end
end

# Counts its calls and otherwise permutes with `NativeBackend`.
struct CountingBackend
    ncalls::Base.RefValue{Int}
end
CountingBackend() = CountingBackend(Ref(0))
function TensorAlgebra.bipermutedimsconjadd_direct!(
        backend::CountingBackend, dest, isconj::Bool, src, perm_codomain, perm_domain,
        α::Number, β::Number
    )
    backend.ncalls[] += 1
    return TensorAlgebra.bipermutedimsconjadd_direct!(
        NativeBackend(), dest, isconj, src, perm_codomain, perm_domain, α, β
    )
end

@testset "permute algorithms and backends (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 2, 3, 4))
    expected = permutedims(Array(a), (3, 1, 2))
    f = TensorAlgebra.bipermutedimsconjadd!
    @test TensorAlgebra.select_algorithm(f, nothing, (a, a)) === DirectPermute()
    @test TensorAlgebra.select_algorithm(f, DefaultAlgorithm(), (a, a)) === DirectPermute()
    @test TensorAlgebra.select_algorithm(f, nothing, (a, a); backend = NativeBackend()) ===
        DirectPermute(; backend = NativeBackend())
    @test TensorAlgebra.select_algorithm(f, (; backend = NativeBackend()), (a, a)) ===
        DirectPermute(; backend = NativeBackend())
    @test TensorAlgebra.select_algorithm(
        f, DefaultAlgorithm(; backend = NativeBackend()), (a, a)
    ) === DirectPermute(; backend = NativeBackend())
    @test_throws ArgumentError TensorAlgebra.select_algorithm(
        f, DirectPermute(), (a, a); backend = NativeBackend()
    )
    @test TensorAlgebra.default_backend(f, (a, a)) === NativeBackend()
    for alg in (
            DefaultAlgorithm(), DirectPermute(), DirectPermute(; backend = NativeBackend()),
            (; backend = NativeBackend()),
        )
        dest = dev(zeros(ComplexF64, 4, 2, 3))
        TensorAlgebra.permutedims!(dest, a, (3, 1, 2); alg)
        @test Array(dest) ≈ expected
    end

    backend = CountingBackend()
    dest = dev(zeros(ComplexF64, 4, 2, 3))
    TensorAlgebra.permutedims!(dest, a, (3, 1, 2); backend)
    @test Array(dest) ≈ expected
    @test backend.ncalls[] == 1
    m = TensorAlgebra.matricize(a, (3, 1), (2,); alg = DirectPermute(; backend))
    @test Array(m) ≈ reshape(permutedims(Array(a), (3, 1, 2)), 8, 3)
    @test backend.ncalls[] == 2

    b = dev(randn(ComplexF64, 3, 5))
    c_ref = TensorAlgebra.contractalign(
        (:l, :i, :k), Array(a), (:i, :j, :l), Array(b), (:j, :k)
    )
    alg = MatricizeContract(; permute_alg = DirectPermute(; backend))
    c = TensorAlgebra.contractalign((:l, :i, :k), a, (:i, :j, :l), b, (:j, :k); alg)
    @test backend.ncalls[] > 2
    @test Array(c) ≈ c_ref
    c = TensorAlgebra.contractalign(
        (:l, :i, :k), a, (:i, :j, :l), b, (:j, :k); backend = NativeBackend()
    )
    @test Array(c) ≈ c_ref
    # TensorAlgebra has no direct contraction of its own.
    @test_throws MethodError TensorAlgebra.contractalign(
        (:l, :i, :k), a, (:i, :j, :l), b, (:j, :k);
        alg = DirectContract(; backend = NativeBackend())
    )
end
