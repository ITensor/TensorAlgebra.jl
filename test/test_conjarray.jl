using Adapt: adapt
using LinearAlgebra: Diagonal, dot, norm
using TensorAlgebra: TensorAlgebra as TA, ConjArray, bipermutedimsopadd!, conjed, contract,
    contractalign, contractopadd!, contractopalign, matricize, permutedims, qr_compact
using Test: @test, @test_broken, @test_throws, @testset

include("setup.jl")

@testset "ConjArray (plain arrays, arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 3, 4))
    c = conjed(a)
    @test c isa ConjArray
    @test parent(c) === a
    @test TA.parenttype(c) === TA.parenttype(typeof(c)) === typeof(a)
    @test conjed(c) === a
    @test eltype(c) === eltype(a)
    @test size(c) == size(a)
    @test axes(c) == axes(a)
    @test copy(c) == conj(a)
    @test conj(c) === a
    @test IndexStyle(c) == IndexStyle(a)
    @test vec(c) isa ConjArray
    @test parent(vec(c)) == vec(a)
    @test vec(c) == conj(vec(a))
    @test c == conj(a)
    @test c != a
end

@testset "ConjArray goes through its parent instead of indexing (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a_cpu = randn(ComplexF64, 3, 4)
    a = dev(a_cpu)
    b = dev(randn(ComplexF64, 3, 4))
    c = conjed(a)
    @test_throws ArgumentError c[2, 3]
    @test_throws ArgumentError c[2, 3] = 1
    @test collect(c) == conj(a_cpu)
    @test Array(c) == conj(a_cpu)

    @test c == conj(a)
    @test conj(a) == c
    @test c == conjed(copy(a))
    @test c != a
    @test c != conj(a)[:, 1:3]
    @test c ≈ conj(a)
    @test norm(c) ≈ norm(a)
    @test !iszero(c)
    @test iszero(conjed(zero(a)))
    @test dot(c, b) ≈ dot(conj(a), b)
    @test dot(b, c) ≈ dot(b, conj(a))
    @test dot(c, conjed(b)) ≈ dot(conj(a), conj(b))
    @test_throws DimensionMismatch dot(c, b[:, 1:3])
    for x in (dev(ComplexF32.(a_cpu)), dev(real(a_cpu)))
        @test dot(conjed(x), b) ≈ dot(conj(x), b)
        @test dot(b, conjed(x)) ≈ dot(b, conj(x))
        @test conjed(x) == conj(x)
    end
    e = dev(zeros(ComplexF64, 0, 3))
    @test conjed(e) == e
    @test iszero(dot(conjed(e), e))
    @test sum(c) ≈ sum(conj(a))
    @test maximum(real, c) == maximum(real, a)
    @test Base.permutedims(c, (2, 1)) == permutedims(conj(a), (2, 1))
    @test c .+ b == conj(a) .+ b
    @test abs.(c) == abs.(a)

    # Writes go to the parent as the conjugate of what is written.
    d = conjed(dev(zeros(ComplexF64, 3, 4)))
    @test copyto!(d, b) === d
    @test parent(d) == conj(b)
    @test copyto!(similar(b), d) == b
    @test fill!(d, 2im) === d
    @test parent(d) == dev(fill(-2im, 3, 4))
    @test TA.zero!(d) === d
    @test iszero(parent(d))
    @test similar(c, Float64, (2, 5)) isa arrayt{Float64, 2}
    @test similar(c, Float64, axes(c)) isa arrayt{Float64, 2}
end

@testset "ConjArray of views, Diagonal and non-BLAS element types (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 3, 4))
    c = conjed(a)
    @test sprint(show, c) == "conjed($(sprint(show, a)))"
    @test startswith(sprint(show, MIME"text/plain"(), c), "conjed of ")

    d = Diagonal(dev(randn(ComplexF64, 3)))
    m = dev(randn(ComplexF64, 3, 3))
    @test dot(conjed(m), d) ≈ dot(conj(m), d)
    @test dot(d, conjed(m)) ≈ dot(d, conj(m))
    @test dot(conjed(d), m) ≈ dot(conj(d), m)
    @test conjed(d) == conj(d)
    @test sum(conjed(d)) ≈ sum(conj(d))
    dz = conjed(copy(d))
    # GPUArrays' `fill!` kernel for a `Diagonal` of a device vector fails to compile on Julia 1.10.
    fill_broken = arrayt !== Array && VERSION < v"1.11"
    @test fill!(dz, 0) === dz broken = fill_broken
    @test iszero(parent(dz)) broken = fill_broken

    # Contiguous and non-contiguous views, and a non-BLAS element type.
    a2_cpu = randn(ComplexF64, 6, 4)
    a2, b2 = dev(a2_cpu), dev(randn(ComplexF64, 6, 4))
    views = (
        (view(a2, :, 2:3), view(b2, :, 2:3)),
        (view(a2, 1:2:5, :), view(b2, 2:2:6, :)),
        (view(a2, 6:-1:1, 1), view(b2, :, 1)),
    )
    # Device arrays need an isbits element type, so `BigFloat` is only checked on the host.
    nonblas = arrayt === Array ? ((big.(real(a2_cpu)), b2),) : ()
    for (x, y) in (views..., nonblas...)
        @test dot(conjed(x), y) ≈ dot(conj(x), y)
        @test dot(y, conjed(x)) ≈ dot(y, conj(x))
        @test conjed(x) == conj(x)
    end
end

@testset "factorizations of a ConjArray (arraytype=$arrayt)" for arrayt in arraytypes
    a = adapt(arrayt)(randn(ComplexF64, 2, 3, 4))
    if nameof(arrayt) === :JLArray
        # LAPACK can't run on a JLArray, which refuses conversion to a pointer.
        @test_broken (qr_compact(conjed(a), (1, 2), (3,)); true)
        continue
    end
    Q, R = qr_compact(conjed(a), (1, 2), (3,))
    Qe, Re = qr_compact(conj(a), (1, 2), (3,))
    @test Q ≈ Qe
    @test R ≈ Re
end

@testset "ConjArray is absorbed by permutation and matricize (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 2, 3, 4, 5))
    c = conjed(a)
    @test permutedims(c, (3, 1, 4, 2)) == permutedims(conj(a), (3, 1, 4, 2))
    for (pc, pd) in (((1, 2, 3, 4), ()), ((2, 4), (1, 3)))
        dest = dev(zeros(ComplexF64, size(a)[[pc..., pd...]]...))
        bipermutedimsopadd!(dest, identity, c, pc, pd, true, false)
        @test dest == permutedims(conj(a), (pc..., pd...))
        dest = dev(zeros(ComplexF64, size(a)[[pc..., pd...]]...))
        bipermutedimsopadd!(dest, conj, c, pc, pd, true, false)
        @test dest == permutedims(a, (pc..., pd...))
    end
    @test matricize(c, (2, 4), (1, 3)) == matricize(conj(a), (2, 4), (1, 3))
    @test matricize(c, Val(2)) == matricize(conj(a), Val(2))
    ref = permutedims(conj(a), (2, 4, 1, 3))
    @test TA.bipermutedimsconjscale(false, c, (2, 4), (1, 3), 2) ≈ 2 * ref
    b = dev(randn(ComplexF64, size(ref)))
    @test TA.bipermutedimsconjadd(b, false, c, (2, 4), (1, 3), 2, 3) ≈ 2 * ref + 3 * b
end

@testset "ConjArray is absorbed by contraction (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 2, 3, 4))
    b = dev(randn(ComplexF64, 4, 3, 5))
    labels_a, labels_b = (:i, :j, :k), (:k, :j, :l)
    for (x, y) in ((conjed(a), b), (a, conjed(b)), (conjed(a), conjed(b)))
        xe = x isa ConjArray ? copy(x) : x
        ye = y isa ConjArray ? copy(y) : y
        r, labels_r = contract(x, labels_a, y, labels_b)
        re, labels_re = contract(xe, labels_a, ye, labels_b)
        @test labels_r == labels_re
        # A lazy conjugate can take a copy-free layout the copied one does not, so the matmul
        # may round differently.
        @test r ≈ re
    end

    # The conjugate is folded into the op passed alongside it.
    dest = dev(zeros(ComplexF64, 2, 5))
    contractopadd!(
        dest,
        (:i, :l),
        conj,
        conjed(a),
        labels_a,
        identity,
        b,
        labels_b,
        true,
        false
    )
    @test dest ≈ first(contract(a, labels_a, b, labels_b))
    @test contractopalign((:i, :l), conj, conjed(a), labels_a, identity, b, labels_b) ≈
        first(contract(a, labels_a, b, labels_b))
    @test contractopalign((:l, :i), conj, a, labels_a, identity, conjed(b), labels_b) ≈
        contractalign((:l, :i), conj(a), labels_a, conj(b), labels_b)
end

@testset "contractpermopalign allocates for the unwrapped operands (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 2, 3))
    b = dev(randn(ComplexF64, 3, 4))
    @test TA.contractpermopalign((1,), (2,), conj, a, (1,), (2,), identity, b, (1,), (2,)) ≈
        conj(a) * b
    @test TA.contractpermopalign(
        (1,),
        (2,),
        identity,
        conjed(a),
        (1,),
        (2,),
        identity,
        b,
        (1,),
        (2,)
    ) ≈
        conj(a) * b
end

@testset "contraction of a lazy conjugate Diagonal allocates a Diagonal (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    # Allocation sees the parent, so a `Diagonal` pair still allocates a `Diagonal`.
    d1 = Diagonal(dev(randn(ComplexF64, 3)))
    d2 = Diagonal(dev(randn(ComplexF64, 3)))
    # On JLArray, the conjugated operand reaches LinearAlgebra's `mul!` into a `Diagonal`
    # destination as a dense matrix, which scalar-indexes.
    if nameof(arrayt) === :JLArray
        @test_broken (contract(conjed(d1), (:i, :j), d2, (:j, :k)); true)
    else
        r, _ = contract(conjed(d1), (:i, :j), d2, (:j, :k))
        @test r isa Diagonal
        @test r ≈ conj(d1) * d2
    end
end
