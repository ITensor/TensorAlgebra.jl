using Adapt: adapt
using TensorAlgebra: TensorAlgebra, cat_axes, concatenate, concatenate!,
    concatenatepermconj, concatenatepermconj!, concatenatepermop, concatenatepermop!,
    conjed, directsum, permuteddims
using Test: @inferred, @test, @test_throws, @testset

include("setup.jl")

@testset "concatenate (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a_cpu = reshape(collect(1.0:6.0), 2, 3)
    b_cpu = reshape(collect(7.0:12.0), 2, 3)
    a = dev(a_cpu)
    b = dev(b_cpu)

    # Single-dim concatenation matches `vcat`/`hcat`.
    @test concatenate(1, a, b) == dev(vcat(a_cpu, b_cpu))
    @test concatenate(2, a, b) == dev(hcat(a_cpu, b_cpu))

    # Multi-dim concatenation is the block-diagonal placement (off-diagonal blocks zeroed).
    c = concatenate((1, 2), a, b)
    ref = zeros(4, 6)
    ref[1:2, 1:3] .= a_cpu
    ref[3:4, 4:6] .= b_cpu
    @test c == dev(ref)

    # `concatenate!` writes into a provided destination.
    dest = dev(zeros(4, 6))
    @test concatenate!(dest, (1, 2), a, b) === dest
    @test dest == dev(ref)

    # Element type is promoted across all inputs, not taken from the first.
    @test eltype(concatenate(1, a, b .+ 0im)) == ComplexF64

    # Every input needs the result's rank, so stacking along a new dimension is not supported.
    @test_throws DimensionMismatch concatenate(3, a, b)

    # `cat_axes` computes the concatenated axes from the arguments.
    @test cat_axes(Val((1, 2)), a, b) == (Base.OneTo(4), Base.OneTo(6))

    # A literal `dims` is propagated, so the result type is inferred. Julia 1.10 doesn't
    # propagate it through the inlined forwarding methods.
    f(a, b) = concatenate(2, a, b)
    g(a, b) = concatenatepermconj(2, false, a, (1, 2), true, b, (1, 2))
    h(a, b) = concatenatepermop(2, identity, a, (1, 2), conj, b, (1, 2))
    for k in (f, g, h)
        r = k(a, b)
        @test r == dev(hcat(a_cpu, b_cpu))
        @test @inferred(k(a, b)) isa typeof(r) broken = VERSION < v"1.11"
    end
end

@testset "concatenatepermconj / concatenatepermop (arraytype=$arrayt)" for arrayt in
    arraytypes

    dev = adapt(arrayt)
    a_cpu = randn(2, 3)
    b_cpu = randn(ComplexF64, 3, 2)
    c_cpu = randn(2, 4)
    a, b, c = dev(a_cpu), dev(b_cpu), dev(c_cpu)

    # Each input is permuted, and conjugated if asked, before it is placed.
    ref = hcat(a_cpu, conj(permutedims(b_cpu)), c_cpu)
    @test concatenatepermop(2, identity, a, (1, 2), conj, b, (2, 1), identity, c, (1, 2)) ==
        dev(ref)
    @test concatenatepermconj(2, false, a, (1, 2), true, b, (2, 1), false, c, (1, 2)) ==
        dev(ref)

    # Along several dimensions the placement is block-diagonal, and the rest of `dest` is zeroed.
    ref = zeros(ComplexF64, 4, 6)
    ref[1:2, 1:3] .= a_cpu
    ref[3:4, 4:6] .= conj(permutedims(b_cpu))
    dest = dev(fill(complex(NaN), 4, 6))
    @test concatenatepermconj!(dest, (1, 2), false, a, (1, 2), true, b, (2, 1)) === dest
    @test dest == dev(ref)
    dest = dev(fill(complex(NaN), 4, 6))
    @test concatenatepermop!(dest, (1, 2), identity, a, (1, 2), conj, b, (2, 1)) == dev(ref)

    @test_throws ArgumentError concatenatepermop!(dest, 1, identity, a)
    @test_throws ArgumentError concatenatepermconj!(dest, 1, false, a)
    @test_throws ArgumentError concatenatepermconj(1, false, a, (1, 2), true)
    dest = dev(zeros(ComplexF64, 2, 5))
    # The inputs' widths add up to 5, but `c` has 4 rows where the destination has 2.
    @test_throws DimensionMismatch concatenatepermconj!(
        dest, 2, false, a, (1, 2), false, permutedims(c), (1, 2)
    )
    # The widths add up to 6, not 5.
    @test_throws DimensionMismatch concatenatepermconj!(
        dest, 2, false, a, (1, 2), true, b, (2, 1)
    )
    @test_throws ArgumentError concatenatepermconj!(dest, 2, false, a, (1, 1))

    # Lazy conjugates and permutations of the inputs become conjugation flags and permutations.
    b_lazy = conjed(permuteddims(b, (2, 1)))
    @test TensorAlgebra._unwrap_permconj(false, b_lazy, (1, 2)) == (true, b, (2, 1))
    b_base = Base.PermutedDimsArray(conjed(b), (2, 1))
    @test TensorAlgebra._unwrap_permconj(true, b_base, (2, 1)) == (false, b, (1, 2))
    ref = hcat(a_cpu, conj(permutedims(b_cpu)), c_cpu)
    @test concatenate(2, a, b_lazy, c) == dev(ref)
    @test concatenate(2, a, b_base, c) == dev(ref)
    dest = dev(fill(complex(NaN), 2, 10))
    @test concatenate!(dest, 2, a, b_lazy, c) === dest
    @test dest == dev(ref)
    @test concatenatepermconj(1, false, permuteddims(b, (2, 1)), (2, 1), true, b, (1, 2)) ==
        dev(vcat(b_cpu, conj(b_cpu)))
end

@testset "directsum (forwards to concatenate) (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a_cpu = reshape(collect(1.0:6.0), 2, 3)
    b_cpu = reshape(collect(7.0:12.0), 2, 3)
    a = dev(a_cpu)
    b = dev(b_cpu)

    # `directsum` is exactly `concatenate`: block-concatenation, no basis rotation.
    @test directsum((1, 2), a, b) == concatenate((1, 2), a, b)
    @test directsum(1, a, b) == dev(vcat(a_cpu, b_cpu))

    # N-ary: each summand lands in its own diagonal hyper-block.
    d = dev(reshape(collect(1.0:8.0), 2, 4))
    s = directsum((1, 2), a, b, d)
    @test size(s) == (6, 10)
    @test s[1:2, 1:3] == a
    @test s[3:4, 4:6] == b
    @test s[5:6, 7:10] == d
end
