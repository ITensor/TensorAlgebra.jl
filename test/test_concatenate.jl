using Adapt: adapt
using TensorAlgebra: TensorAlgebra, cat_axes, concatenate, concatenate!, directsum
using Test: @test, @testset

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

    # `cat_axes` computes the concatenated axes from the arguments.
    @test cat_axes(Val((1, 2)), a, b) == (Base.OneTo(4), Base.OneTo(6))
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
