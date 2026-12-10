using Adapt: adapt
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra
using Test: @test, @testset

include("setup.jl")

# JLArray refuses conversion to a pointer, so LAPACK-backed operations (MatrixAlgebraKit
# factorizations, dense matrix functions) can't run on it.
const lapack_arraytypes = filter(arrayt -> nameof(arrayt) !== :JLArray, arraytypes)

@testset "Matrix functions (arraytype=$arrayt, eltype=$elt)" for arrayt in
        lapack_arraytypes,
        elt in (Float32, ComplexF64)

    for f in TensorAlgebra.MATRIX_FUNCTIONS
        f == :cbrt && elt <: Complex && continue
        f == :cbrt && VERSION < v"1.11-" && continue
        @eval begin
            dev = adapt($arrayt)
            rng = StableRNG(123)
            a_host = randn(rng, $elt, (2, 2, 2, 2))
            a = dev(a_host)
            for fa in (
                    TensorAlgebra.$f(a, (:a, :b, :c, :d), (:c, :b), (:d, :a)),
                    TensorAlgebra.$f(a, (3, 2), (4, 1)),
                )
                local fa′ = reshape(
                    $f(reshape(permutedims(a_host, (3, 2, 4, 1)), (4, 4))), (2, 2, 2, 2)
                )
                @test Array(fa) ≈ fa′
            end
            fa = TensorAlgebra.$f(a, Val(2))
            fa′ = reshape($f(reshape(a_host, (4, 4))), (2, 2, 2, 2))
            @test Array(fa) ≈ fa′
            # Codomain/domain swap and identity bipermutations: the storage-order fast
            # paths of the wrapper's matricization, which must not touch `a`.
            acopy = copy(a)
            fa_swap = TensorAlgebra.$f(a, (3, 4), (1, 2))
            fa_swap′ =
                reshape(
                $f(reshape(permutedims(a_host, (3, 4, 1, 2)), (4, 4))),
                (2, 2, 2, 2)
            )
            @test Array(fa_swap) ≈ fa_swap′
            @test TensorAlgebra.$f(a, (1, 2), (3, 4)) ≈ fa
            @test a == acopy
        end
    end
end
