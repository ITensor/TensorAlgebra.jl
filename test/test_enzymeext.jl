using Enzyme: Active, Const, Duplicated
using EnzymeTestUtils: test_forward, test_reverse
using Random: Random
using TensorAlgebra: TensorAlgebra, MatricizeContract, TensorOperationsContract,
    bipermutedimsconjadd!, bipermutedimsopadd!, conjed, contract, contractpermconjadd!,
    contractpermopadd!, scale!
using TensorOperations: TensorOperations
using Test: @testset

# Checks the forward and reverse rules of `f`. Arguments are given with their reverse-mode
# activity, and an `Active` coefficient is `Duplicated` in forward mode.
forward_activity(x) = x[2] === Active ? (x[1], Duplicated) : x
function test_rules(f, args...; kwargs...)
    test_forward(f, Duplicated, map(forward_activity, args)...; kwargs...)
    test_reverse(f, Duplicated, args...; kwargs...)
    return nothing
end

# Each case compiles for its argument types, so the tests run one complex element type and the real
# cases are covered by the tests that mix real and complex.
@testset "Enzyme rules (eltype=$elt, coefficients $Tαβ)" for elt in (ComplexF64,),
        Tαβ in (Active, Const)

    rng = Random.default_rng()
    atol = rtol = sqrt(eps(real(elt)))
    α = (elt(0.7), Tαβ)
    β = (elt(1.3), Tαβ)
    # Together with the `Bool` form below, these cover each conjugation flag and both of
    # `isconj1 == isconj2` and `isconj1 != isconj2`.
    @testset "contractpermopadd! (op1=$op1, op2=$op2)" for (op1, op2) in (
            (conj, identity), (identity, conj),
        )
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        test_rules(
            contractpermopadd!, (MatricizeContract(), Const), (a_dest, Duplicated),
            ((2, 3), Const), ((1,), Const), (op1, Const), (a1, Duplicated), ((1,), Const),
            ((3, 2), Const), (op2, Const), (a2, Duplicated), ((1, 3), Const),
            ((4, 2), Const), α, β; atol, rtol
        )
    end
    # The `Bool` form forwards to the rules of the `op` form, so checking one case is enough.
    @testset "contractpermconjadd!" begin
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        test_rules(
            contractpermconjadd!, (MatricizeContract(), Const), (a_dest, Duplicated),
            ((2, 3), Const), ((1,), Const), (true, Const), (a1, Duplicated), ((1,), Const),
            ((3, 2), Const), (true, Const), (a2, Duplicated), ((1, 3), Const),
            ((4, 2), Const), α, β; atol, rtol
        )
    end
    @testset "contractpermopadd! (real and complex)" begin
        a1 = randn(rng, real(elt), 2, 3, 4)
        a2 = randn(rng, complex(elt), 4, 5, 3)
        a_dest = randn(rng, complex(elt), 5, 2)
        test_rules(
            contractpermopadd!, (MatricizeContract(), Const), (a_dest, Duplicated),
            ((2,), Const), ((1,), Const), (conj, Const), (a1, Duplicated), ((1,), Const),
            ((3, 2), Const), (identity, Const), (a2, Duplicated), ((1, 3), Const),
            ((2,), Const), (real(α[1]), Tαβ), β; atol, rtol
        )
    end
    @testset "contractpermopadd! (constant operand)" begin
        a1 = randn(rng, elt, 2, 3)
        a2 = randn(rng, elt, 3, 2)
        a_dest = randn(rng, elt, 2, 2)
        test_rules(
            contractpermopadd!, (MatricizeContract(), Const), (a_dest, Duplicated),
            ((1,), Const), ((2,), Const), (identity, Const), (a1, Const), ((1,), Const),
            ((2,), Const), (identity, Const), (a2, Duplicated), ((1,), Const),
            ((2,), Const), α, β; atol, rtol
        )
    end
    @testset "contractpermopadd! (TensorOperationsContract)" begin
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        test_rules(
            contractpermopadd!, (TensorOperationsContract(), Const), (a_dest, Duplicated),
            ((2, 3), Const), ((1,), Const), (conj, Const), (a1, Duplicated), ((1,), Const),
            ((3, 2), Const), (identity, Const), (a2, Duplicated), ((1, 3), Const),
            ((4, 2), Const), α, β; atol, rtol
        )
    end
    # `TensorAlgebra.PermutedDimsArray` is left out since it disallows the scalar indexing
    # EnzymeTestUtils uses to compare arguments.
    @testset "contractpermopadd! (lazy operands $(nameof(typeof(a1))))" for (a1, a2) in (
            (conjed(randn(rng, elt, 2, 3, 4)), conjed(randn(rng, elt, 4, 5, 3, 2))),
            (
                Base.PermutedDimsArray(randn(rng, elt, 3, 2, 4), (2, 1, 3)),
                Base.PermutedDimsArray(randn(rng, elt, 5, 4, 2, 3), (2, 1, 4, 3)),
            ),
        )
        a_dest = randn(rng, elt, 2, 5, 2)
        test_rules(
            contractpermopadd!, (MatricizeContract(), Const), (a_dest, Duplicated),
            ((2, 3), Const), ((1,), Const), (conj, Const), (a1, Duplicated), ((1,), Const),
            ((3, 2), Const), (identity, Const), (a2, Duplicated), ((1, 3), Const),
            ((4, 2), Const), α, β; atol, rtol
        )
    end
    @testset "scale! (β::$(typeof(β′)))" for β′ in (β[1], real(β[1]))
        a = randn(rng, elt, 2, 3)
        test_rules(scale!, (a, Duplicated), (β′, Tαβ); atol, rtol)
    end
    @testset "scale! (integer β)" begin
        a = randn(rng, elt, 2, 3)
        test_rules(scale!, (a, Duplicated), (2, Const); atol, rtol)
    end
    @testset "bipermutedimsopadd!" begin
        src = randn(rng, elt, 2, 3, 4, 5)
        dest = randn(rng, elt, 4, 2, 5, 3)
        test_rules(
            bipermutedimsopadd!, (dest, Duplicated), (identity, Const), (src, Duplicated),
            ((3, 1), Const), ((4, 2), Const), α, β; atol, rtol
        )
    end
    @testset "bipermutedimsconjadd!" begin
        src = randn(rng, elt, 2, 3, 4, 5)
        dest = randn(rng, elt, 4, 2, 5, 3)
        test_rules(
            bipermutedimsconjadd!, (dest, Duplicated), (true, Const), (src, Duplicated),
            ((3, 1), Const), ((4, 2), Const), α, β; atol, rtol
        )
    end
    @testset "bipermutedimsopadd! (real and complex)" begin
        src = randn(rng, real(elt), 2, 3, 4)
        dest = randn(rng, complex(elt), 4, 2, 3)
        test_rules(
            bipermutedimsopadd!, (dest, Duplicated), (conj, Const), (src, Duplicated),
            ((3, 1), Const), ((2,), Const), α, (real(β[1]), Tαβ); atol, rtol
        )
    end
    # `TensorAlgebra.PermutedDimsArray` is left out since it disallows the scalar indexing
    # EnzymeTestUtils uses to compare arguments.
    @testset "bipermutedimsopadd! (lazy source $(nameof(typeof(src))))" for src in (
            conjed(randn(rng, elt, 2, 3, 4)),
            TensorAlgebra.ConjBroadcasted(randn(rng, elt, 2, 3, 4)),
            Base.PermutedDimsArray(randn(rng, elt, 3, 2, 4), (2, 1, 3)),
        )
        dest = randn(rng, elt, 4, 2, 3)
        test_rules(
            bipermutedimsopadd!, (dest, Duplicated), (conj, Const), (src, Duplicated),
            ((3, 1), Const), ((2,), Const), α, β; atol, rtol
        )
    end
end

# The rules run inside a larger computation, which Enzyme differentiates around them. Enzyme can't
# differentiate the `JLArray` reduction kernels in `sum`, so this uses `Array` only.
@testset "Enzyme contract" begin
    rng = Random.default_rng()
    elt = ComplexF64
    atol = rtol = sqrt(eps(real(elt)))
    a1 = randn(rng, elt, 2, 3, 4)
    a2 = randn(rng, elt, 4, 3, 2)
    # Reverse mode needs an inferred return type for an `Active` return, which `contract` lacks.
    f(a1, a2) = sum(abs2, first(contract(a1, (:i, :j, :k), a2, (:k, :j, :l))))::real(elt)
    test_reverse(f, Active, (a1, Duplicated), (a2, Duplicated); atol, rtol)
    test_forward(f, Duplicated, (a1, Duplicated), (a2, Duplicated); atol, rtol)
end
