using LinearAlgebra: Diagonal, diag
using MatrixAlgebraKit: truncrank
using Mooncake: Mooncake
using Random: Random
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, BiTuple, ContractAlgorithm, DefaultContractAlgorithm,
    MatricizeContract, TensorOperationsContract, allocate_output, biperm, bipermutedims,
    bipermutedimsconjadd!, bipermutedimsopadd!, check_input, conjed, contract, contract!,
    contract_labels, contractadd!, contractalign, contractpermadd!, contractpermalign,
    contractpermconjadd!, contractpermconjadd_pullback!, contractpermopadd!,
    contractpermopalign, default_algorithm, eig_trunc, eigh_full, eigh_trunc,
    labels_to_biperms, left_polar, qr_compact, scale!, select_algorithm, svd_compact,
    svd_trunc
using TensorKit: DiagonalTensorMap, FermionParity, Vect, ℂ, ←, ⊗
using TensorOperations: TensorOperations
using Test: @test, @testset

# Counts its contractions, to check which algorithm the pullback runs.
struct CountingContract <: ContractAlgorithm
    count::Base.RefValue{Int}
end
function TensorAlgebra.contractpermopadd!(
        algorithm::CountingContract,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    algorithm.count[] += 1
    return contractpermopadd!(
        MatricizeContract(),
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α, β
    )
end

@testset "MooncakeExt" begin
    elt = Float64
    mode = Mooncake.ReverseMode
    rng = Random.default_rng()
    is_primitive = false
    atol = eps(real(elt))^(3 / 4)
    rtol = eps(real(elt))^(3 / 4)
    @testset "zero derivatives" begin
        @test Mooncake.tangent_type(BiTuple) ≡ Mooncake.NoTangent
        @test Mooncake.tangent_type(ContractAlgorithm) ≡ Mooncake.NoTangent
        @test Mooncake.tangent_type(DefaultContractAlgorithm) ≡ Mooncake.NoTangent
        @test Mooncake.tangent_type(MatricizeContract) ≡ Mooncake.NoTangent

        dest = randn(elt, (2, 2))
        a1 = randn(elt, (2, 2))
        a2 = randn(elt, (2, 2))
        biperm_dest = BiTuple((1,), (2,))
        biperm1 = BiTuple((1,), (2,))
        biperm2 = BiTuple((1,), (2,))
        labels_dest = (:i, :k)
        labels1 = (:i, :j)
        labels2 = (:j, :k)

        Mooncake.TestUtils.test_rule(
            rng, allocate_output, contract, biperm_dest.t1, biperm_dest.t2, a1, biperm1.t1,
            biperm1.t2,
            a2, biperm2.t1, biperm2.t2; mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, biperm, (1, 2, 3), (1, 2), (3,); mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, labels_to_biperms, contract, labels_dest, labels1, labels2; mode,
            is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, check_input, contract, a1, biperm1.t1, biperm1.t2, a2, biperm2.t1,
            biperm2.t2;
            mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, check_input, contract!, dest, biperm_dest.t1, biperm_dest.t2,
            a1, biperm1.t1, biperm1.t2, a2, biperm2.t1, biperm2.t2; mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, allocate_output, contractpermalign, biperm_dest.t1, biperm_dest.t2,
            a1, biperm1.t1, biperm1.t2, a2, biperm2.t1, biperm2.t2; mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, allocate_output, contractpermopalign, biperm_dest.t1, biperm_dest.t2,
            conj, a1, biperm1.t1, biperm1.t2, identity, a2, biperm2.t1, biperm2.t2;
            mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, check_input, contractpermopadd!, dest, biperm_dest.t1, biperm_dest.t2,
            conj, a1, biperm1.t1, biperm1.t2, identity, a2, biperm2.t1, biperm2.t2,
            true, false; mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, contract_labels, labels1, labels2; mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, contract_labels, a1, labels1, a2, labels2; mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, default_algorithm, contract!, (dest, a1, a2); mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(
            rng, select_algorithm, contract!, DefaultContractAlgorithm(), (dest, a1, a2);
            mode, is_primitive
        )
    end
    @testset "contract" begin
        α = true
        β = false
        @testset "contractpermadd! (BiTuple)" begin
            dest = randn(elt, (2, 2))
            a1 = randn(elt, (2, 2))
            a2 = randn(elt, (2, 2))
            biperm_dest = BiTuple((1,), (2,))
            biperm1 = BiTuple((1,), (2,))
            biperm2 = BiTuple((1,), (2,))
            Mooncake.TestUtils.test_rule(
                rng, contractpermadd!, dest, biperm_dest.t1, biperm_dest.t2,
                a1, biperm1.t1, biperm1.t2, a2, biperm2.t1, biperm2.t2, α, β;
                atol, rtol, mode, is_primitive
            )
        end
    end
end

# Mooncake can't differentiate through `JLArray` (its tangent type is not an array), so these
# tests use `Array` only. Each `test_rule` call compiles for its argument types, so the tests run
# one complex element type and the real cases are covered by the tests that mix real and complex.
# `mode = nothing` checks both forward and reverse mode.
@testset "Mooncake rules (eltype=$elt)" for elt in (ComplexF64,)
    mode = nothing
    rng = Random.default_rng()
    α = elt(0.7)
    β = elt(1.3)
    # Together with the `Bool` form below, these cover each conjugation flag and both of
    # `isconj1 == isconj2` and `isconj1 != isconj2`.
    @testset "contractpermopadd! (op1=$op1, op2=$op2)" for (op1, op2) in (
            (conj, identity), (identity, conj),
        )
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, (2, 3), (1,),
            op1, a1, (1,), (3, 2), op2, a2, (1, 3), (4, 2), α, β;
            mode, is_primitive = true
        )
    end
    # The `Bool` form forwards to the rule of the `op` form, so checking one case is enough.
    @testset "contractpermconjadd!" begin
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermconjadd!, MatricizeContract(), a_dest, (2, 3), (1,),
            true, a1, (1,), (3, 2), true, a2, (1, 3), (4, 2), α, β;
            mode, is_primitive = true
        )
    end
    @testset "contractpermopadd! (real and complex)" begin
        a1 = randn(rng, real(elt), 2, 3, 4)
        a2 = randn(rng, complex(elt), 4, 5, 3)
        a_dest = randn(rng, complex(elt), 5, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, (2,), (1,),
            conj, a1, (1,), (3, 2), identity, a2, (1, 3), (2,), real(α), β;
            mode, is_primitive = true
        )
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, (1,), (2,),
            conj, a2, (2,), (3, 1), identity, a1, (2, 3), (1,), true, false;
            mode, is_primitive = true
        )
    end
    @testset "contractpermopadd! (rational α)" begin
        a1 = randn(rng, elt, 2, 3)
        a2 = randn(rng, elt, 3, 2)
        a_dest = randn(rng, elt, 2, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, (1,), (2,),
            identity, a1, (1,), (2,), identity, a2, (1,), (2,), 1 // 2, β;
            mode, is_primitive = true
        )
    end
    @testset "scale! (β::$(typeof(β′)))" for β′ in (β, real(β), 2)
        a = randn(rng, elt, 2, 3)
        Mooncake.TestUtils.test_rule(rng, scale!, a, β′; mode, is_primitive = true)
    end
    @testset "bipermutedimsopadd!" begin
        src = randn(rng, elt, 2, 3, 4, 5)
        dest = randn(rng, elt, 4, 2, 5, 3)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, identity, src, (3, 1), (4, 2), α, β;
            mode, is_primitive = true
        )
    end
    @testset "bipermutedimsconjadd!" begin
        src = randn(rng, elt, 2, 3, 4, 5)
        dest = randn(rng, elt, 4, 2, 5, 3)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsconjadd!, dest, true, src, (3, 1), (4, 2), α, β;
            mode, is_primitive = true
        )
    end
    @testset "bipermutedimsopadd! (real and complex)" begin
        src = randn(rng, real(elt), 2, 3, 4)
        dest = randn(rng, complex(elt), 4, 2, 3)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, conj, src, (3, 1), (2,), complex(α), real(β);
            mode, is_primitive = true
        )
    end
    # `unsafe_perturb` for the wrappers the test can only perturb through their default
    # constructor.
    @testset "bipermutedimsopadd! (lazy source $(nameof(typeof(src))))" for src in (
            conjed(randn(rng, elt, 2, 3, 4)),
            TensorAlgebra.ConjBroadcasted(randn(rng, elt, 2, 3, 4)),
            TensorAlgebra.PermutedDimsArray(randn(rng, elt, 3, 2, 4), (2, 1, 3)),
            TensorAlgebra.PermutedDims(randn(rng, elt, 3, 2, 4), (2, 1, 3)),
            Base.PermutedDimsArray(randn(rng, elt, 3, 2, 4), (2, 1, 3)),
        )
        dest = randn(rng, elt, 4, 2, 3)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, conj, src, (3, 1), (2,), α, β;
            mode, is_primitive = true, unsafe_perturb = true
        )
    end
    @testset "contractpermopadd! (lazy operands $(nameof(typeof(a1))))" for (a1, a2) in (
            (conjed(randn(rng, elt, 2, 3, 4)), conjed(randn(rng, elt, 4, 5, 3, 2))),
            (
                TensorAlgebra.PermutedDimsArray(randn(rng, elt, 3, 2, 4), (2, 1, 3)),
                Base.PermutedDimsArray(randn(rng, elt, 5, 4, 2, 3), (2, 1, 4, 3)),
            ),
        )
        a_dest = randn(rng, elt, 2, 5, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, (2, 3), (1,),
            conj, a1, (1,), (3, 2), identity, a2, (1, 3), (4, 2), α, β;
            mode, is_primitive = true, unsafe_perturb = true
        )
    end
    @testset "contractpermopadd! (TensorOperationsContract)" begin
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, TensorOperationsContract(), a_dest, (2, 3), (1,),
            conj, a1, (1,), (3, 2), identity, a2, (1, 3), (4, 2), α, β;
            mode, is_primitive = true
        )
    end
    @testset "contractpermconjadd_pullback! uses the algorithm" begin
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        a_dest = randn(rng, elt, 2, 5, 2)
        algorithm = CountingContract(Ref(0))
        Δargs = (
            nothing, randn(rng, elt, 2, 5, 2), nothing, nothing, nothing, zero(a1),
            nothing,
            nothing, nothing, zero(a2), nothing, nothing, nothing, nothing,
        )
        contractpermconjadd_pullback!(
            Δargs, algorithm, a_dest, (2, 3), (1,),
            true, a1, (1,), (3, 2), false, a2, (1, 3), (4, 2), α, β
        )
        @test algorithm.count[] == 2
    end
    # `test_rule` doesn't keep the destination and source sharing memory, so the in-place update is
    # checked against its closed form.
    @testset "bipermutedimsopadd! (in place)" begin
        function f(x, w, α, β)
            y = copy(x)
            bipermutedimsopadd!(y, identity, y, (1,), (2,), α, β)
            return real(sum(y .* w))
        end
        x = randn(rng, elt, 3, 3)
        w = randn(rng, elt, 3, 3)
        cache = Mooncake.prepare_gradient_cache(f, x, w, α, β)
        _, (_, Δx, _, Δα, Δβ) = Mooncake.value_and_gradient!!(cache, f, x, w, α, β)
        @test Δx ≈ conj((α + β) * w)
        @test Δα ≈ conj(sum(x .* w))
        @test Δβ ≈ conj(sum(x .* w))
        dx = randn(rng, elt, 3, 3)
        dα, dβ = randn(rng, elt, 2)
        cache = Mooncake.prepare_derivative_cache(f, x, w, α, β)
        _, df = Mooncake.value_and_derivative!!(
            cache, (f, Mooncake.NoTangent()), (x, dx), (w, zero(w)), (α, dα), (β, dβ)
        )
        @test df ≈ real(sum(((α + β) * dx + (dα + dβ) * x) .* w))
    end
    @testset "bipermutedimsopadd! (Diagonal source)" begin
        src = Diagonal(randn(rng, elt, 3))
        dest = randn(rng, elt, 3, 3)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, identity, src, (2,), (1,), α, β;
            mode, is_primitive = true
        )
    end
    @testset "contract with a Diagonal" begin
        u = randn(rng, elt, 3, 2)
        s = Diagonal(randn(rng, elt, 2))
        Mooncake.TestUtils.test_rule(
            rng, contract, u, (:i, :u), s, (:u, :v); mode, is_primitive = false
        )
    end
    @testset "contract with an integer operand" begin
        a1 = rand(rng, 1:3, 2, 3)
        a2 = randn(rng, elt, 3, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractalign, (:i, :k), a1, (:i, :j), a2, (:j, :k);
            mode, is_primitive = false
        )
    end
    @testset "contractpermopadd! (integer destination)" begin
        a1 = rand(rng, 1:3, 2, 3)
        a2 = rand(rng, 1:3, 3, 2)
        a_dest = rand(rng, 1:3, 2, 2)
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, (1,), (2,),
            identity, a1, (1,), (2,), identity, a2, (1,), (2,), 2, 1;
            mode, is_primitive = true
        )
    end
    @testset "dot (labels=$(typeof(labels_a)))" for (labels_a, labels_b) in (
            ((:i, :j, :k), (:k, :i, :j)), ([:i, :j, :k], [:k, :i, :j]),
        )
        a = randn(rng, elt, 2, 3, 4)
        b = randn(rng, elt, 4, 2, 3)
        Mooncake.TestUtils.test_rule(
            rng, TensorAlgebra.dot, a, labels_a, b, labels_b; mode, is_primitive = false
        )
    end
    @testset "contract with labels" begin
        a1 = randn(rng, elt, 2, 3, 4)
        a2 = randn(rng, elt, 4, 5, 3, 2)
        labels1 = (:a, :j, :k)
        labels2 = (:k, :b, :j, :c)
        Mooncake.TestUtils.test_rule(
            rng, contract, a1, labels1, a2, labels2; mode, is_primitive = false
        )
        Mooncake.TestUtils.test_rule(
            rng, contractalign, (:c, :b, :a), a1, labels1, a2, labels2;
            mode, is_primitive = false
        )
        a_dest = randn(rng, elt, 2, 5, 2)
        Mooncake.TestUtils.test_rule(
            rng, contract!, a_dest, (:c, :b, :a), a1, labels1, a2, labels2;
            mode, is_primitive = false
        )
        Mooncake.TestUtils.test_rule(
            rng, contractadd!, a_dest, (:c, :b, :a), a1, labels1, a2, labels2, α, β;
            mode, is_primitive = false
        )
    end
    @testset "permutedims" begin
        a = randn(rng, elt, 2, 3, 4, 5)
        Mooncake.TestUtils.test_rule(
            rng, TensorAlgebra.permutedims, a, (3, 1, 4, 2); mode, is_primitive = false
        )
        Mooncake.TestUtils.test_rule(
            rng, bipermutedims, a, (3, 1), (4, 2); mode, is_primitive = false
        )
    end
    # The losses only depend on gauge-invariant quantities: the spectrum and the reconstructed
    # input or projectors.
    @testset "factorizations" begin
        labels_a = (:a, :b, :c, :d)
        labels_codomain = (:c, :a)
        labels_domain = (:d, :b)
        a = randn(rng, elt, 2, 3, 4, 2)
        w = randn(rng, elt, size(a))
        function svd_loss(a, w)
            u, s, vᴴ = svd_compact(a, labels_a, labels_codomain, labels_domain)
            us = contractalign((:c, :a, :r′), u, (:c, :a, :r), Matrix(s), (:r, :r′))
            usvᴴ = contractalign(labels_a, us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
            return sum(diag(s) .^ 3) + real(sum(w .* usvᴴ))
        end
        Mooncake.TestUtils.test_rule(rng, svd_loss, a, w; mode, is_primitive = false)
        # Reconstruct through the `Diagonal` `s` directly.
        function svd_diagonal_loss(a, w)
            u, s, vᴴ = svd_compact(a, labels_a, labels_codomain, labels_domain)
            us = contractalign((:c, :a, :r′), u, (:c, :a, :r), s, (:r, :r′))
            usvᴴ = contractalign(labels_a, us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
            return real(sum(w .* usvᴴ))
        end
        Mooncake.TestUtils.test_rule(
            rng, svd_diagonal_loss, a, w; mode, is_primitive = false
        )

        w_projector = randn(rng, elt, 4, 2, 4, 2)
        function qr_loss(a, w, w_projector)
            q, r = qr_compact(a, labels_a, labels_codomain, labels_domain)
            qr = contractalign(labels_a, q, (:c, :a, :r), r, (:r, :d, :b))
            projector = contractalign(
                (:c, :a, :c′, :a′), q, (:c, :a, :r), conj(q), (:c′, :a′, :r)
            )
            return real(sum(w .* qr)) + real(sum(w_projector .* projector))
        end
        Mooncake.TestUtils.test_rule(
            rng, qr_loss, a, w, w_projector; mode, is_primitive = false
        )

        function polar_loss(a, w)
            u, p = left_polar(a, labels_a, labels_codomain, labels_domain)
            return real(sum(w .* u)) + real(sum(abs2, p))
        end
        Mooncake.TestUtils.test_rule(
            rng, polar_loss, a, randn(rng, elt, 4, 2, 6); mode, is_primitive = false
        )

        b = randn(rng, elt, 2, 3, 2, 3)
        w = randn(rng, elt, 2, 3, 2, 3)
        function eigh_loss(b, w)
            h = b .+ conj.(TensorAlgebra.permutedims(b, (3, 4, 1, 2)))
            d, v = eigh_full(h, (1, 2), (3, 4))
            vd = contractalign((:a, :b, :r′), v, (:a, :b, :r), Matrix(d), (:r, :r′))
            vdvᴴ = contractalign(
                (:a, :b, :a′, :b′), vd, (:a, :b, :r′), conj(v), (:a′, :b′, :r′)
            )
            return sum(diag(d) .^ 3) + real(sum(w .* vdvᴴ))
        end
        Mooncake.TestUtils.test_rule(rng, eigh_loss, b, w; mode, is_primitive = false)
    end
    # The truncation drops part of a nondegenerate spectrum. The losses only depend on the kept
    # spectrum and the reconstruction from the kept factors.
    @testset "truncated factorizations" begin
        rng = StableRNG(123)
        labels_a = (:a, :b, :c, :d)
        labels_codomain = (:c, :a)
        labels_domain = (:d, :b)
        a = randn(rng, elt, 2, 3, 4, 2)
        w = randn(rng, elt, size(a))
        function svd_trunc_loss(a, w)
            u, s, vᴴ, _ = svd_trunc(
                a, labels_a, labels_codomain, labels_domain; trunc = truncrank(4)
            )
            us = contractalign((:c, :a, :r′), u, (:c, :a, :r), Matrix(s), (:r, :r′))
            usvᴴ = contractalign(labels_a, us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
            return sum(diag(s) .^ 3) + real(sum(w .* usvᴴ))
        end
        Mooncake.TestUtils.test_rule(rng, svd_trunc_loss, a, w; mode, is_primitive = false)

        b = randn(rng, elt, 2, 3, 2, 3)
        w = randn(rng, elt, 2, 3, 2, 3)
        function eigh_trunc_loss(b, w)
            h = b .+ conj.(TensorAlgebra.permutedims(b, (3, 4, 1, 2)))
            d, v = eigh_trunc(h, (1, 2), (3, 4); trunc = truncrank(3))
            vd = contractalign((:a, :b, :r′), v, (:a, :b, :r), Matrix(d), (:r, :r′))
            vdvᴴ = contractalign(
                (:a, :b, :a′, :b′), vd, (:a, :b, :r′), conj(v), (:a′, :b′, :r′)
            )
            return sum(diag(d) .^ 3) + real(sum(w .* vdvᴴ))
        end
        Mooncake.TestUtils.test_rule(
            rng, eigh_trunc_loss, b, w; mode, is_primitive = false
        )

        # Only the eigenvalues: the eigenvectors of a non-normal matrix have a gauge freedom in
        # their norm as well as their phase.
        function eig_trunc_loss(b)
            d, _ = eig_trunc(b, (1, 2), (3, 4); trunc = truncrank(3))
            return real(sum(diag(d) .^ 3))
        end
        Mooncake.TestUtils.test_rule(rng, eig_trunc_loss, b; mode, is_primitive = false)
    end
end

# A fermionic contraction needs twists in its pullback, so the `TensorMap`s mix dual and non-dual
# legs among both the contracted and the open indices.
@testset "Mooncake rules on a TensorMap (V=$V, eltype=$elt)" for V in (
            Vect[FermionParity](0 => 1, 1 => 1),
        ),
        elt in (ComplexF64,)

    mode = Mooncake.ReverseMode
    rng = StableRNG(123)
    a1 = randn(rng, elt, V ⊗ V' ← V ⊗ V')
    @testset "contract (conj2=$conj2)" for conj2 in (false, true)
        # Conjugation dualizes the spaces, so the conjugated factor is built on the dual ones.
        V2 = conj2 ? V' : V
        a2 = randn(rng, elt, V2 ⊗ V2 ← V2 ⊗ V2)
        f(a1, a2) = contractalign(
            (:i, :l), a1, (:i, :j, :k, :m), conj2 ? conjed(a2) : a2, (:j, :k, :l, :m)
        )
        Mooncake.TestUtils.test_rule(rng, f, a1, a2; mode, is_primitive = false)
    end
    @testset "contract (real and complex)" begin
        a1_real = randn(rng, real(elt), V ⊗ V' ← V ⊗ V')
        a2 = randn(rng, elt, V ⊗ V ← V ⊗ V)
        f(a1, a2) = contractalign((:i, :l), a1, (:i, :j, :k, :m), a2, (:j, :k, :l, :m))
        Mooncake.TestUtils.test_rule(rng, f, a1_real, a2; mode, is_primitive = false)
    end
    @testset "bipermutedims" begin
        Mooncake.TestUtils.test_rule(
            rng, bipermutedims, a1, (3, 1), (4, 2); mode, is_primitive = false
        )
    end
    @testset "bipermutedimsopadd! (real source)" begin
        src = randn(rng, real(elt), V ⊗ V' ← V ⊗ V')
        dest = randn(rng, elt, V' ⊗ V ← V' ⊗ V)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, identity, src, (3, 1), (4, 2), elt(0.7), true;
            mode, is_primitive = true
        )
    end
end

@testset "Mooncake rules with a DiagonalTensorMap" begin
    rng = StableRNG(123)
    u = randn(rng, Float64, ℂ^2 ⊗ ℂ^2 ← ℂ^2)
    s = DiagonalTensorMap(randn(rng, Float64, 2), ℂ^2)
    f(u, s) = contractalign((:i, :j, :v), u, (:i, :j, :u), s, (:u, :v))
    Mooncake.TestUtils.test_rule(
        rng, f, u, s; mode = Mooncake.ReverseMode, is_primitive = false
    )
end
