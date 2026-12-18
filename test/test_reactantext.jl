using Reactant: Reactant, @jit, ConcreteRNumber, allowscalar
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra as TA
using Test: @test, @testset

# Reactant has no binaries for some platforms, where it loads but can't compile.
if Reactant.Reactant_jll.is_available()
    # Scalar indexing would mean a fallback to an elementwise generic kernel.
    allowscalar(false)
    rng = StableRNG(123)

    @testset "Reactant (eltype=$elt)" for elt in (Float64, ComplexF64)
        r(dims...) = randn(rng, elt, dims...)
        jit(f, args...) = Array(@jit(f(Reactant.to_rarray.(args)...)))

        @testset "bipermutedimsopadd!" begin
            src = r(2, 3, 4)
            dest = r(4, 2, 3)
            for op in (identity, conj), (α, β) in ((true, false), (2, 0), (2, 3))
                f(dest, src) = TA.bipermutedimsopadd!(dest, op, src, (3, 1), (2,), α, β)
                @test jit(f, dest, src) ≈ f(copy(dest), src)
            end
            # Traced `α` and `β`, whose values aren't known while tracing.
            g(dest, src, α, β) = TA.bipermutedimsopadd!(dest, conj, src, (3, 1), (2,), α, β)
            for (α, β) in ((2, 0), (2, 3))
                @test jit(g, dest, src, ConcreteRNumber(elt(α)), ConcreteRNumber(elt(β))) ≈
                    g(copy(dest), src, α, β)
            end
            for (wrap, perm_codomain, perm_domain) in (
                    (TA.conjed, (3, 1), (2,)),
                    (a -> TA.PermutedDimsArray(a, (2, 1, 3)), (3, 2), (1,)),
                    (a -> Base.PermutedDimsArray(a, (2, 1, 3)), (3, 2), (1,)),
                )
                function k(dest, src)
                    return TA.bipermutedimsopadd!(
                        dest, identity, wrap(src), perm_codomain, perm_domain, 2, 3
                    )
                end
                @test jit(k, dest, src) ≈ k(copy(dest), src)
            end
            @test jit(a -> TA.permutedims(a, (2, 3, 1)), src) ≈ permutedims(src, (2, 3, 1))
        end

        @testset "contract" begin
            a1 = r(2, 3, 4)
            a2 = r(4, 5, 3)
            for labels_dest in ((:i, :j), (:j, :i))
                f(a1, a2) =
                    TA.contractalign(labels_dest, a1, (:i, :k, :l), a2, (:l, :j, :k))
                @test jit(f, a1, a2) ≈ f(a1, a2)
            end
            g(a1, a2) = first(TA.contract(a1, (:i, :k, :l), a2, (:j, :m, :n)))
            @test jit(g, a1, a2) ≈ g(a1, a2)
            b = r(4, 3, 2)
            h(a1, b) = first(TA.contract(a1, (:i, :k, :l), b, (:l, :k, :i)))
            @test only(jit(h, a1, b)) ≈ only(h(a1, b))
            s(a1, b) = TA.scalar(h(a1, b))
            @test @jit(s(Reactant.to_rarray(a1), Reactant.to_rarray(b))) ≈ s(a1, b)
        end

        @testset "contractpermopadd!" begin
            a1 = r(2, 3, 4)
            a2 = r(4, 5, 3)
            dest = r(5, 2)
            for (op1, op2) in ((identity, identity), (conj, identity), (identity, conj)),
                    (α, β) in ((true, false), (2, 3))

                function f(dest, a1, a2)
                    return TA.contractpermopadd!(
                        dest, (2,), (1,), op1, a1, (1,), (3, 2), op2, a2, (1, 3), (2,), α, β
                    )
                end
                @test jit(f, dest, a1, a2) ≈ f(copy(dest), a1, a2)
            end
            # Traced `α` and `β`, whose values aren't known while tracing.
            function g(dest, a1, a2, α, β)
                return TA.contractpermopadd!(
                    dest, (2,), (1,), conj, a1, (1,), (3, 2), identity, a2, (1, 3), (2,), α,
                    β
                )
            end
            for (α, β) in ((2, 0), (2, 3))
                @test jit(
                    g,
                    dest,
                    a1,
                    a2,
                    ConcreteRNumber(elt(α)),
                    ConcreteRNumber(elt(β))
                ) ≈
                    g(copy(dest), a1, a2, α, β)
            end
        end

        @testset "dotperm" begin
            a = r(2, 3, 4)
            b = r(4, 2, 3)
            f(a, b) = TA.dotperm(a, b, (2, 3, 1))
            @test @jit(f(Reactant.to_rarray(a), Reactant.to_rarray(b))) ≈ f(a, b)
        end
    end
end
