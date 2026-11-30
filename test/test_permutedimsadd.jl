using Adapt: adapt
using JLArrays: JLArray
using TensorAlgebra: TensorAlgebra, ConjBroadcasted, PermutedDims, add!,
    bipermutedimsopadd!, permuteddims, permutedimsadd!, permutedimsopadd!, scaleadd!
using Test: @test, @test_throws, @testset

# A non-`AbstractArray` operand, to check that `permuteddims` falls back to `PermutedDims`.
struct NotAnArray{P}
    parent::P
end

@testset "[permutedims]add!" begin
    @testset "scaleadd!(b, a, α, β) (arraytype=$arrayt)" for arrayt in (Array, JLArray)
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
        (
            Array,
            JLArray,
        )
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
    @testset "add!(b, a) (arraytype=$arrayt)" for arrayt in (Array, JLArray)
        dev = adapt(arrayt)
        a = dev(randn(2, 2, 2))
        b = dev(randn(2, 2, 2))
        b′ = copy(b)
        add!(b′, a)
        @test b′ ≈ b + a
    end
    @testset "permutedimsadd! (arraytype=$arrayt)" for arrayt in (Array, JLArray)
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
    @testset "permutedimsopadd! with mixed element types (op=$op)" for op in
        (identity, conj)
        a = randn(Float32, 2, 3, 4)
        perm = (3, 1, 2)
        α = 2.0 + 1.0im
        for β in (0, 3)
            b = randn(ComplexF64, 4, 2, 3)
            b′ = copy(b)
            permutedimsopadd!(b′, op, a, perm, α, β)
            @test b′ ≈ β * b + α * permutedims(op.(a), perm)
        end
        # A complex scale that a real destination cannot hold.
        @test_throws InexactError permutedimsopadd!(
            zeros(4, 2, 3), op, randn(2, 3, 4), perm, 1.0im, 0
        )
    end
    @testset "bipermutedimsopadd! unwraps PermutedDimsArray src (arraytype=$arrayt)" for arrayt in
        (
            Array,
            JLArray,
        )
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
    @testset "permuteddims dispatch" begin
        a = randn(2, 3, 4)
        # An `AbstractArray` gets a `TensorAlgebra.PermutedDimsArray` view.
        @test permuteddims(a, (3, 1, 2)) isa TensorAlgebra.PermutedDimsArray
        @test permuteddims(a, (3, 1, 2)) == permutedims(a, (3, 1, 2))
        # Any other operand gets a generic `PermutedDims` node wrapping it unchanged.
        x = NotAnArray(a)
        p = permuteddims(x, (3, 1, 2))
        @test p isa PermutedDims
        @test parent(p) === x
    end
    @testset "TensorAlgebra.PermutedDimsArray (arraytype=$arrayt)" for arrayt in
        (Array, JLArray)
        dev = adapt(arrayt)
        a = dev(randn(2, 3, 4))
        perm = (3, 1, 2)
        p = TensorAlgebra.PermutedDimsArray(a, perm)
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
        @test 2 .* p .+ p isa arrayt{Float64, 3}
        @test 2 .* p .+ p ≈ 3 * permutedims(a, perm)
        @test_throws ArgumentError TensorAlgebra.PermutedDimsArray(a, (1, 1, 2))
        @test_throws ArgumentError TensorAlgebra.PermutedDimsArray(a, (2, 1))
        if arrayt === Array
            @test p == permutedims(a, perm)
            @test p[4, 1, 2] == a[1, 2, 4]
            p[4, 1, 2] = 7
            @test a[1, 2, 4] == 7
        end
    end
    @testset "bipermutedimsopadd! unwraps PermutedDims src (arraytype=$arrayt)" for arrayt in
        (
            Array,
            JLArray,
        )
        dev = adapt(arrayt)
        parent = dev(randn(2, 3, 4, 5))
        w = (3, 1, 4, 2)
        src = PermutedDims(parent, w)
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
        (
            Array,
            JLArray,
        )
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
        (
            Array,
            JLArray,
        )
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
    @testset "bipermutedimsopadd! 0-dim with β=0 must not read dest (eltype=$T)" for T in
        (
            Float64,
            BigFloat,
        )
        # With β=0, `dest` is write-only by BLAS convention; its contents need not be
        # defined. For element types whose `undef` storage is unreadable (e.g. mutable
        # `BigFloat`), reading the slot would throw `UndefRefError`.
        src = fill(T(7))
        for op in (identity, conj)
            dest = Array{T, 0}(undef)
            bipermutedimsopadd!(dest, op, src, (), (), true, false)
            @test dest[] == op(src[])
        end
        # With β nonzero, both reads and writes go through with the accumulating
        # semantics `dest = β * dest + α * op(src)`.
        dest = fill(T(2))
        bipermutedimsopadd!(dest, identity, src, (), (), T(3), T(5))
        @test dest[] == 3 * 7 + 5 * 2
    end
    @testset "permutedims / permutedims! (out-of-place, arraytype=$arrayt)" for arrayt in
        (
            Array,
            JLArray,
        )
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
    @testset "permutedimsopadd! (arraytype=$arrayt)" for arrayt in (Array,)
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
    @testset "permutedims* split forms match the flat forms" begin
        a = randn(ComplexF64, 2, 3, 4)
        ref = permutedims(a, (3, 1, 2))
        for β in (0, 3)
            b = randn(ComplexF64, 4, 2, 3)
            b′ = copy(b)
            permutedimsadd!(b′, a, (3, 1), (2,), 2, β)
            @test b′ ≈ β * b + 2 * ref
            b′ = copy(b)
            TensorAlgebra.bipermutedimsadd!(b′, a, (3, 1), (2,), 2, β)
            @test b′ ≈ β * b + 2 * ref
            b′ = copy(b)
            permutedimsopadd!(b′, conj, a, (3, 1), (2,), 2, β)
            @test b′ ≈ β * b + 2 * conj(ref)
            b′ = copy(b)
            TensorAlgebra.permutedimsconjadd!(b′, true, a, (3,), (1, 2), 2, β)
            @test b′ ≈ β * b + 2 * conj(ref)
        end
        @test TensorAlgebra.permutedimsop(conj, a, (3, 1, 2)) == conj(ref)
        @test TensorAlgebra.permutedimsop(conj, a, (3, 1), (2,)) == conj(ref)
        @test TensorAlgebra.bipermutedimsop(conj, a, (3, 1), (2,)) == conj(ref)
        @test TensorAlgebra.permutedimsconj(true, a, (3, 1, 2)) == conj(ref)
        @test TensorAlgebra.permutedimsconj(false, a, (3,), (1, 2)) == ref
        @test TensorAlgebra.bipermutedimsconj(false, a, (3,), (1, 2)) == ref
    end
end
