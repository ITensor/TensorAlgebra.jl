using Adapt: adapt
using Bumper: Bumper
using TensorAlgebra: TensorAlgebra, DefaultAllocator, DirectPermute, allocator_checkpoint!,
    allocator_reset!, checkpoint, contract, matricize, output_allocator, permutedims,
    similar_map, temporary_allocator, unmatricizecopy
using TensorKit: TensorKit, ℂ, ⊗
using TensorOperations: TensorOperations as TO
using Test: @test, @test_throws, @testset

include("setup.jl")

# Counts the dense allocations served from it, and records its checkpoints and resets.
struct CountingAllocator
    nallocs::Base.RefValue{Int}
    log::Vector{Any}
end
CountingAllocator() = CountingAllocator(Ref(0), Any[])
function TensorAlgebra.similar_map(
        allocator::CountingAllocator, prototype::DenseArray, ::Type{T},
        axes_codomain::Tuple{Vararg{Base.OneTo}}, axes_domain::Tuple{Vararg{Base.OneTo}}
    ) where {T}
    allocator.nallocs[] += 1
    return similar_map(prototype, T, axes_codomain, axes_domain)
end
function TensorAlgebra.allocator_checkpoint!(allocator::CountingAllocator)
    cp = length(allocator.log) + 1
    push!(allocator.log, (:checkpoint, cp))
    return cp
end
function TensorAlgebra.allocator_reset!(allocator::CountingAllocator, cp)
    push!(allocator.log, (:reset, cp))
    return allocator
end

@testset "allocators (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(3, 4, 5))
    b = dev(randn(4, 6, 5))

    @testset "output and temporary allocators" begin
        allocator = CountingAllocator()
        @test output_allocator(allocator) === DefaultAllocator()
        @test output_allocator(temporary_allocator(allocator)) === allocator
        @test temporary_allocator(temporary_allocator(allocator)) ===
            temporary_allocator(allocator)
        @test temporary_allocator(DefaultAllocator()) === DefaultAllocator()
    end

    @testset "permute, matricize and unmatricize" begin
        # Results are outputs, so they come from the allocator only through `temporary`.
        allocator = CountingAllocator()
        a_perm = permutedims(a, (2, 1, 3); allocator)
        @test allocator.nallocs[] == 0
        @test a_perm ≈ Base.permutedims(a, (2, 1, 3))
        a_perm = permutedims(a, (2, 1, 3); allocator = temporary_allocator(allocator))
        @test allocator.nallocs[] == 1
        @test a_perm ≈ Base.permutedims(a, (2, 1, 3))

        allocator = CountingAllocator()
        m = matricize(a, (1, 3), (2,); allocator)
        @test allocator.nallocs[] == 0
        m = matricize(a, (1, 3), (2,); allocator = temporary_allocator(allocator))
        @test allocator.nallocs[] == 1
        @test m ≈ reshape(Base.permutedims(a, (1, 3, 2)), (15, 4))
        # A view allocates nothing.
        matricize(a, (1,), (2, 3); allocator = temporary_allocator(allocator))
        @test allocator.nallocs[] == 1

        allocator = CountingAllocator()
        a_unmat = unmatricizecopy(
            m, (Base.OneTo(3), Base.OneTo(5)), (Base.OneTo(4),);
            allocator = temporary_allocator(allocator)
        )
        @test allocator.nallocs[] == 1
        @test a_unmat ≈ Base.permutedims(a, (1, 3, 2))
    end

    @testset "contract" begin
        c_ref, labels_ref = contract(a, (:i, :j, :k), b, (:j, :l, :k))
        allocator = CountingAllocator()
        c, labels = contract(a, (:i, :j, :k), b, (:j, :l, :k); allocator)
        @test labels == labels_ref
        @test c ≈ c_ref
        nallocs = allocator.nallocs[]
        @test nallocs > 0
        # The temporaries are released by one checkpoint and reset around them.
        @test allocator.log == [(:checkpoint, 1), (:reset, 1)]

        # As a temporary itself, the output comes from the allocator too.
        allocator = CountingAllocator()
        c, _ = contract(
            a,
            (:i, :j, :k),
            b,
            (:j, :l, :k);
            allocator = temporary_allocator(allocator)
        )
        @test allocator.nallocs[] == nallocs + 1
        @test c ≈ c_ref

        # The allocator reaches the permutes of a chosen permute algorithm.
        allocator = CountingAllocator()
        alg = TensorAlgebra.MatricizeContract(; permute_alg = DirectPermute())
        c, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k); alg, allocator)
        @test allocator.nallocs[] == nallocs
        @test c ≈ c_ref
    end

    @testset "unknown allocators" begin
        # An allocator that provides no dense storage is an error, not ignored.
        @test_throws ArgumentError similar_map(
            :unknown, a, Float64, (Base.OneTo(3),), (Base.OneTo(20),)
        )
        @test_throws ArgumentError permutedims(
            a, (2, 1, 3); allocator = temporary_allocator(:unknown)
        )
        @test_throws ArgumentError contract(
            a, (:i, :j, :k), b, (:j, :l, :k); allocator = :unknown
        )
    end

    @testset "checkpoint" begin
        allocator = CountingAllocator()
        result = checkpoint(allocator) do
            checkpoint(() -> nothing, allocator)
            return 2
        end
        @test result == 2
        @test allocator.log ==
            [(:checkpoint, 1), (:checkpoint, 2), (:reset, 2), (:reset, 1)]
        @test checkpoint(() -> 3, DefaultAllocator()) == 3
        @test isnothing(allocator_checkpoint!(DefaultAllocator()))
        @test allocator_reset!(DefaultAllocator(), nothing) === DefaultAllocator()
    end
end

# A `BufferAllocator` backed by the storage of each array type, and one backed by storage of a
# different kind.
buffer_allocator(::Type{Array}) = TO.BufferAllocator()
buffer_allocator(::Type{JLArray}) = TO.JLBufferAllocator()
@isdefined(CuArray) && (buffer_allocator(::Type{CuArray}) = TO.CUDABufferAllocator())
other_buffer_allocator(::Type{Array}) = TO.JLBufferAllocator()
other_buffer_allocator(::Type) = TO.BufferAllocator()

@testset "BufferAllocator storage (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(3, 4, 5))
    b = dev(randn(4, 6, 5))
    c_ref, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k))

    buffer = buffer_allocator(arrayt)
    m = similar_map(buffer, a, Float64, (Base.OneTo(3),), (Base.OneTo(20),))
    @test m isa arrayt{Float64, 2}
    @test size(m) == (3, 20)
    @test buffer.offset > 0

    buffer = buffer_allocator(arrayt)
    c, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k); allocator = buffer)
    @test c isa arrayt{Float64, 2}
    @test c ≈ c_ref
    @test buffer.offset == 0
    # `max_offset` records what the temporaries took from the buffer.
    @test buffer.max_offset > 0

    # A buffer whose storage can't back this array type is an error, not ignored.
    @test_throws ArgumentError similar_map(
        other_buffer_allocator(arrayt), a, Float64, (Base.OneTo(3),), (Base.OneTo(20),)
    )
    @test_throws ArgumentError contract(
        a, (:i, :j, :k), b, (:j, :l, :k); allocator = other_buffer_allocator(arrayt)
    )
end

@testset "TensorOperations allocators" begin
    a = randn(3, 4, 5)
    b = randn(4, 6, 5)
    c_ref, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k))

    @testset "conversion" begin
        buffer = TO.BufferAllocator()
        @test TensorAlgebra.to_tensoroperations_allocator(DefaultAllocator()) ===
            TO.DefaultAllocator()
        @test TensorAlgebra.to_tensoroperations_allocator(temporary_allocator(buffer)) ===
            buffer
        @test TensorAlgebra.to_tensoroperations_allocator(buffer) === buffer
        @test TensorAlgebra.to_tensoroperations_allocator(TO.ManualAllocator()) ===
            TO.ManualAllocator()
        slab = Bumper.SlabBuffer()
        @test TensorAlgebra.to_tensoroperations_allocator(slab) === slab
        @test TensorAlgebra.to_tensoroperations_allocator(temporary_allocator(slab)) ===
            slab
        @test_throws ArgumentError TensorAlgebra.to_tensoroperations_allocator(:unknown)
    end

    @testset "Bumper buffer" begin
        slab = Bumper.SlabBuffer()
        current = slab.current
        m = similar_map(slab, a, Float64, (Base.OneTo(3),), (Base.OneTo(20),))
        @test m isa Matrix{Float64}
        @test size(m) == (3, 20)
        @test slab.current > current
        TensorAlgebra.allocator_reset!(slab, TensorAlgebra.allocator_checkpoint!(slab))
        # Only bits types are served from the buffer.
        m = similar_map(slab, a, BigFloat, (Base.OneTo(3),), (Base.OneTo(4),))
        @test m isa Matrix{BigFloat}

        for backend in (TensorAlgebra.NativeBackend(), TO.StridedBLAS())
            slab = Bumper.SlabBuffer()
            current = slab.current
            c, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k); backend, allocator = slab)
            @test c ≈ c_ref
            @test slab.current == current
        end

        # As a temporary itself, the output stays in the buffer until it is reset.
        slab = Bumper.SlabBuffer()
        current = slab.current
        c, _ = contract(
            a, (:i, :j, :k), b, (:j, :l, :k); allocator = temporary_allocator(slab)
        )
        @test c ≈ c_ref
        @test slab.current >= current + sizeof(c)
    end

    @testset "permutes pass the allocator to the backend" begin
        # TensorOperations rejects an allocator it doesn't support, which shows that the
        # allocator reached the permute.
        alg = DirectPermute(; backend = TO.StridedBLAS())
        allocator = :unknown
        @test_throws ArgumentError TensorAlgebra.bipermutedimsconj(
            false, a, (2, 1), (3,); alg, allocator
        )
        @test_throws ArgumentError TensorAlgebra.bipermutedimsconjscale(
            false, a, (2, 1), (3,), 2; alg, allocator
        )
        @test_throws ArgumentError TensorAlgebra.bipermutedimsconjadd(
            randn(4, 3, 5), false, a, (2, 1), (3,), 2, 3; alg, allocator
        )
        @test_throws ArgumentError TensorAlgebra.matricizeopcopy(
            identity, a, (2, 1), (3,); alg, allocator
        )
    end

    @testset "BufferAllocator" begin
        buffer = TO.BufferAllocator()
        m = similar_map(buffer, a, Float64, (Base.OneTo(3),), (Base.OneTo(20),))
        @test m isa Matrix{Float64}
        @test size(m) == (3, 20)
        @test buffer.offset > 0
        TensorAlgebra.allocator_reset!(buffer, TensorAlgebra.allocator_checkpoint!(buffer))
        # Only bits types are served from the buffer.
        m = similar_map(buffer, a, BigFloat, (Base.OneTo(3),), (Base.OneTo(4),))
        @test m isa Matrix{BigFloat}

        buffer = TO.BufferAllocator()
        c, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k); allocator = buffer)
        @test c ≈ c_ref
        @test buffer.offset == 0
    end

    @testset "TensorOperations backends ($backend)" for backend in
        (
            TO.StridedBLAS(),
            TO.StridedNative(),
            TO.DefaultBackend(),
        )
        buffer = TO.BufferAllocator()
        c, _ = contract(a, (:i, :j, :k), b, (:j, :l, :k); backend, allocator = buffer)
        @test c ≈ c_ref
        a_perm = permutedims(
            a, (2, 1, 3); alg = DirectPermute(; backend), allocator = buffer
        )
        @test a_perm ≈ Base.permutedims(a, (2, 1, 3))
    end

    @testset "TensorKit" begin
        t1 = randn(ℂ^2 ⊗ ℂ^3, ℂ^4)
        t2 = randn(ℂ^4, ℂ^5)
        t_ref, labels_ref = contract(t1, (:i, :j, :k), t2, (:k, :l))
        t, labels =
            contract(t1, (:i, :j, :k), t2, (:k, :l); allocator = TO.BufferAllocator())
        @test labels == labels_ref
        @test t ≈ t_ref
    end
end
