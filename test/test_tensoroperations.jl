using Adapt: adapt
using TensorAlgebra: TensorAlgebra, ContractAlgorithm, DirectContract, DirectPermute,
    MatricizeContract, TensorOperationsContract, contract, contract!
using TensorOperations: @tensor, DefaultAllocator, DefaultBackend, ManualAllocator,
    StridedBLAS, StridedNative, ncon, tensorcontract
using Test: @inferred, @test, @test_throws, @testset

include("setup.jl")

@testset "tensorcontract (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    A = dev(randn(Float64, (3, 20, 5, 3, 4)))
    B = dev(randn(Float64, (5, 6, 20, 3)))
    C1 = @inferred tensorcontract(
        A, ((1, 4, 5), (2, 3)), false, B, ((3, 1), (2, 4)), false,
        ((1, 5, 3, 2, 4), ()), 1.0
    )
    C2 = @inferred tensorcontract(
        A,
        ((1, 4, 5), (2, 3)),
        false,
        B,
        ((3, 1), (2, 4)),
        false,
        ((1, 5, 3, 2, 4), ()),
        1.0,
        MatricizeContract()
    )
    @test C1 ≈ C2
end

elts = (Float32, Float64, ComplexF32, ComplexF64)

@testset "tensor network examples (arraytype=$arrayt, eltype=$T)" for arrayt in arraytypes,
        T in elts

    dev = adapt(arrayt)
    D1, D2, D3 = 30, 40, 20
    d1, d2 = 2, 3
    A1 = dev(rand(T, D1, d1, D2) .- 1 // 2)
    A2 = dev(rand(T, D2, d2, D3) .- 1 // 2)
    rhoL = dev(rand(T, D1, D1) .- 1 // 2)
    rhoR = dev(rand(T, D3, D3) .- 1 // 2)
    H = dev(rand(T, d1, d2, d1, d2) .- 1 // 2)

    @tensor HrA12[a, s1, s2, c] :=
        rhoL[a, a'] * A1[a', t1, b] * A2[b, t2, c'] * rhoR[c', c] * H[s1, s2, t1, t2]
    @tensor backend = MatricizeContract() HrA12′[a, s1, s2, c] :=
        rhoL[a, a'] * A1[a', t1, b] * A2[b, t2, c'] * rhoR[c', c] * H[s1, s2, t1, t2]

    @test HrA12 ≈ HrA12′
    @test HrA12 ≈ ncon(
        [rhoL, H, A2, rhoR, A1],
        [[-1, 1], [-2, -3, 4, 5], [2, 5, 3], [3, -4], [1, 4, 2]];
        backend = MatricizeContract()
    )
    E = @tensor rhoL[a', a] *
        A1[a, s, b] *
        A2[b, s', c] *
        rhoR[c, c'] *
        H[t, t', s, s'] *
        conj(A1[a', t, b']) *
        conj(A2[b', t', c'])
    @test E ≈ @tensor backend = MatricizeContract() rhoL[a', a] *
        A1[a, s, b] *
        A2[b, s', c] *
        rhoR[c, c'] *
        H[t, t', s, s'] *
        conj(A1[a', t, b']) *
        conj(A2[b', t', c'])
end

function generate_random_network(
        num_contracted_inds, num_open_inds, max_dim, max_ind_per_tensor
    )
    contracted_indices = repeat(collect(1:num_contracted_inds), 2)
    open_indices = collect(1:num_open_inds)
    dimensions = [
        repeat(rand(1:max_dim, num_contracted_inds), 2)
        rand(1:max_dim, num_open_inds)
    ]

    sizes = Vector{Int64}[]
    indices = Vector{Int64}[]

    while !isempty(contracted_indices) || !isempty(open_indices)
        num_inds = rand(
            1:min(max_ind_per_tensor, length(contracted_indices) + length(open_indices))
        )

        cur_inds = Int64[]
        cur_dims = Int64[]

        for _ in 1:num_inds
            curind_index = rand(1:(length(contracted_indices) + length(open_indices)))

            if curind_index <= length(contracted_indices)
                push!(cur_inds, contracted_indices[curind_index])
                push!(cur_dims, dimensions[curind_index])
                deleteat!(contracted_indices, curind_index)
                deleteat!(dimensions, curind_index)
            else
                tind = curind_index - length(contracted_indices)
                push!(cur_inds, -open_indices[tind])
                push!(cur_dims, dimensions[curind_index])
                deleteat!(open_indices, tind)
                deleteat!(dimensions, curind_index)
            end
        end

        push!(sizes, cur_dims)
        push!(indices, cur_inds)
    end
    return sizes, indices
end

@testset "random contractions (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    MAX_CONTRACTED_INDICES = 10
    MAX_OPEN_INDICES = 5
    MAX_DIM = 5
    MAX_IND_PER_TENS = 3
    NUM_TESTS = 10

    for _ in 1:NUM_TESTS
        sizes, indices = generate_random_network(
            rand(1:MAX_CONTRACTED_INDICES), rand(1:MAX_OPEN_INDICES), MAX_DIM,
            MAX_IND_PER_TENS
        )
        tensors = map(size -> dev(randn(size...)), sizes)
        result1 = ncon(tensors, indices)
        result2 = ncon(tensors, indices; backend = MatricizeContract())
        @test result1 ≈ result2
    end
end

@testset "TensorOperationsContract allocator (arraytype=$arrayt, eltype=$T)" for arrayt in
        arraytypes,
        T in elts

    dev = adapt(arrayt)
    a1 = dev(randn(T, 4, 5, 3))
    a2 = dev(randn(T, 3, 6))
    labels1 = (:i, :j, :k)
    labels2 = (:k, :l)
    ref, ref_labels = contract(a1, labels1, a2, labels2)

    @test TensorOperationsContract() isa ContractAlgorithm

    @testset "allocator = $(nameof(typeof(alloc)))" for alloc in
        (
            DefaultAllocator(),
            ManualAllocator(),
        )
        alg = TensorOperationsContract(; allocator = alloc)
        c, labels = contract(a1, labels1, a2, labels2; alg)
        @test labels == ref_labels
        @test c ≈ ref

        c_dest = similar(ref)
        contract!(c_dest, ref_labels, a1, labels1, a2, labels2; alg)
        @test c_dest ≈ ref
    end

    # The `ContractAlgorithm(backend, allocator)` constructor seam.
    seam = ContractAlgorithm(DefaultBackend(), ManualAllocator())
    @test contract(a1, labels1, a2, labels2; alg = seam)[1] ≈ ref

    # `nothing` fields fall back to the TensorOperations defaults.
    @test contract(a1, labels1, a2, labels2; alg = TensorOperationsContract())[1] ≈ ref
end

@testset "TensorOperations backends (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    a = dev(randn(ComplexF64, 2, 3, 4))
    for kwargs in (
            (; alg = DirectPermute(; backend = DefaultBackend())),
            (; alg = (; backend = DefaultBackend())), (; backend = DefaultBackend()),
        )
        dest = dev(zeros(ComplexF64, 4, 2, 3))
        TensorAlgebra.permutedimsconjadd!(dest, true, a, (3, 1, 2), 2, 0; kwargs...)
        @test Array(dest) ≈ 2 * conj(permutedims(Array(a), (3, 1, 2)))
    end

    a1 = dev(randn(Float64, 3, 4, 5))
    a2 = dev(randn(Float64, 5, 4, 2))
    labels1, labels2 = (:i, :j, :k), (:k, :j, :l)
    ref = contract(Array(a1), labels1, Array(a2), labels2)[1]
    @test Array(contract(a1, labels1, a2, labels2; backend = DefaultBackend())[1]) ≈ ref
    arrayt === Array || continue
    args = (similar(ref), a1, a2)
    f = TensorAlgebra.contract!
    @test TensorAlgebra.select_algorithm(f, nothing, args; backend = StridedBLAS()) ===
        MatricizeContract(; backend = StridedBLAS())
    @test TensorAlgebra.select_algorithm(f, nothing, args; backend = StridedNative()) ===
        DirectContract(; backend = StridedNative())
    @test TensorAlgebra.select_algorithm(f, nothing, args; backend = DefaultBackend()) ===
        MatricizeContract(; backend = StridedBLAS())
    for kwargs in (
            (; backend = StridedBLAS()), (; backend = StridedNative()),
            (; alg = MatricizeContract(; backend = DefaultBackend())),
            (; alg = DirectContract(; backend = DefaultBackend())),
        )
        @test contract(a1, labels1, a2, labels2; kwargs...)[1] ≈ ref
    end
    @test_throws ArgumentError contract(
        a1, labels1, a2, labels2;
        alg = MatricizeContract(; backend = StridedBLAS(), permute_alg = DirectPermute())
    )
    @test_throws MethodError contract(
        a1, labels1, a2, labels2; alg = DirectContract(; backend = StridedBLAS())
    )
end
