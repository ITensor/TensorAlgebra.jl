using Adapt: adapt
using TensorAlgebra: MatricizeContract
using TensorOperations: ncon, tensorcontract
using Test: @inferred, @test, @testset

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
