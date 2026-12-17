using Adapt: adapt
using TensorAlgebra: MatricizeContract
using TensorOperations: @tensor, ncon
using Test: @test, @testset

include("setup.jl")

@testset "tensor network examples (arraytype=$arrayt, eltype=$T)" for arrayt in arraytypes,
        T in (Float32, ComplexF64)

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
