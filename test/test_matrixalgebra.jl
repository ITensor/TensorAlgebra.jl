using Adapt: adapt
using LinearAlgebra: Diagonal, I, diag, norm
using MatrixAlgebraKit: qr_compact, svd_trunc, truncrank
using StableRNGs: StableRNG
using TensorAlgebra.MatrixAlgebra: MatrixAlgebra, truncdegen
using Test: @test, @test_throws, @testset

include("setup.jl")

# JLArray refuses conversion to a pointer, so LAPACK-backed operations (MatrixAlgebraKit
# factorizations, dense matrix functions) can't run on it.
const lapack_arraytypes = filter(arrayt -> nameof(arrayt) !== :JLArray, arraytypes)

elts = (Float32, Float64, ComplexF32, ComplexF64)

@testset "TensorAlgebra.MatrixAlgebra (arraytype=$arrayt, elt=$elt)" for arrayt in
        lapack_arraytypes,
        elt in elts

    dev = adapt(arrayt)
    @testset "Truncate degenerate" begin
        s = Diagonal(real(elt)[2.0, 0.32, 0.3, 0.29, 0.01, 0.01])
        n = length(diag(s))
        rng = StableRNG(123)
        u, _ = qr_compact(randn(rng, elt, n, n); positive = true)
        v, _ = qr_compact(randn(rng, elt, n, n); positive = true)
        a = dev(u * s * v)

        ũ, s̃, ṽ = svd_trunc(a; trunc = truncdegen(truncrank(n); atol = 0.1))
        @test size(ũ) == (n, n)
        @test size(s̃) == (n, n)
        @test size(ṽ) == (n, n)
        @test ũ * s̃ * ṽ ≈ a

        # The absolute tolerance must sit above the BLAS-dependent noise in the recovered
        # degenerate pair (about 1eps on some builds) while staying far below the smallest
        # genuine gap in the spectrum.
        for kwargs in (
                (; atol = 100eps(real(elt))),
                (; rtol = (√eps(real(elt)))),
                (; atol = 100eps(real(elt)), rtol = (√eps(real(elt)))),
            )
            ũ, s̃, ṽ = svd_trunc(a; trunc = truncdegen(truncrank(5); kwargs...))
            @test size(ũ) == (n, 4)
            @test size(s̃) == (4, 4)
            @test size(ṽ) == (4, n)
            @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.01, 0.01])
        end

        for kwargs in (
                (; atol = eps(real(elt))),
                (; rtol = eps(real(elt))),
                (; atol = eps(real(elt)), rtol = eps(real(elt))),
            )
            ũ, s̃, ṽ = svd_trunc(a; trunc = truncdegen(truncrank(4); kwargs...))
            @test size(ũ) == (n, 4)
            @test size(s̃) == (4, 4)
            @test size(ṽ) == (4, n)
            @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.01, 0.01])
        end

        trunc = truncdegen(truncrank(3); atol = 0.01 - √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 3)
        @test size(s̃) == (3, 3)
        @test size(ṽ) == (3, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); rtol = 0.01 / 0.3 - √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 3)
        @test size(s̃) == (3, 3)
        @test size(ṽ) == (3, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = 0.01 + √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 2)
        @test size(s̃) == (2, 2)
        @test size(ṽ) == (2, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); rtol = 0.01 / 0.29 + √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 2)
        @test size(s̃) == (2, 2)
        @test size(ṽ) == (2, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = 0.02 - √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 2)
        @test size(s̃) == (2, 2)
        @test size(ṽ) == (2, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); rtol = 0.02 / 0.29 - √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 2)
        @test size(s̃) == (2, 2)
        @test size(ṽ) == (2, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = 0.03 + √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 1)
        @test size(s̃) == (1, 1)
        @test size(ṽ) == (1, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.32, 0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); rtol = 0.03 / 0.29 + √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 1)
        @test size(s̃) == (1, 1)
        @test size(ṽ) == (1, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.32, 0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = 0.01, rtol = 0.03 / 0.29 + √eps(real(elt)))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 1)
        @test size(s̃) == (1, 1)
        @test size(ṽ) == (1, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.32, 0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = 0.03 + √eps(real(elt)), rtol = 0.01 / 0.29)
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 1)
        @test size(s̃) == (1, 1)
        @test size(ṽ) == (1, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.32, 0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = (2 - 0.29) - √(eps(real(elt))))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 1)
        @test size(s̃) == (1, 1)
        @test size(ṽ) == (1, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.32, 0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); rtol = (2 - 0.29) / 0.29 - √(eps(real(elt))))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 1)
        @test size(s̃) == (1, 1)
        @test size(ṽ) == (1, n)
        @test norm(ũ * s̃ * ṽ - a) ≈ norm([0.32, 0.3, 0.29, 0.01, 0.01])

        trunc = truncdegen(truncrank(3); atol = (2 - 0.29) + √(eps(real(elt))))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 0)
        @test size(s̃) == (0, 0)
        @test size(ṽ) == (0, n)
        @test norm(ũ * s̃ * ṽ) ≈ 0

        trunc = truncdegen(truncrank(3); rtol = (2 - 0.29) / 0.29 + √(eps(real(elt))))
        ũ, s̃, ṽ = svd_trunc(a; trunc)
        @test size(ũ) == (n, 0)
        @test size(s̃) == (0, 0)
        @test size(ṽ) == (0, n)
        @test norm(ũ * s̃ * ṽ) ≈ 0
    end

    @testset "powh_safe / sqrth_safe / invsqrth_safe" begin
        n = 4
        rng = StableRNG(123)
        B = randn(rng, elt, 2n, n)
        A = dev(B' * B)
        sqrtA = MatrixAlgebra.sqrth_safe(A)
        @test sqrtA * sqrtA ≈ A
        @test sqrtA ≈ sqrtA'

        invsqrtA = MatrixAlgebra.invsqrth_safe(A)
        @test Array(invsqrtA * sqrtA) ≈ I(n)

        # The paired form shares one eigendecomposition, so it has to agree with the
        # separate calls.
        P, Pinv = MatrixAlgebra.sqrth_invsqrth_safe(A)
        @test P ≈ sqrtA
        @test Pinv ≈ invsqrtA

        # Integer power: passes through without clamping affecting result.
        @test MatrixAlgebra.powh_safe(A, 2) ≈ A * A

        # `pow_diag_safe` rejects non-diagonal inputs.
        @test_throws ArgumentError MatrixAlgebra.pow_diag_safe(A, 1 // 2)
    end
end

@testset "Diagonal paths of powh_safe (arraytype=$arrayt, elt=$elt)" for arrayt in
        arraytypes,
        elt in elts

    dev = adapt(arrayt)
    n = 4

    # The paired form agrees with the separate calls on the `isdiag` fast path too.
    Mddiag = dev(Matrix(Diagonal(rand(real(elt), n) .+ 1)))
    Pd, Pdinv = MatrixAlgebra.sqrth_invsqrth_safe(Mddiag)
    @test Pd ≈ MatrixAlgebra.sqrth_safe(Mddiag)
    @test Pdinv ≈ MatrixAlgebra.invsqrth_safe(Mddiag)

    # Diagonal-input dispatch path.
    d = rand(real(elt), n)
    D = Diagonal(dev(d))
    @test MatrixAlgebra.sqrth_safe(D) ≈
        MatrixAlgebra.pow_diag_safe(D, 1 // 2)

    # `isdiag` fast-path: a dense matrix that happens to be diagonal-
    # structured goes through `pow_diag_safe`, not `eigh_full`, and
    # the result keeps the input's type (the clamped powers are written
    # back onto a `copy` through `MAK.diagview`).
    Mdiag = dev(Matrix(Diagonal(d)))
    sqrtMdiag = MatrixAlgebra.powh_safe(Mdiag, 1 // 2)
    @test sqrtMdiag isa arrayt{real(elt), 2}
    @test sqrtMdiag ≈ MatrixAlgebra.pow_diag_safe(D, 1 // 2)
    @test MatrixAlgebra.pow_diag_safe(D, 1 // 2) isa Diagonal

    # `pow_diag_safe` directly on a diagonal-structured `AbstractMatrix`.
    @test MatrixAlgebra.pow_diag_safe(Mdiag, 1 // 2) ≈
        MatrixAlgebra.pow_diag_safe(D, 1 // 2)

    # Positional-`tol` form and the in-place `pow_diag_safe!` kernel agree with
    # the keyword form. Entries below `tol` clamp to zero.
    Dc = Diagonal(dev(real(elt)[4, 9, 0]))
    @test MatrixAlgebra.pow_diag_safe(Dc, 1 // 2, 1.0e-8) ==
        Diagonal(dev(real(elt)[2, 3, 0]))
    Dp = copy(Dc)
    @test MatrixAlgebra.pow_diag_safe!(Dp, Dc, 1 // 2, 1.0e-8) === Dp
    @test Dp == Diagonal(dev(real(elt)[2, 3, 0]))
end
