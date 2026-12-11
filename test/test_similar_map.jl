using Adapt: adapt
using Random: default_rng
using TensorAlgebra:
    TensorAlgebra, fill_map, ones_map, rand_map, randn_map, similar_map, zeros_map
using Test: @test, @testset

include("setup.jl")

@testset "similar_map (arraytype=$arrayt, eltype=$T)" for arrayt in arraytypes,
        T in (Float32, Float64, ComplexF32, ComplexF64)

    dev = adapt(arrayt)
    prototype = dev(randn(T, 3))
    cod = (Base.OneTo(2), Base.OneTo(3))
    dom = (Base.OneTo(4), Base.OneTo(5))

    # With explicit element type.
    O = similar_map(prototype, Float32, cod, dom)
    @test O isa arrayt{Float32, 4}
    @test size(O) == (2, 3, 4, 5)

    # Element type defaults to `eltype(prototype)`.
    O2 = similar_map(prototype, cod, dom)
    @test O2 isa arrayt{T, 4}
    @test size(O2) == (2, 3, 4, 5)

    # Mixed-eltype prototype propagates to the default.
    O3 = similar_map(dev(zeros(ComplexF32, 1)), (Base.OneTo(2),), (Base.OneTo(3),))
    @test O3 isa arrayt{ComplexF32, 2}
    @test size(O3) == (2, 3)
end

# The flat axis-friendly constructors fill Base's gap: `randn`/`rand` reject `Base.OneTo`.
@testset "flat construction ($T)" for T in (Float32, Float64, ComplexF32, ComplexF64)
    ax = (Base.OneTo(2), Base.OneTo(3))
    z = TensorAlgebra.zeros(T, ax)
    @test z isa Matrix{T}
    @test size(z) == (2, 3)
    @test iszero(z)
    o = TensorAlgebra.ones(T, ax)
    @test o isa Matrix{T}
    @test size(o) == (2, 3)
    @test all(isone, o)
    fl = TensorAlgebra.fill(T(2), ax)
    @test fl isa Matrix{T}
    @test size(fl) == (2, 3)
    @test all(==(T(2)), fl)
    for f in (TensorAlgebra.randn, TensorAlgebra.rand)
        a = f(default_rng(), T, ax)
        @test a isa Matrix{T}
        @test size(a) == (2, 3)
    end
end

# The dense map constructors flatten `(axes_codomain..., conj.(axes_domain)...)`; `conj` is a
# no-op on a dense axis, so the shape is the concatenation of codomain and domain lengths.
@testset "map construction ($T)" for T in (Float32, Float64, ComplexF32, ComplexF64)
    cod = (Base.OneTo(2), Base.OneTo(3))
    dom = (Base.OneTo(4),)

    z = zeros_map(T, cod, dom)
    @test z isa Array{T, 3}
    @test size(z) == (2, 3, 4)
    @test iszero(z)

    o = ones_map(T, cod, dom)
    @test o isa Array{T, 3}
    @test size(o) == (2, 3, 4)
    @test all(isone, o)
    @test ones_map(cod, dom) isa Array{Float64, 3}   # eltype defaults to Float64

    fl = fill_map(T(3), cod, dom)
    @test fl isa Array{T, 3}
    @test size(fl) == (2, 3, 4)
    @test all(==(T(3)), fl)

    for f in (randn_map, rand_map)
        # Fully specified.
        a = f(default_rng(), T, cod, dom)
        @test a isa Array{T, 3}
        @test size(a) == (2, 3, 4)
        # Element type defaults to `Float64`.
        b = f(cod, dom)
        @test b isa Array{Float64, 3}
        @test size(b) == (2, 3, 4)
    end

    # An empty domain (all-codomain map) is how a plain tensor is constructed.
    zc = zeros_map(T, cod, ())
    @test size(zc) == (2, 3)
end
