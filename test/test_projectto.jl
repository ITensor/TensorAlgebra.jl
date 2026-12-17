using Adapt: adapt
using TensorAlgebra: TensorAlgebra, hasbipartition, isprojected, ndims_codomain,
    ndims_domain, project, project!, project_aux, projectto!, tryproject, tryproject_aux,
    unchecked_project, unchecked_project_aux, unproject
using Test: @test, @test_throws, @testset

include("setup.jl")

# Projection doesn't branch on the element type, so one real and one complex type suffice.
const elts = (Float32, ComplexF64)

# A dense projection is exact, so it cannot itself trip the `isprojected` check. To
# exercise the checked verbs generically we wrap the source in a custom array type whose
# `projectto!` method rounds to one decimal place, discarding information.
struct Rounded{T, A <: AbstractArray{T}} <: AbstractArray{T, 2}
    data::A
end
Base.size(r::Rounded) = size(r.data)
Base.getindex(r::Rounded, I...) = r.data[I...]
# Forward allocation and reshaping to the parent so the fixture works with GPU parents.
Base.similar(r::Rounded, ::Type{T}, dims::Dims) where {T} = similar(r.data, T, dims)
Base.reshape(r::Rounded, dims::Dims) = reshape(r.data, dims)
function TensorAlgebra.projectto!(dest::AbstractArray, src::Rounded)
    # Keyword arguments in a broadcast don't compile as a GPU kernel on Julia 1.10.
    dest .= round.(src.data .* 10) ./ 10
    return dest
end

@testset "projectto!/project (arraytype=$arrayt, eltype=$T)" for arrayt in arraytypes,
        T in elts

    dev = adapt(arrayt)
    src = dev(randn(T, 2, 3))

    # `projectto!` is the in-place fill primitive and defaults to `copyto!`.
    dest = similar(src)
    @test projectto!(dest, src) === dest
    @test dest == src

    # `project!` is its checked sibling (as `copy!` is to `copyto!`).
    dest1 = similar(src)
    @test project!(dest1, src) === dest1
    @test dest1 == src

    # `project` projects into a `(cod..., conj.(dom)...)`-shaped destination (allocated by
    # `allocate_project`, filled by `projectto!`) and verifies via `isprojected` that
    # nothing was discarded. A dense projection is exact, so it always accepts here; the
    # symmetry-rejection cases are exercised on the GradedArrays and TensorKit backends.
    raw = dev(randn(T, 2, 3, 2, 3))
    cod = (Base.OneTo(2), Base.OneTo(3))
    dom = (Base.OneTo(2), Base.OneTo(3))
    M = project(raw, cod, dom)
    @test eltype(M) === T
    @test size(M) == (2, 3, 2, 3)
    @test M == raw

    # `unchecked_project` is the same projection without the check.
    @test unchecked_project(raw, cod, dom) == raw

    # the two-argument forms take a flat list of axes (empty domain)
    flat = dev(randn(T, 2, 3))
    Mflat = project(flat, (Base.OneTo(2), Base.OneTo(3)))
    @test eltype(Mflat) === T
    @test size(Mflat) == (2, 3)
    @test Mflat == flat
    @test unchecked_project(flat, (Base.OneTo(2), Base.OneTo(3))) == flat

    # A lossy `projectto!` (the `Rounded` fixture) flips the outcome of each verb:
    # `unchecked_project` silently returns the truncated result, `isprojected` reports
    # the discard, `project` throws, and `tryproject` gives `nothing`.
    if T <: Real
        rough = Rounded(dev(randn(T, 2, 3)))
        lossy = unchecked_project(rough, (Base.OneTo(2), Base.OneTo(3)))
        @test lossy == round.(rough.data .* 10) ./ 10
        @test !isprojected(lossy, rough; atol = 0, rtol = 0)
        @test_throws InexactError project(
            rough, (Base.OneTo(2), Base.OneTo(3)); atol = 0, rtol = 0
        )
        @test isnothing(
            tryproject(rough, (Base.OneTo(2), Base.OneTo(3)); atol = 0, rtol = 0)
        )
        @test_throws InexactError project!(similar(rough.data), rough; atol = 0, rtol = 0)
    end
end

@testset "tryproject (arraytype=$arrayt, eltype=$T)" for arrayt in arraytypes, T in elts
    dev = adapt(arrayt)
    # `tryproject` is the nullable sibling of `project`: same projection and check, but
    # `nothing` instead of an `InexactError` when weight is discarded. A dense projection
    # is exact, so it always succeeds here; the failure cases are exercised on symmetric
    # backends (see the GradedArrays and TensorKit tests) and via the `Rounded` fixture.
    raw = dev(randn(T, 2, 3))
    t = tryproject(raw, (Base.OneTo(2), Base.OneTo(3)))
    @test t == raw
    @test tryproject(raw, (Base.OneTo(2),), (Base.OneTo(3),)) == raw
end

@testset "the codomain/domain accessors on an array (arraytype=$arrayt)" for arrayt in
    arraytypes

    a = adapt(arrayt)(randn(2, 3, 4))
    @test ndims_codomain(a) == 3
    @test ndims_domain(a) == 0
    # An array is all-codomain by fallback, not because it stores that split.
    @test !hasbipartition(a)
end

@testset "unproject (dense default) (arraytype=$arrayt, eltype=$T)" for arrayt in
        arraytypes,
        T in elts

    dev = adapt(arrayt)
    raw = dev(randn(T, 2, 3, 2, 3))
    cod = (Base.OneTo(2), Base.OneTo(3))
    dom = (Base.OneTo(2), Base.OneTo(3))
    M = project(raw, cod, dom)
    # The split is irrelevant for a dense array.
    for K in (2, 0)
        a = unproject(M, Val(K))
        @test Array(a) == Array(raw)
        # `unproject` always returns an `Array`, so it moves a device array to the host.
        @test a isa arrayt broken = arrayt !== Array
    end
    @test isprojected(M, raw, Val(2))
end

@testset "project pads trailing length-1 axes (arraytype=$arrayt, eltype=$T)" for arrayt in
        arraytypes,
        T in elts

    dev = adapt(arrayt)
    # A caller may pass the dense data over the non-trivial axes and let `project`
    # supply the length-1 axes a split introduces (e.g. an auxiliary flux-canceling
    # leg on a symmetric state); `size(raw, d)` is 1 past `ndims(raw)`, matching
    # `raw[.., 1:1]` slicing.
    flat = dev(randn(T, 2, 3))

    # a trailing length-1 axis absent from `raw`'s rank
    M = project(flat, (Base.OneTo(2), Base.OneTo(3), Base.OneTo(1)))
    @test size(M) == (2, 3, 1)
    @test vec(M) == vec(flat)

    # the length-1 axis may sit in the domain half of an explicit split
    Msplit = project(flat, (Base.OneTo(2), Base.OneTo(3)), (Base.OneTo(1),))
    @test size(Msplit) == (2, 3, 1)
    @test vec(Msplit) == vec(flat)
end

@testset "project rejects a surplus axis; project_aux derives one (arraytype=$arrayt, eltype=$T)" for arrayt in
        arraytypes,
        T in elts

    dev = adapt(arrayt)
    # `project` projects into exactly the given axes: a surplus axis is an error, not a silent
    # auxiliary leg. `project_aux` is the deriving entry point that appends that leg (e.g. a
    # flux-canceling leg a codomain/domain split introduces on a symmetric state/operator). On a
    # dense backend the aux space is taken from `raw`, and the result keeps the axis rather than
    # reshaping it away, so its rank matches `raw`'s (matching the symmetric backends).
    raw = dev(randn(T, 2, 3, 1))
    @test_throws ArgumentError project(raw, (Base.OneTo(2), Base.OneTo(3)))
    @test_throws ArgumentError project(raw, (Base.OneTo(2),), (Base.OneTo(3),))

    # all-codomain (state) form
    M = project_aux(raw, (Base.OneTo(2), Base.OneTo(3)))
    @test size(M) == (2, 3, 1)
    @test M == raw

    # explicit split: the aux lands past the codomain/domain axes given
    Msplit = project_aux(raw, (Base.OneTo(2),), (Base.OneTo(3),))
    @test size(Msplit) == (2, 3, 1)
    @test Msplit == raw

    # a physical-rank input is reshaped up to a length-1 aux
    flat = dev(randn(T, 2, 3))
    Mflat = project_aux(flat, (Base.OneTo(2),), (Base.OneTo(3),))
    @test size(Mflat) == (2, 3, 1)
    @test vec(Mflat) == vec(flat)

    # more than one surplus axis is rejected by both
    @test_throws ArgumentError project(
        dev(randn(T, 2, 3, 1, 1)),
        (Base.OneTo(2), Base.OneTo(3))
    )
    @test_throws ArgumentError project_aux(
        dev(randn(T, 2, 3, 1, 1)),
        (Base.OneTo(2), Base.OneTo(3))
    )
end
