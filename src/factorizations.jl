using LinearAlgebra: LinearAlgebra, Diagonal
using MatrixAlgebraKit: MatrixAlgebraKit

# The new bond axis is the last axis of a codomain factor and the first axis of a domain factor.
# It is un-dualized with `conj` when it lands on the domain side, the `unmatricize` convention.

# `unmatricize_factors(f, F, axes_codomain, axes_domain; alg, allocator)` unfolds the
# matrix-level factors `F` of `f` onto the split axes (in the `unmatricize` convention, domain axes
# un-dualized).
#
# The matrix-level factorizations overwrite their input, so they are given an owned matricization.
# It is released back to the allocator right after the factorization, which is safe since
# MatrixAlgebraKit allocates fresh outputs for all of these except `project_hermitian!`.
for f in (
        :qr_compact, :qr_full, :lq_compact, :lq_full,
        :left_polar, :right_polar, :left_orth, :right_orth,
        :svd_compact, :svd_full, :svd_trunc, :svd_vals,
        :eigh_full, :eig_full, :eigh_trunc, :eig_trunc, :eigh_vals, :eig_vals,
        :left_null, :right_null, :project_hermitian,
    )
    @eval begin
        function $f(
                A, perm_codomain, perm_domain;
                permute_alg = DefaultPermuteAlgorithm(), allocator = DefaultAllocator(),
                kwargs...
            )
            ndims(A) == length(perm_codomain) + length(perm_domain) ||
                throw(ArgumentError("Invalid bipermutation"))
            # `project_hermitian!` writes its result into its input, so that input copy is a
            # result rather than a temporary, and there is nothing to release.
            input_allocator =
                $(f === :project_hermitian ? :allocator : :(temporary(allocator)))
            temporaries = $(f === :project_hermitian ? :(DefaultAllocator()) : :allocator)
            checkpoint = allocator_checkpoint!(temporaries)
            A_mat =
            if isoutputview(matricizeconj, false, A, perm_codomain, perm_domain) &&
                    !isallocatorcopy(A)
                MatrixAlgebraKit.copy_input(
                    MatrixAlgebraKit.$f,
                    matricizeconjview(false, A, perm_codomain, perm_domain)
                )
            else
                A_gather = matricizeconjcopy(
                    false, A, perm_codomain, perm_domain; alg = permute_alg,
                    allocator = input_allocator
                )
                if eltype(A_gather) === float(eltype(A_gather))
                    A_gather
                else
                    MatrixAlgebraKit.copy_input(MatrixAlgebraKit.$f, A_gather)
                end
            end
            F = MatrixAlgebraKit.$(Symbol(f, :!))(A_mat; kwargs...)
            allocator_reset!(temporaries, checkpoint)
            axes_codomain, axes_domain = bipartition_axes(
                map(i -> axes(A, i), (perm_codomain..., perm_domain...)),
                Val(length(perm_codomain))
            )
            return unmatricize_factors(
                $f, F, axes_codomain, axes_domain; alg = permute_alg, allocator
            )
        end
    end
end

# Whether the factorizations copy `A` into the allocator when its matricization is a view. A
# diagonal matrix is copied by MatrixAlgebraKit instead, since a copy into the allocator would
# make it dense and MatrixAlgebraKit's diagonal algorithms return factors that share memory with
# their input.
isallocatorcopy(A) = true
isallocatorcopy(A::Diagonal) = false

# These never mutate their input, so they can use a matricization that shares memory with `A`.
for f in (
        :sqrth_safe, :invsqrth_safe, :sqrth_invsqrth_safe,
    )
    @eval begin
        function $f(
                A, perm_codomain, perm_domain;
                permute_alg = DefaultPermuteAlgorithm(), allocator = DefaultAllocator(),
                kwargs...
            )
            checkpoint = allocator_checkpoint!(allocator)
            A_mat = matricize(
                A, perm_codomain, perm_domain; alg = permute_alg,
                allocator = temporary(allocator)
            )
            F = MatrixAlgebra.$f(A_mat; kwargs...)
            allocator_reset!(allocator, checkpoint)
            axes_codomain, axes_domain = bipartition_axes(
                map(i -> axes(A, i), (perm_codomain..., perm_domain...)),
                Val(length(perm_codomain))
            )
            return unmatricize_factors(
                $f, F, axes_codomain, axes_domain; alg = permute_alg, allocator
            )
        end
    end
end

for f in (
        :qr_compact, :qr_full, :lq_compact, :lq_full,
        :left_polar, :right_polar, :left_orth, :right_orth,
        :svd_compact, :svd_full, :svd_trunc, :svd_vals,
        :eigh_full, :eig_full, :eigh_trunc, :eig_trunc, :eigh_vals, :eig_vals,
        :left_null, :right_null,
        :sqrth_safe, :invsqrth_safe, :sqrth_invsqrth_safe, :project_hermitian,
    )
    @eval begin
        function $f(A, ndims_codomain::Val; kwargs...)
            return $f(A, identitybiperm(ndims_codomain, Val(ndims(A)))...; kwargs...)
        end
        function $f(A, labels_A, labels_codomain, labels_domain; kwargs...)
            perm_codomain, perm_domain =
                biperm(Tuple.((labels_A, labels_codomain, labels_domain))...)
            return $f(A, perm_codomain, perm_domain; kwargs...)
        end
    end
end

# Two-output factorizations: the first factor `X` has the codomain axes plus a trailing
# rank axis, the second factor `Y` has a leading rank axis plus the domain axes.
for f in (
        :qr_compact, :qr_full, :lq_compact, :lq_full,
        :left_polar, :right_polar, :left_orth, :right_orth,
    )
    @eval begin
        function unmatricize_factors(::typeof($f), F, axes_codomain, axes_domain; kwargs...)
            X, Y = F
            return unmatricize(X, axes_codomain, (conj(axes(X, ndims(X))),); kwargs...),
                unmatricize(Y, (axes(Y, 1),), axes_domain; kwargs...)
        end
    end
end

"""
    TensorAlgebra.tr(A, labels_A, labels_codomain, labels_domain)
    TensorAlgebra.tr(A, perm_codomain, perm_domain)
    TensorAlgebra.tr(A, ndims_codomain::Val)

Trace of a generic N-dimensional array `A` interpreted as a linear map from its domain to its
codomain dimensions. The partition is specified via labels, a bi-permutation, or directly as
the codomain rank.

This is a separate function from `LinearAlgebra.tr`, taking a codomain/domain partition rather
than a bare matrix.

# Examples

```jldoctest
julia> import TensorAlgebra

julia> A = randn(2, 2, 2, 2);

julia> TensorAlgebra.tr(A, (:i, :j, :k, :l), (:i, :k), (:j, :l)) ≈
       sum(A[i, i, k, k] for i in 1:2, k in 1:2)
true
```
"""
function tr(A, ndims_codomain::Val)
    return tr(A, identitybiperm(ndims_codomain, Val(ndims(A)))...)
end
function tr(A, perm_codomain, perm_domain)
    return LinearAlgebra.tr(matricize(A, perm_codomain, perm_domain))
end
function tr(A, labels_A, labels_codomain, labels_domain)
    perm_codomain, perm_domain =
        biperm(Tuple.((labels_A, labels_codomain, labels_domain))...)
    return tr(A, perm_codomain, perm_domain)
end

"""
    qr_compact(A, labels_A, labels_codomain, labels_domain; kwargs...) -> Q, R
    qr_compact(A, perm_codomain, perm_domain; kwargs...) -> Q, R
    qr_compact(A, ndims_codomain::Val; kwargs...) -> Q, R

Compute the compact QR decomposition of a generic N-dimensional array, by interpreting it
as a linear map from the domain to the codomain dimensions, where `R` is square. The
partition is specified either via labels or directly through a bi-permutation.

## Keyword arguments

  - `positive::Bool=false`: specify if the diagonal of `R` should be positive, leading to a unique decomposition.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.qr_compact!`.
"""
qr_compact

"""
    qr_full(A, labels_A, labels_codomain, labels_domain; kwargs...) -> Q, R
    qr_full(A, perm_codomain, perm_domain; kwargs...) -> Q, R
    qr_full(A, ndims_codomain::Val; kwargs...) -> Q, R

Compute the full QR decomposition of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions, where `Q` is unitary. The
partition is specified either via labels or directly through a bi-permutation.

## Keyword arguments

  - `positive::Bool=false`: specify if the diagonal of `R` should be positive, leading to a unique decomposition.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.qr_full!`.
"""
qr_full

"""
    lq_compact(A, labels_A, labels_codomain, labels_domain; kwargs...) -> L, Q
    lq_compact(A, perm_codomain, perm_domain; kwargs...) -> L, Q
    lq_compact(A, ndims_codomain::Val; kwargs...) -> L, Q

Compute the compact LQ decomposition of a generic N-dimensional array, by interpreting it
as a linear map from the domain to the codomain dimensions, where `L` is square. The
partition is specified either via labels or directly through a bi-permutation.

## Keyword arguments

  - `positive::Bool=false`: specify if the diagonal of `L` should be positive, leading to a unique decomposition.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.lq_compact!`.
"""
lq_compact

"""
    lq_full(A, labels_A, labels_codomain, labels_domain; kwargs...) -> L, Q
    lq_full(A, perm_codomain, perm_domain; kwargs...) -> L, Q
    lq_full(A, ndims_codomain::Val; kwargs...) -> L, Q

Compute the full LQ decomposition of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions, where `Q` is unitary. The
partition is specified either via labels or directly through a bi-permutation.

## Keyword arguments

  - `positive::Bool=false`: specify if the diagonal of `L` should be positive, leading to a unique decomposition.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.lq_full!`.
"""
lq_full

"""
    left_polar(A, labels_A, labels_codomain, labels_domain; kwargs...) -> W, P
    left_polar(A, perm_codomain, perm_domain; kwargs...) -> W, P
    left_polar(A, ndims_codomain::Val; kwargs...) -> W, P

Compute the left polar decomposition of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions. These can be specified either via
their labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.left_polar!`.
"""
left_polar

"""
    right_polar(A, labels_A, labels_codomain, labels_domain; kwargs...) -> P, W
    right_polar(A, perm_codomain, perm_domain; kwargs...) -> P, W
    right_polar(A, ndims_codomain::Val; kwargs...) -> P, W

Compute the right polar decomposition of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions. These can be specified either via
their labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.right_polar!`.
"""
right_polar

"""
    left_orth(A, labels_A, labels_codomain, labels_domain; kwargs...) -> V, C
    left_orth(A, perm_codomain, perm_domain; kwargs...) -> V, C
    left_orth(A, ndims_codomain::Val; kwargs...) -> V, C

Compute the left orthogonal decomposition of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions. These can be specified either via
their labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.left_orth!`.
"""
left_orth

"""
    right_orth(A, labels_A, labels_codomain, labels_domain; kwargs...) -> C, V
    right_orth(A, perm_codomain, perm_domain; kwargs...) -> C, V
    right_orth(A, ndims_codomain::Val; kwargs...) -> C, V

Compute the right orthogonal decomposition of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions. These can be specified either via
their labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.right_orth!`.
"""
right_orth

# Three-output SVD: `U` carries the codomain axes plus a trailing rank axis, `S` is the
# rank × rank spectrum, and `Vᴴ` carries a leading rank axis plus the domain axes.
for f in (:svd_compact, :svd_full)
    @eval begin
        function unmatricize_factors(::typeof($f), F, axes_codomain, axes_domain; kwargs...)
            U, S, Vᴴ = F
            return unmatricize(U, axes_codomain, (conj(axes(U, ndims(U))),); kwargs...),
                S,
                unmatricize(Vᴴ, (axes(Vᴴ, 1),), axes_domain; kwargs...)
        end
    end
end

# Like the three-output SVD, plus the truncation error `ϵ`.
function unmatricize_factors(::typeof(svd_trunc), F, axes_codomain, axes_domain; kwargs...)
    U, S, Vᴴ, ϵ = F
    return unmatricize(U, axes_codomain, (conj(axes(U, ndims(U))),); kwargs...),
        S,
        unmatricize(Vᴴ, (axes(Vᴴ, 1),), axes_domain; kwargs...),
        ϵ
end

# Eigendecomposition: `D` is the rank × rank spectrum, returned bare, and `V` carries the codomain
# axes plus a trailing rank axis.
for f in (:eigh_full, :eig_full, :eigh_trunc, :eig_trunc)
    @eval begin
        function unmatricize_factors(::typeof($f), F, axes_codomain, axes_domain; kwargs...)
            D, V = F
            return D, unmatricize(V, axes_codomain, (conj(axes(V, ndims(V))),); kwargs...)
        end
    end
end

# Spectrum-only factorizations returning a vector of singular values / eigenvalues:
# nothing to unfold.
for f in (:svd_vals, :eigh_vals, :eig_vals)
    @eval begin
        function unmatricize_factors(::typeof($f), F, axes_codomain, axes_domain; kwargs...)
            return F
        end
    end
end

"""
    svd_compact(A, labels_A, labels_codomain, labels_domain; kwargs...) -> U, S, Vᴴ
    svd_compact(A, perm_codomain, perm_domain; kwargs...) -> U, S, Vᴴ
    svd_compact(A, ndims_codomain::Val; kwargs...) -> U, S, Vᴴ

Compute the compact (thin) SVD of a generic N-dimensional array, by interpreting it as a
linear map from the domain to the codomain dimensions, where `U` and `Vᴴ` are isometric.
The partition is specified either via labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.svd_compact!`.
"""
svd_compact

"""
    svd_full(A, labels_A, labels_codomain, labels_domain; kwargs...) -> U, S, Vᴴ
    svd_full(A, perm_codomain, perm_domain; kwargs...) -> U, S, Vᴴ
    svd_full(A, ndims_codomain::Val; kwargs...) -> U, S, Vᴴ

Compute the full (thick) SVD of a generic N-dimensional array, by interpreting it as a
linear map from the domain to the codomain dimensions, where `U` and `Vᴴ` are unitary.
The partition is specified either via labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.svd_full!`.
"""
svd_full

"""
    svd_trunc(A, labels_A, labels_codomain, labels_domain; trunc, kwargs...) -> U, S, Vᴴ, ϵ
    svd_trunc(A, perm_codomain, perm_domain; trunc, kwargs...) -> U, S, Vᴴ, ϵ
    svd_trunc(A, ndims_codomain::Val; trunc, kwargs...) -> U, S, Vᴴ, ϵ

Compute the truncated SVD of a generic N-dimensional array, by interpreting it as a linear
map from the domain to the codomain dimensions. The partition is specified either via
labels or directly through a bi-permutation. In addition to the factors, returns the
truncation error `ϵ`, the 2-norm of the discarded singular values.

## Keyword arguments

  - `trunc`: truncation strategy, passed on to `MatrixAlgebraKit.svd_trunc`.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

# Examples

```jldoctest
julia> using TensorAlgebra: svd_trunc, contractalign

julia> A = randn(4, 4);

julia> U, S, Vᴴ, ϵ = svd_trunc(A, (:i, :j), (:i,), (:j,));

julia> SV = contractalign((:u, :j), S, (:u, :v), Vᴴ, (:v, :j));

julia> contractalign((:i, :j), U, (:i, :u), SV, (:u, :j)) ≈ A
true

julia> isapprox(ϵ, 0; atol = 1e-10)
true
```

See also `MatrixAlgebraKit.svd_trunc!`.
"""
svd_trunc

"""
    svd_vals(A, labels_A, labels_codomain, labels_domain) -> S
    svd_vals(A, perm_codomain, perm_domain) -> S
    svd_vals(A, ndims_codomain::Val) -> S

Compute the singular values of a generic N-dimensional array, by interpreting it as a
linear map from the domain to the codomain dimensions. The partition is specified either
via labels or directly through a bi-permutation. The output is a vector of singular values.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.svd_vals!`.
"""
svd_vals

"""
    eigh_full(A, labels_A, labels_codomain, labels_domain; kwargs...) -> D, V
    eigh_full(A, perm_codomain, perm_domain; kwargs...) -> D, V
    eigh_full(A, ndims_codomain::Val; kwargs...) -> D, V

Compute the eigenvalue decomposition of a generic N-dimensional array interpreted as a
Hermitian linear map from the domain to the codomain dimensions. The partition is specified
either via labels or directly through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.eigh_full!`.
"""
eigh_full

"""
    eig_full(A, labels_A, labels_codomain, labels_domain; kwargs...) -> D, V
    eig_full(A, perm_codomain, perm_domain; kwargs...) -> D, V
    eig_full(A, ndims_codomain::Val; kwargs...) -> D, V

Compute the eigenvalue decomposition of a generic N-dimensional array interpreted as a
general (non-Hermitian) linear map from the domain to the codomain dimensions. The output
`eltype` is always `<:Complex`. The partition is specified either via labels or directly
through a bi-permutation.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.eig_full!`.
"""
eig_full

"""
    eigh_trunc(A, labels_A, labels_codomain, labels_domain; trunc, kwargs...) -> D, V
    eigh_trunc(A, perm_codomain, perm_domain; trunc, kwargs...) -> D, V
    eigh_trunc(A, ndims_codomain::Val; trunc, kwargs...) -> D, V

Truncated Hermitian eigenvalue decomposition, like [`eigh_full`](@ref) but keeping only the
eigenvalues selected by the `trunc` strategy.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.eigh_trunc!`.
"""
eigh_trunc

"""
    eig_trunc(A, labels_A, labels_codomain, labels_domain; trunc, kwargs...) -> D, V
    eig_trunc(A, perm_codomain, perm_domain; trunc, kwargs...) -> D, V
    eig_trunc(A, ndims_codomain::Val; trunc, kwargs...) -> D, V

Truncated general eigenvalue decomposition, like [`eig_full`](@ref) but keeping only the
eigenvalues selected by the `trunc` strategy.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.eig_trunc!`.
"""
eig_trunc

"""
    eigh_vals(A, labels_A, labels_codomain, labels_domain; kwargs...) -> D
    eigh_vals(A, perm_codomain, perm_domain; kwargs...) -> D
    eigh_vals(A, ndims_codomain::Val; kwargs...) -> D

Compute the eigenvalues of a generic N-dimensional array interpreted as a Hermitian linear
map from the domain to the codomain dimensions. The output is a vector of eigenvalues.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.eigh_vals!`.
"""
eigh_vals

"""
    eig_vals(A, labels_A, labels_codomain, labels_domain; kwargs...) -> D
    eig_vals(A, perm_codomain, perm_domain; kwargs...) -> D
    eig_vals(A, ndims_codomain::Val; kwargs...) -> D

Compute the eigenvalues of a generic N-dimensional array interpreted as a general
(non-Hermitian) linear map from the domain to the codomain dimensions. The output is a
vector of eigenvalues with `<:Complex` `eltype`.

## Keyword arguments

  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.eig_vals!`.
"""
eig_vals

"""
    left_null(A, labels_A, labels_codomain, labels_domain; kwargs...) -> N
    left_null(A, perm_codomain, perm_domain; kwargs...) -> N
    left_null(A, ndims_codomain::Val; kwargs...) -> N

Compute the left nullspace of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions. These can be specified either via
their labels or directly through a bi-permutation.
The output satisfies `N' * A ≈ 0` and `N' * N ≈ I`.

## Keyword arguments

  - `atol::Real=0`: absolute tolerance for the nullspace computation.
  - `rtol::Real=0`: relative tolerance for the nullspace computation.
  - `kind::Symbol`: specify the kind of decomposition used to compute the nullspace.
    The options are `:qr`, `:qrpos` and `:svd`. The former two require `0 == atol == rtol`.
    The default is `:qrpos` if `atol == rtol == 0`, and `:svd` otherwise.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
"""
left_null

function left_null!!(A, ndims_codomain::Val; kwargs...)
    A_mat = matricize(A, identitybiperm(ndims_codomain, Val(ndims(A)))...)
    N = MatrixAlgebraKit.left_null!(A_mat; kwargs...)
    axes_codomain = first(bipartition(axes(A), ndims_codomain))
    return unmatricize(N, axes_codomain, (conj(axes(N, ndims(N))),))
end

function unmatricize_factors(::typeof(left_null), N, axes_codomain, axes_domain; kwargs...)
    return unmatricize(N, axes_codomain, (conj(axes(N, ndims(N))),); kwargs...)
end

"""
    right_null(A, labels_A, labels_codomain, labels_domain; kwargs...) -> Nᴴ
    right_null(A, perm_codomain, perm_domain; kwargs...) -> Nᴴ
    right_null(A, ndims_codomain::Val; kwargs...) -> Nᴴ

Compute the right nullspace of a generic N-dimensional array, by interpreting it as
a linear map from the domain to the codomain dimensions. These can be specified either via
their labels or directly through a bi-permutation.
The output satisfies `A * Nᴴ' ≈ 0` and `Nᴴ * Nᴴ' ≈ I`.

## Keyword arguments

  - `atol::Real=0`: absolute tolerance for the nullspace computation.
  - `rtol::Real=0`: relative tolerance for the nullspace computation.
  - `kind::Symbol`: specify the kind of decomposition used to compute the nullspace.
    The options are `:lq`, `:lqpos` and `:svd`. The former two require `0 == atol == rtol`.
    The default is `:lqpos` if `atol == rtol == 0`, and `:svd` otherwise.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).
"""
right_null

function right_null!!(A, ndims_codomain::Val; kwargs...)
    A_mat = matricize(A, identitybiperm(ndims_codomain, Val(ndims(A)))...)
    Nᴴ = MatrixAlgebraKit.right_null!(A_mat; kwargs...)
    _, axes_domain = bipartition_axes(axes(A), ndims_codomain)
    return unmatricize(Nᴴ, (axes(Nᴴ, 1),), axes_domain)
end

function unmatricize_factors(
        ::typeof(right_null),
        Nᴴ,
        axes_codomain,
        axes_domain;
        kwargs...
    )
    return unmatricize(Nᴴ, (axes(Nᴴ, 1),), axes_domain; kwargs...)
end

"""
    sqrth_safe(A, labels_A, labels_codomain, labels_domain; kwargs...) -> P
    sqrth_safe(A, perm_codomain, perm_domain; kwargs...) -> P
    sqrth_safe(A, ndims_codomain::Val; kwargs...) -> P

Square root of a generic N-dimensional array, interpreting it as a
Hermitian positive semi-definite linear map from the domain to the
codomain dimensions. The result carries the same codomain and domain axes
as `A`. Eigenvalues below tolerance are clamped to zero. The input must be
Hermitian: project with `project_hermitian` first if it is Hermitian only
up to numerical noise.

## Keyword arguments

  - `alg`: forwarded to `MatrixAlgebraKit.eigh_full`.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).

$(MatrixAlgebra._clamp_kwargs_doc("A"))

See also [`invsqrth_safe`](@ref), [`sqrth_invsqrth_safe`](@ref), and
[`MatrixAlgebra.sqrth_safe`](@ref).
"""
sqrth_safe

"""
    invsqrth_safe(A, labels_A, labels_codomain, labels_domain; kwargs...) -> P
    invsqrth_safe(A, perm_codomain, perm_domain; kwargs...) -> P
    invsqrth_safe(A, ndims_codomain::Val; kwargs...) -> P

Pseudo-inverse square root of a generic N-dimensional array, interpreting
it as a Hermitian positive semi-definite linear map from the domain to the
codomain dimensions. The result carries the same codomain and domain axes
as `A`. Eigenvalues below tolerance are clamped to zero (Moore-Penrose
convention). The input must be Hermitian: project with `project_hermitian`
first if it is Hermitian only up to numerical noise.

## Keyword arguments

  - `alg`: forwarded to `MatrixAlgebraKit.eigh_full`.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).

$(MatrixAlgebra._clamp_kwargs_doc("A"))

See also [`sqrth_safe`](@ref), [`sqrth_invsqrth_safe`](@ref), and
[`MatrixAlgebra.invsqrth_safe`](@ref).
"""
invsqrth_safe

for f in (:sqrth_safe, :invsqrth_safe)
    @eval begin
        function unmatricize_factors(
                ::typeof($f),
                P_mat,
                axes_codomain,
                axes_domain;
                kwargs...
            )
            return unmatricize(P_mat, axes_codomain, axes_domain; kwargs...)
        end
    end
end

"""
    project_hermitian(A, labels_A, labels_codomain, labels_domain; kwargs...) -> H
    project_hermitian(A, perm_codomain, perm_domain; kwargs...) -> H
    project_hermitian(A, ndims_codomain::Val; kwargs...) -> H

Hermitian part `(M + M') / 2` of a generic N-dimensional array, interpreting
it as a linear map `M` from the domain to the codomain dimensions. The result
carries the same codomain and domain axes as `A`.

## Keyword arguments

  - `permute_alg`: the [`PermuteAlgorithm`](@ref) used to matricize `A`. An `allocator` is
    accepted but not used, since the matricized copy of `A` is the result.
  - Other keywords are passed on directly to MatrixAlgebraKit.

See also `MatrixAlgebraKit.project_hermitian`.
"""
project_hermitian

function unmatricize_factors(
        ::typeof(project_hermitian),
        H_mat,
        axes_codomain,
        axes_domain;
        kwargs...
    )
    return unmatricize(H_mat, axes_codomain, axes_domain; kwargs...)
end

"""
    sqrth_invsqrth_safe(A, labels_A, labels_codomain, labels_domain; kwargs...) -> P, Pinv
    sqrth_invsqrth_safe(A, perm_codomain, perm_domain; kwargs...) -> P, Pinv
    sqrth_invsqrth_safe(A, ndims_codomain::Val; kwargs...) -> P, Pinv

Square root and pseudo-inverse square root of a generic N-dimensional
array (see [`sqrth_safe`](@ref) and [`invsqrth_safe`](@ref)), from a
single eigendecomposition. Both results carry the same codomain and
domain axes as `A`.

## Keyword arguments

  - `alg`: forwarded to `MatrixAlgebraKit.eigh_full`.
  - `permute_alg`, `allocator`: the [`PermuteAlgorithm`](@ref) and the allocator used to
    matricize `A`. The results come from
    [`TensorAlgebra.output_allocator(allocator)`](@ref TensorAlgebra.output_allocator).

$(MatrixAlgebra._clamp_kwargs_doc("A"))

See also [`MatrixAlgebra.sqrth_invsqrth_safe`](@ref).
"""
sqrth_invsqrth_safe

function unmatricize_factors(
        ::typeof(sqrth_invsqrth_safe),
        F,
        axes_codomain,
        axes_domain;
        kwargs...
    )
    P_mat, Pinv_mat = F
    return unmatricize(P_mat, axes_codomain, axes_domain; kwargs...),
        unmatricize(Pinv_mat, axes_codomain, axes_domain; kwargs...)
end

"""
    TensorAlgebra.one(A, labels_A, labels_codomain, labels_domain) -> Id
    TensorAlgebra.one(A, perm_codomain, perm_domain) -> Id
    TensorAlgebra.one(A, ndims_codomain::Val) -> Id

Construct the identity operator tensor whose shape mirrors `A`, interpreted as a
linear map from the domain to the codomain dimensions. The codomain and domain
partition is specified either via labels or directly through a bi-permutation,
and the fused codomain and domain sizes must match. `A` is treated as a shape
prototype and is not mutated.

This is a separate function from `Base.one`, so qualify it as `TensorAlgebra.one(A, ...)`.

See also [`MatrixAlgebra.one!`](@ref).

# Examples

```jldoctest
julia> using LinearAlgebra: I

julia> using TensorAlgebra: TensorAlgebra, matricize

julia> A = randn(2, 3, 2, 3);

julia> Id = TensorAlgebra.one(A, (:a, :b, :c, :d), (:a, :b), (:c, :d));

julia> matricize(Id, (1, 2), (3, 4)) ≈ I
true
```
"""
function one end

# Write the identity into `A`.
function one!(A, ndims_codomain::Val)
    perm_codomain, perm_domain = identitybiperm(ndims_codomain, Val(ndims(A)))
    if isoutputview(matricizeconj, false, A, perm_codomain, perm_domain)
        MatrixAlgebra.one!(matricizeconjview(false, A, perm_codomain, perm_domain))
        return A
    end
    A_mat = matricizeconjcopy(false, A, perm_codomain, perm_domain)
    MatrixAlgebra.one!(A_mat)
    return unmatricize!(A, A_mat, ndims_codomain)
end

# Fills a permuted copy so the result keeps the structure `bipermutedims` gives it, for example
# the identity of a `Diagonal` stays a `Diagonal`.
function one(A, perm_codomain, perm_domain)
    A_perm = bipermutedims(A, perm_codomain, perm_domain)
    return one!(A_perm, Val(length(perm_codomain)))
end
function one(A, ndims_codomain::Val)
    return one(A, identitybiperm(ndims_codomain, Val(ndims(A)))...)
end
function one(A, labels_A, labels_codomain, labels_domain)
    perm_codomain, perm_domain =
        biperm(Tuple.((labels_A, labels_codomain, labels_domain))...)
    return one(A, perm_codomain, perm_domain)
end
