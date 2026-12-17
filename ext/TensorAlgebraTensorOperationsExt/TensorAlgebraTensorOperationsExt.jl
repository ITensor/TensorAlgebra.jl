module TensorAlgebraTensorOperationsExt

using TensorAlgebra: TensorAlgebra as TA, TensorOperationsContract
using TensorOperations: TensorOperations as TO

# `TensorOperationsContract` stores `nothing` to mean "TensorOperations' default"; resolve those
# here, where the defaults can be named.
function backend(algorithm::TensorOperationsContract)
    return @something algorithm.backend TO.DefaultBackend()
end

function TA.ContractAlgorithm(backend::TO.AbstractBackend)
    return TensorOperationsContract(; backend)
end
function TA.ContractAlgorithm(backend::TO.AbstractBackend, allocator)
    return TensorOperationsContract(; backend, allocator)
end

# Allocators
# ----------

# TensorOperations' buffer allocator provides the storage of dense temporaries. Its buffer holds
# raw bytes, so only arrays of bits types are served from it.
function TA.similar_map(
        allocator::TO.BufferAllocator, prototype::DenseArray, ::Type{T},
        axes_codomain::Tuple{Vararg{Base.OneTo}}, axes_domain::Tuple{Vararg{Base.OneTo}}
    ) where {T}
    isbitstype(T) || return TA.similar_map(prototype, T, axes_codomain, axes_domain)
    dims = (map(length, axes_codomain)..., map(length, axes_domain)...)
    A = Base.promote_op(similar, typeof(prototype), Type{T}, typeof(dims))
    # `tensoralloc` falls back to a fresh allocation when the buffer's storage can't back `A`,
    # such as a CPU buffer with a GPU prototype, which would ignore the allocator silently.
    isnothing(TO.buffer_arraytype(A, allocator)) && throw(
        ArgumentError(
            "`$(typeof(allocator))` is not supported as an allocator for `$(typeof(prototype))`."
        )
    )
    return TO.tensoralloc(A, dims, Val(true), allocator)
end
function TA.allocator_checkpoint!(allocator::TO.BufferAllocator)
    return TO.allocator_checkpoint!(allocator)
end
function TA.allocator_reset!(allocator::TO.BufferAllocator, checkpoint)
    return TO.allocator_reset!(allocator, checkpoint)
end

# TensorOperations marks its own temporaries, so a `TemporaryAllocator` converts to the allocator
# it wraps. TensorOperations allocates normally with an allocator it doesn't know, which would
# ignore the allocator silently, so unknown allocators are an error.
TA.to_tensoroperations_allocator(::TA.DefaultAllocator) = TO.DefaultAllocator()
function TA.to_tensoroperations_allocator(allocator::TA.TemporaryAllocator)
    return TA.to_tensoroperations_allocator(allocator.allocator)
end
# The GPU allocators are missing from older TensorOperations versions.
for Allocator in (
        :DefaultAllocator, :ManualAllocator, :BufferAllocator, :CUDAAllocator, :AMDAllocator,
    )
    isdefined(TO, Allocator) || continue
    @eval TA.to_tensoroperations_allocator(allocator::TO.$Allocator) = allocator
end
function TA.to_tensoroperations_allocator(allocator)
    return throw(
        ArgumentError(
            "`$(typeof(allocator))` is not supported as a TensorOperations allocator."
        )
    )
end

# Using TensorOperations backends as TensorAlgebra backends
# ---------------------------------------------------------

function tensorcontract!(
        backend, allocator,
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number
    )
    return TO.tensorcontract!(
        a_dest,
        a1, Tuple.((perm1_codomain, perm1_domain)), isconj1,
        a2, Tuple.((perm2_codomain, perm2_domain)), isconj2,
        Tuple.((perm_dest_codomain, perm_dest_domain)),
        α, β, backend, allocator
    )
end

function TA.contractpermopadd!(
        algorithm::TensorOperationsContract,
        a_dest, perm_dest_codomain, perm_dest_domain,
        op1, a1, perm1_codomain, perm1_domain,
        op2, a2, perm2_codomain, perm2_domain,
        α::Number, β::Number; allocator = TA.DefaultAllocator()
    )
    return tensorcontract!(
        backend(algorithm),
        @something(algorithm.allocator, TA.to_tensoroperations_allocator(allocator)),
        a_dest, perm_dest_codomain, perm_dest_domain,
        TA.isopconj(op1), a1, perm1_codomain, perm1_domain,
        TA.isopconj(op2), a2, perm2_codomain, perm2_domain,
        α, β
    )
end

function TA.bipermutedimsconjadd_direct!(
        backend::TO.AbstractBackend,
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number;
        allocator = TA.DefaultAllocator()
    )
    return TO.tensoradd!(
        dest, src, Tuple.((perm_codomain, perm_domain)), isconj, α, β, backend,
        TA.to_tensoroperations_allocator(allocator)
    )
end

# Each TensorOperations backend implements the contraction method it uses. `DefaultBackend` lets
# TensorOperations choose, so it is accepted by both.
for Backend in (:DefaultBackend, :StridedBLAS, :BaseCopy, :BaseView)
    @eval function TA.contractpermconjadd_matricize!(
            backend::TO.$Backend, permute_alg,
            a_dest, perm_dest_codomain, perm_dest_domain,
            isconj1::Bool, a1, perm1_codomain, perm1_domain,
            isconj2::Bool, a2, perm2_codomain, perm2_domain,
            α::Number, β::Number; allocator = TA.DefaultAllocator()
        )
        permute_alg === TA.DefaultAlgorithm() || throw(
            ArgumentError(
                "`permute_alg` can't be set with the backend `$backend`, which permutes itself"
            )
        )
        return tensorcontract!(
            backend, TA.to_tensoroperations_allocator(allocator),
            a_dest, perm_dest_codomain, perm_dest_domain,
            isconj1, a1, perm1_codomain, perm1_domain,
            isconj2, a2, perm2_codomain, perm2_domain,
            α, β
        )
    end
end
for Backend in (:DefaultBackend, :StridedNative, :TBLISBackend, :cuTENSORBackend)
    @eval function TA.contractpermconjadd_direct!(
            backend::TO.$Backend,
            a_dest, perm_dest_codomain, perm_dest_domain,
            isconj1::Bool, a1, perm1_codomain, perm1_domain,
            isconj2::Bool, a2, perm2_codomain, perm2_domain,
            α::Number, β::Number; allocator = TA.DefaultAllocator()
        )
        return tensorcontract!(
            backend, TA.to_tensoroperations_allocator(allocator),
            a_dest, perm_dest_codomain, perm_dest_domain,
            isconj1, a1, perm1_codomain, perm1_domain,
            isconj2, a2, perm2_codomain, perm2_domain,
            α, β
        )
    end
end

# A backend passed without an algorithm selects the method it uses. For `DefaultBackend`, ask
# TensorOperations which backend it would use for these arrays.
for Backend in (:StridedNative, :TBLISBackend, :cuTENSORBackend)
    @eval function TA.default_contract_algorithm(
            backend::TO.$Backend,
            args::Tuple;
            kwargs...
        )
        return TA.DirectContract(; backend, kwargs...)
    end
end
function TA.default_contract_algorithm(::TO.DefaultBackend, args::Tuple; kwargs...)
    backend = TO.select_backend(TO.tensorcontract!, args...)
    backend isa TO.NoBackend &&
        return TA.MatricizeContract(; backend = TO.DefaultBackend(), kwargs...)
    return TA.default_contract_algorithm(backend, args; kwargs...)
end

# Using TensorAlgebra implementations as TensorOperations backends
# ----------------------------------------------------------------
function TO.tensorcontract!(
        a_dest::AbstractArray,
        a1::AbstractArray, permblocks1::TO.Index2Tuple, conj1::Bool,
        a2::AbstractArray, permblocks2::TO.Index2Tuple, conj2::Bool,
        permblocks_dest::TO.Index2Tuple,
        α::Number, β::Number,
        backend::TA.ContractAlgorithm,
        allocator
    )
    kwargs = allocator isa TO.DefaultAllocator ? (;) : (; allocator)
    return TA.contractpermconjadd!(
        backend,
        a_dest, permblocks_dest...,
        conj1, a1, permblocks1...,
        conj2, a2, permblocks2...,
        α, β; kwargs...
    )
end

# For now no trace/add is supported, so simply reselect default backend from TensorOperations
function TO.tensortrace!(
        a_dest::AbstractArray,
        a_src::AbstractArray,
        permblocks_src::TO.Index2Tuple,
        permblocks_dest::TO.Index2Tuple,
        conj_src::Bool,
        α::Number, β::Number,
        ::TA.ContractAlgorithm,
        allocator
    )
    return TO.tensortrace!(
        a_dest, a_src, permblocks_src,
        permblocks_dest, conj_src,
        α, β, TO.DefaultBackend(), allocator
    )
end
function TO.tensoradd!(
        a_dest::AbstractArray,
        a_src::AbstractArray,
        permblocks_src::TO.Index2Tuple,
        conj_src::Bool,
        α::Number, β::Number,
        ::TA.ContractAlgorithm,
        allocator
    )
    return TO.tensoradd!(
        a_dest, a_src, permblocks_src, conj_src, α, β, TO.DefaultBackend(), allocator
    )
end

end
