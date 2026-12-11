module TensorAlgebraTensorOperationsExt

using TensorAlgebra: TensorAlgebra as TA, TensorOperationsContract
using TensorOperations: TensorOperations as TO

# `TensorOperationsContract` stores `nothing` to mean "TensorOperations' default"; resolve those
# here, where the defaults can be named.
function backend(algorithm::TensorOperationsContract)
    return @something algorithm.backend TO.DefaultBackend()
end
function allocator(algorithm::TensorOperationsContract)
    return @something algorithm.allocator TO.DefaultAllocator()
end

function TA.ContractAlgorithm(backend::TO.AbstractBackend)
    return TensorOperationsContract(; backend)
end
function TA.ContractAlgorithm(backend::TO.AbstractBackend, allocator)
    return TensorOperationsContract(; backend, allocator)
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
        α::Number, β::Number
    )
    return tensorcontract!(
        backend(algorithm), allocator(algorithm),
        a_dest, perm_dest_codomain, perm_dest_domain,
        TA.isopconj(op1), a1, perm1_codomain, perm1_domain,
        TA.isopconj(op2), a2, perm2_codomain, perm2_domain,
        α, β
    )
end

function TA.bipermutedimsconjadd_direct!(
        backend::TO.AbstractBackend,
        dest, isconj::Bool, src, perm_codomain, perm_domain, α::Number, β::Number
    )
    return TO.tensoradd!(
        dest, src, Tuple.((perm_codomain, perm_domain)), isconj, α, β, backend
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
            α::Number, β::Number
        )
        permute_alg === TA.DefaultAlgorithm() || throw(
            ArgumentError(
                "`permute_alg` can't be set with the backend `$backend`, which permutes itself"
            )
        )
        return tensorcontract!(
            backend, TO.DefaultAllocator(),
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
            α::Number, β::Number
        )
        return tensorcontract!(
            backend, TO.DefaultAllocator(),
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
    return TA.contractpermconjadd!(
        backend,
        a_dest, permblocks_dest...,
        conj1, a1, permblocks1...,
        conj2, a2, permblocks2...,
        α, β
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
