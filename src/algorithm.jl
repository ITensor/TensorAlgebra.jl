"""
    TensorAlgebra.AbstractAlgorithm

Supertype for algorithm objects that select how an operation is performed, for example
[`MatricizeContract`](@ref) or [`DirectPermute`](@ref). An instance passes through
[`TensorAlgebra.select_algorithm`](@ref) unchanged.
"""
abstract type AbstractAlgorithm end

"""
    DefaultAlgorithm(; kwargs...)

Placeholder for the default algorithm of an operation, which
[`TensorAlgebra.select_algorithm`](@ref) replaces with the algorithm that
[`TensorAlgebra.default_algorithm`](@ref) chooses for the operands, passing it `kwargs`. For
example `DefaultAlgorithm(; backend)` is the default algorithm run with `backend`.
"""
struct DefaultAlgorithm{Kwargs <: NamedTuple} <: AbstractAlgorithm
    kwargs::Kwargs
end
DefaultAlgorithm(; kwargs...) = DefaultAlgorithm(NamedTuple(kwargs))

"""
    TensorAlgebra.select_algorithm(f, alg, args::Tuple; kwargs...)

The algorithm that `f` uses for the arguments `args`, given the `alg` the caller passed. An `alg`
of `nothing` gives [`TensorAlgebra.default_algorithm`](@ref) with `kwargs`, as does a
[`DefaultAlgorithm`](@ref) or a `NamedTuple` with its keywords. Any other `AbstractAlgorithm` is
returned unchanged, and anything else is an error. `kwargs` can only be passed when `alg` is
`nothing`.
"""
function select_algorithm(f, ::Nothing, args::Tuple; kwargs...)
    return default_algorithm(f, args; kwargs...)
end
function select_algorithm(f, alg::NamedTuple, args::Tuple; kwargs...)
    check_no_kwargs(alg; kwargs...)
    return default_algorithm(f, args; alg...)
end
function select_algorithm(f, alg::DefaultAlgorithm, args::Tuple; kwargs...)
    check_no_kwargs(alg; kwargs...)
    return default_algorithm(f, args; alg.kwargs...)
end
function select_algorithm(f, alg::AbstractAlgorithm, args::Tuple; kwargs...)
    check_no_kwargs(alg; kwargs...)
    return alg
end
function select_algorithm(f, alg, args::Tuple; kwargs...)
    return throw(ArgumentError("`$alg` is not an algorithm for `$f`"))
end

function check_no_kwargs(alg; kwargs...)
    isempty(kwargs) || throw(
        ArgumentError(
            "keyword arguments $(keys(kwargs)) can't be combined with the algorithm `$alg`"
        )
    )
    return nothing
end

"""
    TensorAlgebra.default_algorithm(f, args::Tuple; kwargs...)
    TensorAlgebra.default_algorithm(f, Args::Type{<:Tuple}; kwargs...)

The algorithm that `f` uses for the arguments `args` when the caller doesn't pass one, constructed
with `kwargs` (for example `backend`). Overload it on the arguments or on their types: the form
taking the arguments forwards to the type form by default.
"""
function default_algorithm(f, args::Tuple; kwargs...)
    return default_algorithm(f, typeof(args); kwargs...)
end
function default_algorithm(f, Args::Type{<:Tuple}; kwargs...)
    return throw(MethodError(default_algorithm, (f, Args)))
end

"""
    DefaultBackend()

Placeholder for the default backend of an operation, which is replaced by the backend that
[`TensorAlgebra.default_backend`](@ref) chooses for the operands when the operation runs.
"""
struct DefaultBackend end

"""
    NativeBackend()

TensorAlgebra's own implementation: a Strided.jl kernel for strided arrays and broadcasting
otherwise. The default backend unless an array type chooses another one.
"""
struct NativeBackend end

"""
    TensorAlgebra.default_backend(f, args::Tuple)
    TensorAlgebra.default_backend(f, Args::Type{<:Tuple})

The backend that `f` runs with for the arguments `args` when the algorithm's backend is
[`DefaultBackend`](@ref). [`NativeBackend`](@ref) unless overloaded on the arguments or their
types.
"""
default_backend(f, args::Tuple) = default_backend(f, typeof(args))
default_backend(f, Args::Type{<:Tuple}) = NativeBackend()

resolve_backend(f, backend, args::Tuple) = backend
resolve_backend(f, ::DefaultBackend, args::Tuple) = default_backend(f, args)
